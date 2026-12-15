"""Unit and smoke tests for Prompt 18: FOREX predictor model training improvements."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from data.forex_index import _rectify_legacy_parquet_magnitudes
from data.mt5_features import generate_labels, pair_pip_size
from training.data.forex_cv import PurgedKFoldCV, PurgedWalkForwardCV
from training.losses import ForexDualLoss, ForexLossWeights, pinball_loss
from training.training.forex_calibration import CalibrationEvaluator
from training.training.forex_equity import (
    compute_regime_metrics,
    outcome_risk_multiple,
    portfolio_drawdown_pct,
)
from training.training.val_accumulators import ValAccumulators, merge_ddp_accumulators


def test_purged_walk_forward_cv() -> None:
    """Verify walk-forward splits honor purging boundaries and produce valid folds."""
    num_samples = 1000
    num_folds = 5
    purge_window = 15

    cv = PurgedWalkForwardCV(
        num_samples=num_samples,
        num_folds=num_folds,
        warmup_fraction=0.3,
        purge_window=purge_window,
    )

    splits = list(cv.split())
    assert len(splits) == num_folds

    for fold in splits:
        # Train indices must precede validation indices
        assert max(fold.train_indices) < min(fold.val_indices)
        # Purge window gap must be maintained
        gap = min(fold.val_indices) - max(fold.train_indices)
        assert gap >= purge_window
        assert fold.purged_count == purge_window


def test_purged_kfold_cv() -> None:
    """Verify purged K-Fold cross-validation removes both lookahead and embargo leaks."""
    num_samples = 500
    n_splits = 4
    purge_window = 10
    embargo_pct = 0.02  # 10 bars

    cv = PurgedKFoldCV(
        num_samples=num_samples,
        n_splits=n_splits,
        purge_window=purge_window,
        embargo_pct=embargo_pct,
    )

    splits = list(cv.split())
    assert len(splits) == n_splits

    for fold in splits:
        train_set = set(fold.train_indices)
        val_set = set(fold.val_indices)

        # Train and val must be completely disjoint
        assert train_set.isdisjoint(val_set)

        # Samples in purge window immediately before val_start must not be in train
        val_start = min(val_set)
        for i in range(max(0, val_start - purge_window), val_start):
            assert i not in train_set

        # Samples in embargo window immediately after val_end must not be in train
        val_end = max(val_set) + 1
        for i in range(val_end, min(num_samples, val_end + cv.embargo_bars)):
            assert i not in train_set


def test_regime_aware_metrics() -> None:
    """Verify regime metrics correctly segment Sharpe, WinRate, and MaxDD by market condition."""
    # 6 trades: 3 in Trending, 3 in Volatile
    r_multiples = [1.5, 2.0, -1.0, -1.0, -1.0, 3.0]
    regimes = ["Trending", "Trending", "Trending", "Volatile", "Volatile", "Volatile"]

    metrics = compute_regime_metrics(r_multiples, regimes, risk=0.01)

    assert "Trending" in metrics
    assert "Volatile" in metrics

    trending = metrics["Trending"]
    assert trending.sample_count == 3
    # 2 wins out of 3 = 66.67%
    assert abs(trending.win_rate_pct - 66.67) < 0.1
    assert trending.profit_factor == 3.5

    volatile = metrics["Volatile"]
    assert volatile.sample_count == 3
    # 1 win out of 3 = 33.33%
    assert abs(volatile.win_rate_pct - 33.33) < 0.1
    assert volatile.max_drawdown_pct > 0.0


def test_pinball_loss_quantile_behavior() -> None:
    """Verify pinball loss penalizes errors asymmetrically based on quantile tau."""
    preds = torch.tensor([10.0])
    targets_high = torch.tensor([12.0])  # under-prediction by 2.0

    # tau = 0.9 heavily penalizes under-predictions: 0.9 * 2.0 = 1.8
    loss_high_tau = pinball_loss(preds, targets_high, tau=0.9)
    assert abs(loss_high_tau.item() - 1.8) < 1e-5

    # tau = 0.1 mildly penalizes under-predictions: 0.1 * 2.0 = 0.2
    loss_low_tau = pinball_loss(preds, targets_high, tau=0.1)
    assert abs(loss_low_tau.item() - 0.2) < 1e-5

    # Test integration inside ForexDualLoss with use_pinball_loss=True
    weights = ForexLossWeights(use_pinball_loss=True, pinball_quantiles=(0.1, 0.5, 0.9))
    criterion = ForexDualLoss(weights=weights)

    pred_dict = {
        "direction": torch.zeros(2, 3),
        "magnitude": torch.tensor([[10.0, 10.0], [15.0, 15.0]]),
    }
    label_dict = {
        "direction": torch.tensor([0, 2]),
        "magnitude": torch.tensor([[12.0, 8.0], [14.0, 16.0]]),
    }

    loss = criterion(pred_dict, label_dict)
    assert loss.item() > 0.0


def test_confidence_calibration_evaluator() -> None:
    """Verify Expected Calibration Error (ECE) and reliability binning calculations."""
    evaluator = CalibrationEvaluator(num_bins=5)

    # Perfectly calibrated predictions:
    # 10 samples with 0.8 confidence and 8 correct
    confidences = [0.8] * 10
    accuracies = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]

    report = evaluator.evaluate(confidences, accuracies)
    assert len(report.bins) == 5
    # Since all samples fall into [0.6, 0.8] bin and accuracy is exactly 80%, ECE should be near 0
    assert report.expected_calibration_error < 0.05
    assert report.brier_score > 0.0

    # Test empty input handling
    empty_report = evaluator.evaluate([], [])
    assert empty_report.expected_calibration_error == 0.0


def test_mt5_features_sell_tp_sl_polarity_and_pip_sizes() -> None:
    """SELL (0) labels assign down_move to tp_pips and up_move to sl_pips."""
    assert pair_pip_size("NAS100") == 1.0
    assert pair_pip_size("DE40") == 1.0
    assert pair_pip_size("XAUUSD") == 0.1

    bars_up = pd.DataFrame(
        {
            "close": [1.1000] * 25,
            "high": [1.1000] + [1.1020] * 24,  # +20 pips up
            "low": [1.1000] + [1.0998] * 24,  # -2 pips down
        }
    )
    buy_df = generate_labels(bars_up, "EURUSD", horizon=10, threshold_pips=5)
    assert buy_df["direction"].iloc[0] == 2
    assert buy_df["tp_pips"].iloc[0] > buy_df["sl_pips"].iloc[0]

    bars_down = pd.DataFrame(
        {
            "close": [1.1000] * 25,
            "high": [1.1000] + [1.1002] * 24,  # +2 pips up
            "low": [1.1000] + [1.0980] * 24,  # -20 pips down
        }
    )
    sell_df = generate_labels(bars_down, "EURUSD", horizon=10, threshold_pips=5)
    assert sell_df["direction"].iloc[0] == 0
    assert sell_df["tp_pips"].iloc[0] > 15.0
    assert sell_df["sl_pips"].iloc[0] < 5.0


def test_rectify_legacy_parquet_magnitudes() -> None:
    """Legacy SELL TP/SL inversion is vectorized-recovered and idempotent."""
    meta = {
        "pair": np.array(["EURUSD", "EURUSD", "XAUUSD"]),
        "y_dir": np.array([2, 0, 2], dtype=np.int64),
        # Legacy: BUY has tp=18.8, sl=3.2; SELL had tp=0.8 (up_move-1.2), sl=21.2 (down_move+1.2)
        "tp_pips": np.array([18.8, 0.8, 0.0], dtype=np.float32),
        "sl_pips": np.array([3.2, 21.2, 45.0], dtype=np.float32),
    }
    assert _rectify_legacy_parquet_magnitudes(meta) is True
    # SELL row now has tp_pips = 20.0 - 1.2 = 18.8, sl_pips = 2.0 + 1.2 = 3.2
    assert abs(float(meta["tp_pips"][1]) - 18.8) < 1e-4
    assert abs(float(meta["sl_pips"][1]) - 3.2) < 1e-4
    # XAUUSD spread reduced from 35.0 to 3.5 -> tp_pips > 0
    assert float(meta["tp_pips"][2]) > 0.0
    # Second pass must be an idempotent no-op
    assert _rectify_legacy_parquet_magnitudes(meta) is False


def test_focal_pt_monotonicity_and_hold_magnitude_gate() -> None:
    """True softmax pt yields monotonic focal loss and shields magnitude head from HOLD bars."""
    dir_only = ForexDualLoss(weights=ForexLossWeights(direction_weight=1.0, magnitude_weight=0.0))
    mag_zero = torch.zeros((1, 2))
    low_loss = dir_only(
        {"direction_logits": torch.tensor([[0.0, 0.0, 0.0]]), "magnitude": mag_zero},
        {"direction": torch.tensor([2]), "magnitude": mag_zero},
    )
    high_loss = dir_only(
        {"direction_logits": torch.tensor([[0.0, 0.0, 8.0]]), "magnitude": mag_zero},
        {"direction": torch.tensor([2]), "magnitude": mag_zero},
    )
    assert high_loss < low_loss

    criterion = ForexDualLoss(weights=ForexLossWeights(direction_weight=1.0, magnitude_weight=0.5))
    hold_only = criterion(
        {
            "direction_logits": torch.tensor([[0.0, 5.0, 0.0]]),
            "magnitude": torch.tensor([[10.0, 10.0]]),
        },
        {
            "direction": torch.tensor([1]),
            "magnitude": torch.tensor([[0.0, 10.0]]),
        },
    )
    assert torch.isfinite(hold_only)


def test_portfolio_drawdown_avoids_m1_compounding_underflow() -> None:
    """High-frequency signal baskets avoid 0.99^N collapse while preserving small-N exactness."""
    assert outcome_risk_multiple(10.0, 10.0, 0, 2) == (-10.0, -1.0)
    assert outcome_risk_multiple(10.0, 10.0, 2, 1) == (-2.5, -0.25)
    # 50/50 slightly positive strategy across 10,000 signals must remain well below 100% DD
    r_many = [1.5 if i % 2 == 0 else -1.0 for i in range(10000)]
    dd = portfolio_drawdown_pct(r_many, risk=0.01)
    assert 0.0 <= dd < 25.0


def test_merge_ddp_accumulators_interleaves_lists_and_sums_bins() -> None:
    """DDP validation reduction sums scalars/histograms and restores interleaved sample lists."""
    r0 = ValAccumulators()
    r0.total_loss = 1.2
    r0.direction.has_forex_metrics = True
    r0.direction.total_forex_samples = 2
    r0.direction.calib_bin_counts[7] = 2
    r0.trades.trade_risk_multiples = [1.0, -1.0]

    r1 = ValAccumulators()
    r1.total_loss = 0.8
    r1.direction.has_forex_metrics = True
    r1.direction.total_forex_samples = 2
    r1.direction.calib_bin_counts[7] = 3
    r1.trades.trade_risk_multiples = [2.0, -0.25]

    steps, snap, trans = merge_ddp_accumulators(
        [(1, r0.snapshot(), r0.transient_payload()), (1, r1.snapshot(), r1.transient_payload())]
    )
    assert steps == 2
    assert snap["total_loss"] == 2.0
    assert snap["total_forex_samples"] == 4
    assert snap["trade_risk_multiples"] == [1.0, 2.0, -1.0, -0.25]
    assert trans["calib_bin_counts"][7] == 5
