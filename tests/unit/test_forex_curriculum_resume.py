"""Unit tests for Forex walk-forward curriculum deadline, archiving, and cross-fold resume."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from training.cloud.session_deadline import DEADLINE_MARKER
from training.context_resume import reconcile_metrics_csv
from training.train_forex_curriculum import (
    _archive_fold_checkpoint,
    _clear_cross_fold_progress,
    _Curriculum,
    _CurriculumPaths,
    _execute_fold,
    _reconcile_state_from_metrics_csv,
    _skip_if_completed,
)


def _make_curriculum(tmp_path: Path) -> _Curriculum:
    hub_dir = tmp_path / "LemGendaryModels" / "forex_predictor"
    ckpt_dir = hub_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return _Curriculum(
        args=argparse.Namespace(),
        paths=_CurriculumPaths(
            project_root=str(tmp_path / "suite"),
            train_script=str(tmp_path / "suite" / "training" / "train.py"),
            ckpt_dir=str(ckpt_dir),
            state_file=str(ckpt_dir / "curriculum_state.json"),
        ),
        state={"fold_3": {"completed": False, "target": 210, "start": 10}},
        active_folds=[1, 2, 3, 4, 5, 6],
    )


def test_execute_fold_preserves_incomplete_on_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exiting 0 with ``session_deadline.json`` leaves the fold incomplete and exits 0."""
    cur = _make_curriculum(tmp_path)
    marker = Path(cur.paths.ckpt_dir).parent / DEADLINE_MARKER
    marker.write_text('{"epoch": 12}', encoding="utf-8")

    monkeypatch.setattr(
        "training.train_forex_curriculum.subprocess.run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0),
    )

    with pytest.raises(SystemExit) as exc_info:
        _execute_fold(cur, 3, ["python", "train.py"], start_epoch=10)

    assert exc_info.value.code == 0
    assert cur.state["fold_3"]["completed"] is False
    assert marker.is_file()


def test_execute_fold_rejects_zero_epoch_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exiting 0 without advancing epochs and without deadline marker exits 1."""
    cur = _make_curriculum(tmp_path)

    monkeypatch.setattr(
        "training.train_forex_curriculum.subprocess.run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0),
    )
    monkeypatch.setattr(
        "training.train_forex_curriculum.get_latest_epoch",
        lambda *_a, **_kw: 10,
    )

    with pytest.raises(SystemExit) as exc_info:
        _execute_fold(cur, 3, ["python", "train.py"], start_epoch=10)

    assert exc_info.value.code == 1
    assert cur.state["fold_3"]["completed"] is False


def test_archive_fold_checkpoint_and_skip(tmp_path: Path) -> None:
    """``_archive_fold_checkpoint`` copies ``latest.pth`` so ``_skip_if_completed`` detects it."""
    cur = _make_curriculum(tmp_path)
    cur.state = {}
    ckpt_dir = Path(cur.paths.ckpt_dir)
    (ckpt_dir / "latest.pth").write_bytes(b"ckpt-bytes")

    _archive_fold_checkpoint(str(ckpt_dir), 1)

    archived = ckpt_dir / "forex_predictor_fold1.pth"
    assert archived.is_file()
    assert archived.read_bytes() == b"ckpt-bytes"
    assert _skip_if_completed(cur, 1) is True


def test_clear_cross_fold_progress_removes_mismatched_only(tmp_path: Path) -> None:
    """Stale ``progress.pth`` from another fold is unlinked; matching fold is kept."""
    cur = _make_curriculum(tmp_path)
    ckpt_dir = Path(cur.paths.ckpt_dir)
    progress = ckpt_dir / "progress.pth"

    torch.save({"epoch": 12, "fold": 2}, progress)
    _clear_cross_fold_progress(str(ckpt_dir), 3)
    assert not progress.exists()

    torch.save({"epoch": 13, "fold": 3}, progress)
    _clear_cross_fold_progress(str(ckpt_dir), 3)
    assert progress.exists()


def test_reconcile_metrics_csv_scopes_forex_by_fold(tmp_path: Path) -> None:
    """``reconcile_metrics_csv`` with ``active_fold`` ignores higher scores from prior folds."""
    metrics_csv = tmp_path / "metrics.csv"
    metrics_csv.write_text(
        "Phase,Fold,Epoch,Train_Loss,Val_Loss,DirAcc,WinRate,ProfitFactor,"
        "Sharpe,Sortino,MaxDD,TP_MAE,SL_MAE,Quality_Score,Data\n"
        "1,2,10,0.2495,0.2729,40.9015,38.6632,0.4548,-2.0457,-2.2292,"
        "100.0000,5.2950,6.2703,448.0576,1.00\n"
        "1,3,11,0.2554,0.2548,35.7444,33.4250,0.4770,-2.1944,-2.6718,"
        "100.0000,4.2010,5.2264,392.5280,1.00\n",
        encoding="utf-8",
    )
    gov = SimpleNamespace(
        task_type="forex",
        current_res=224,
        current_fraction=1.0,
        best_quality=0.0,
        sota_targets={},
    )

    reconcile_metrics_csv(gov, metrics_csv, sample_fraction=1.0, active_fold=3)
    assert 0.0 < gov.best_quality < 400.0


def test_reconcile_state_from_metrics_csv_marks_prior_folds_complete(tmp_path: Path) -> None:
    """Prior folds in ``metrics.csv`` are auto-completed even without ``curriculum_state.json``."""
    cur = _make_curriculum(tmp_path)
    cur.state = {}
    metrics_csv = Path(cur.paths.ckpt_dir).parent / "metrics.csv"
    metrics_csv.write_text(
        "Phase,Fold,Epoch,Val_Loss\n"
        "1,1,8,0.25\n"
        "1,2,10,0.27\n"
        "1,3,11,0.24\n",
        encoding="utf-8",
    )
    _reconcile_state_from_metrics_csv(cur)
    assert cur.state["fold_1"]["completed"] is True
    assert cur.state["fold_1"]["finished_at"] == 8
    assert cur.state["fold_2"]["completed"] is True
    assert cur.state["fold_2"]["finished_at"] == 10
    assert "fold_3" not in cur.state
