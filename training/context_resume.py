"""Checkpoint resume for ``build_training_context``.

Selects the most advanced checkpoint, restores model, optimizer, scheduler and governor
state, reconciles the curriculum with ``metrics.csv`` and resynchronizes the train loader
with the restored resolution, data fraction and batch size.
"""

from __future__ import annotations

import csv
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from training.checkpoint import (
    CheckpointRecoveryEngine,
    parse_resume_state,
    safe_load_checkpoint,
)
from training.checkpoint.manager import CHECKPOINT_LOAD_ERRORS
from training.context_data import RunSpec, rebuild_resumed_train_loader
from training.data.locality import LocalityConfig
from training.fid_reeval.ledger import filter_metrics_row_for_fid_provenance
from training.governance.governor_setup import configured_data_fraction
from training.governance.measurement import drop_target_echoes
from training.governance.quality_score import (
    anchor_is_comparable,
    csv_row_quality,
    payload_quality_scheme,
)
from training.hardware.device_memory import device_memory_for
from training.hardware.probe import VramProbe, audit_hardware_vram
from training.loss_emd import LEGACY_EMD_FORM
from training.registry.forex_risk import risk_per_trade
from training.run_settings.keys import LR_SCHEDULE
from training.run_settings.pinning import pin_config_settings
from training.run_settings.policy import FrozenPolicy, FrozenSettingsChanged, RunSettingsTracker
from training.run_settings.record import canonical_json
from training.training.param_groups import (
    legacy_group_sources,
    migrate_legacy_optimizer_state,
    migrate_scheduler_state,
)
from training.training.settings_switch import build_recorded_scheduler
from training.utils.error_types import STATE_RESTORE_ERRORS
from training.utils.model_payload import ModelPayloadError, model_payload_of
from training.utils.paths import get_model_hub_dir
from training.utils.rng_state import restore_rng_state

logger = logging.getLogger("lemtrain.core_loop")


@dataclass
class TrainState:
    """Objects whose state a checkpoint restores."""

    raw_model: Any
    model: Any
    optimizer: Any
    scheduler: Any
    governor: Any
    sota_tracker: Any
    scaler: Any = None


@dataclass
class LoaderState:
    """The train dataset and loader that a resume may resize and rebuild."""

    train_ds: Any
    train_loader: Any
    batch_size: int
    sample_fraction: float


def _requested_forex_fold(spec: RunSpec) -> int | None:
    """Return the requested walk-forward fold (1..6) for forex runs, else None."""
    if spec.task_type != "forex" and spec.model_key != "forex_predictor":
        return None
    fold = int(getattr(spec.args, "fold", 0) or 0)
    return fold if fold > 0 else None


def _last_csv_fold(metrics_csv: Path | None, max_epoch: int | None = None) -> int | None:
    """Return the last recorded positive ``Fold`` in ``metrics.csv`` (capped by ``max_epoch``)."""
    if metrics_csv is None or not metrics_csv.is_file():
        return None
    try:
        with open(metrics_csv, "r", encoding="utf-8") as mf:
            rows = list(csv.DictReader(mf))
    except OSError as csv_err:
        logger.debug("Could not read %s for fold lookup: %s", metrics_csv, csv_err)
        return None
    last_any: int | None = None
    last_within: int | None = None
    for row in rows:
        try:
            f_val = int(float(row.get("Fold") or 0))
            ep_val = int(float(row.get("Epoch") or 0))
        except (ValueError, TypeError) as row_err:
            logger.debug("Skipping malformed fold/epoch row in %s: %s", metrics_csv, row_err)
            continue
        if f_val <= 0:
            continue
        last_any = f_val
        if max_epoch is None or max_epoch <= 0 or ep_val <= max_epoch:
            last_within = f_val
    return last_within if last_within is not None else last_any


def _checkpoint_fold(loaded: dict, metrics_csv: Path | None) -> int | None:
    """Return the walk-forward fold recorded on ``loaded`` or inferred from ``metrics.csv``."""
    raw = loaded.get("fold")
    if raw is None and isinstance(loaded.get("progress_metadata"), dict):
        raw = loaded["progress_metadata"].get("fold")
    if raw is not None:
        try:
            fold = int(raw)
            if fold > 0:
                return fold
        except (ValueError, TypeError) as fold_err:
            logger.debug("Ignoring non-integer checkpoint fold %r: %s", raw, fold_err)
    return _last_csv_fold(metrics_csv, int(loaded.get("epoch", 0) or 0))


def _is_mismatched_progress(
    cand_key: str, c_data: Any, req_fold: int | None, metrics_csv: Path | None
) -> bool:
    """Return True when a ``progress`` candidate belongs to a different forex fold."""
    if cand_key != "progress" or req_fold is None or not isinstance(c_data, dict):
        return False
    saved_fold = _checkpoint_fold(c_data, metrics_csv)
    if saved_fold is None or saved_fold == req_fold:
        return False
    logger.info(
        "Skipping cross-fold progress.pth (saved fold %d != requested fold %d).",
        saved_fold,
        req_fold,
    )
    return True


def select_resume_candidate(spec: RunSpec) -> Path | None:
    """Return the discovered checkpoint with the highest epoch (newest on ties)."""
    recovery_engine = CheckpointRecoveryEngine(
        workspace_root=spec.project_root.parent,
        project_root=spec.project_root,
        env=spec.args.env,
    )
    discovered = recovery_engine.discover_checkpoints(
        recovery_engine.find_candidate_roots(spec.model_key, config=spec.config),
        spec.model_key,
    )
    req_fold = _requested_forex_fold(spec)
    metrics_csv = (
        get_model_hub_dir(spec.model_key, spec.project_root, create=False) / "metrics.csv"
        if req_fold is not None
        else None
    )
    best_candidate: Path | None = None
    best_cand_epoch = -1
    best_cand_mtime = 0.0

    for cand_key in ("latest", "best", "progress", "latest_epoch"):
        cand_p = discovered.get(cand_key)
        if not (cand_p and cand_p.exists()):
            continue
        try:
            c_data = safe_load_checkpoint(cand_p, map_location="cpu")
            if _is_mismatched_progress(cand_key, c_data, req_fold, metrics_csv):
                continue
            c_ep = int(c_data.get("epoch", 0)) if isinstance(c_data, dict) else 0
            c_mt = cand_p.stat().st_mtime
            if c_ep > best_cand_epoch or (c_ep == best_cand_epoch and c_mt > best_cand_mtime):
                best_candidate = cand_p
                best_cand_epoch = c_ep
                best_cand_mtime = c_mt
        except CHECKPOINT_LOAD_ERRORS as cand_err:
            logger.warning("Checkpoint candidate %s could not be inspected: %s", cand_p, cand_err)
            if best_candidate is None:
                best_candidate = cand_p
    return best_candidate


def _restore_weights_and_optimizer(spec: RunSpec, loaded: dict, train: TrainState) -> None:
    """Load model weights, then optimizer and scheduler state (unless ``--reset-scheduler``)."""
    try:
        model_sd = model_payload_of(loaded).state_dict
    except ModelPayloadError as payload_err:
        logger.warning(
            "Checkpoint holds no model weights (%s); keeping fresh weights.", payload_err
        )
        model_sd = None
    if model_sd is not None:
        if any(k.startswith("module.") for k in model_sd) and not any(
            k.startswith("module.") for k in train.raw_model.state_dict()
        ):
            logger.info(
                "Stripping legacy DataParallel 'module.' prefix from checkpoint state_dict."
            )
            model_sd = {k.removeprefix("module."): v for k, v in model_sd.items()}
        try:
            incompatible = train.raw_model.load_state_dict(model_sd, strict=False)
            if incompatible.missing_keys or incompatible.unexpected_keys:
                logger.warning(
                    "Non-strict checkpoint load: %d missing keys, %d unexpected keys.",
                    len(incompatible.missing_keys),
                    len(incompatible.unexpected_keys),
                )
        except STATE_RESTORE_ERRORS as model_err:
            logger.warning(
                "Model state could not be loaded cleanly (%s). Proceeding with fresh weights.",
                model_err,
            )
    opt_state = loaded.get("optimizer_state") or loaded.get("optimizer_state_dict")
    if isinstance(opt_state, dict):
        restore_optimizer_state(train, opt_state)
    _restore_scaler(loaded, train.scaler)
    sched_state = loaded.get("scheduler_state") or loaded.get("scheduler_state_dict")
    if isinstance(sched_state, dict):
        sched_state = migrate_scheduler_state(
            sched_state, legacy_group_sources(train.raw_model, train.optimizer)
        )
    if getattr(spec.args, "reset_scheduler", False):
        logger.info(
            "--reset-scheduler set: ignoring checkpoint scheduler state "
            "and starting a fresh LR curve."
        )
    elif isinstance(sched_state, dict) and train.scheduler is not None:
        try:
            train.scheduler.load_state_dict(sched_state)
        except STATE_RESTORE_ERRORS as sched_err:
            logger.warning("Scheduler state could not be loaded cleanly: %s", sched_err)


def restore_optimizer_state(train: TrainState, opt_state: dict) -> None:
    """Load ``opt_state``, migrating a pre-split two-group state to backbone/head groups."""
    migrated = migrate_legacy_optimizer_state(train.raw_model, train.optimizer, opt_state)
    if migrated is None:
        saved_groups = opt_state.get("param_groups")
        logger.warning(
            "Optimizer state has %s param groups that do not match the %d groups of this "
            "model; keeping fresh optimizer state (moments restart, weights are restored).",
            len(saved_groups) if isinstance(saved_groups, list) else "no",
            len(train.optimizer.param_groups),
        )
        return
    if migrated is not opt_state:
        logger.info(
            "Migrated legacy decay/no-decay optimizer state to %d backbone/head groups.",
            len(train.optimizer.param_groups),
        )
    saved_state = migrated.get("state")
    if isinstance(train.optimizer, (torch.optim.Adam, torch.optim.AdamW)) and isinstance(
        saved_state, dict
    ):
        for entry in saved_state.values():
            if (
                isinstance(entry, dict)
                and entry
                and ("exp_avg" not in entry or "exp_avg_sq" not in entry)
            ):
                logger.warning(
                    "Checkpoint optimizer state lacks Adam/AdamW moments (e.g. legacy 8-bit "
                    "bitsandbytes state); keeping fresh optimizer state (weights are restored)."
                )
                return
    try:
        train.optimizer.load_state_dict(migrated)
    except STATE_RESTORE_ERRORS as opt_err:
        logger.warning("Optimizer state could not be loaded cleanly: %s", opt_err)


def _restore_scaler(loaded: dict, scaler: Any) -> None:
    """Restore the AMP ``GradScaler`` loss scale saved with the checkpoint, if any."""
    scaler_state = loaded.get("scaler_state_dict") or loaded.get("scaler")
    if scaler is None or not isinstance(scaler_state, dict) or not scaler_state:
        return
    try:
        scaler.load_state_dict(scaler_state)
    except STATE_RESTORE_ERRORS as scaler_err:
        logger.warning("GradScaler state could not be loaded cleanly: %s", scaler_err)


def calibrate_quality_anchor(spec: RunSpec, governor: Any) -> None:
    """Reset the artificial pre-fix quality anchor of synthesized and face models.

    ``governor.quality_anchor_recalibration`` in ``config.yaml`` holds the limits: a restored
    ``best_quality`` above ``above`` is set to ``reset_to``. Without that section nothing changes.
    """
    limits = spec.config.get("governor", {}).get("quality_anchor_recalibration") or {}
    if "above" not in limits or "reset_to" not in limits:
        return
    above, reset_to = float(limits["above"]), float(limits["reset_to"])
    if (
        spec.model_info.get("needs_synthesis") or spec.model_info.get("dataset_type") == "face"
    ) and float(getattr(governor, "best_quality", 0.0) or 0.0) > above:
        logger.info(
            "[CALIBRATION] Calibrating artificial quality anchor (%.2f -> %.2f)",
            float(governor.best_quality),
            reset_to,
        )
        governor.best_quality = reset_to


def _csv_maxima(
    rows: list[dict[str, Any]], task_type: str, current_res: int, floors: tuple[float, float]
) -> tuple[float, float]:
    """Highest data fraction at ``current_res`` and highest quality over ``rows``.

    ``floors`` holds the governor's current (fraction, best quality); the result never
    falls below it.
    """
    max_frac, max_quality = floors
    for r in rows:
        try:
            r_res = int(float(r.get("Res") or current_res))
            r_frac = float(r.get("Data") or 0.0)
        except (ValueError, TypeError) as row_err:
            logger.debug("Skipping malformed metrics.csv row %r: %s", r, row_err)
            continue
        if r_res == current_res and r_frac > max_frac:
            max_frac = r_frac
        max_quality = max(max_quality, csv_row_quality(r, task_type) or 0.0)
    return max_frac, max_quality


def reconcile_metrics_csv(
    governor: Any,
    metrics_csv: Path | None,
    sample_fraction: float,
    active_fold: int | None = None,
) -> None:
    """Raise the governor's data fraction and best quality to what ``metrics.csv`` records.

    Row quality comes from :func:`csv_row_quality`, which rescores restoration rows from
    their PSNR/SSIM/LPIPS columns so rows written under an older score scale compare.
    """
    if metrics_csv is None or not metrics_csv.exists():
        return
    try:
        with open(metrics_csv, "r", encoding="utf-8") as mf:
            rows = list(csv.DictReader(mf))
    except OSError as csv_err:
        logger.debug("Could not reconcile metrics.csv on resume: %s", csv_err)
        return
    if not rows:
        return
    rows = [filter_metrics_row_for_fid_provenance(r, metrics_csv.parent) for r in rows]
    targets = getattr(governor, "sota_targets", None) or {}
    rows = [dict(r) for r in drop_target_echoes(rows, targets, metrics_csv)]
    if str(getattr(governor, "task_type", "")) == "forex" and active_fold and active_fold > 0:
        rows = [r for r in rows if int(float(r.get("Fold") or 0)) == active_fold]
        if not rows:
            return
    max_frac_at_res, max_quality_csv = _csv_maxima(
        rows,
        str(getattr(governor, "task_type", "")),
        int(getattr(governor, "current_res", 256)),
        (
            float(getattr(governor, "current_fraction", sample_fraction)),
            float(getattr(governor, "best_quality", 0.0)),
        ),
    )
    if max_frac_at_res > float(getattr(governor, "current_fraction", 0.0)):
        governor.current_fraction = min(1.0, max_frac_at_res)
    if max_quality_csv > float(getattr(governor, "best_quality", 0.0)):
        governor.best_quality = max_quality_csv


def _resync_train_loader(spec: RunSpec, train: TrainState, data: LoaderState) -> None:
    """Resize the train dataset to the restored rung and rebuild its loader."""
    governor = train.governor
    rec_res = getattr(governor, "current_res", None)
    rec_frac = getattr(governor, "current_fraction", None)
    if spec.is_llm:
        rec_frac = configured_data_fraction(spec.model_info) or 1.0
        governor.current_fraction = rec_frac
        if (
            torch.cuda.is_available()
            and torch.cuda.get_device_properties(0).total_memory <= 6 * 1024**3
        ):
            rec_res = min(int(rec_res or 512), 256)
            governor.current_res = rec_res
    if rec_frac is None and rec_res is None:
        return
    train_ds = data.train_ds
    if hasattr(train_ds, "update_strategy"):
        train_ds.update_strategy(size=rec_res, fraction=rec_frac)
    elif hasattr(train_ds, "sample_fraction") and rec_frac is not None:
        train_ds.sample_fraction = rec_frac
    curr_batch = _clamp_resumed_batch(spec, train, (rec_res, rec_frac), data.batch_size)
    data.train_loader = rebuild_resumed_train_loader(spec, train_ds, data.train_loader, curr_batch)
    total_ds_samples = len(getattr(train_ds, "all_samples", [])) or len(train_ds)
    shown_frac = rec_frac if rec_frac is not None else 1.0
    is_forex = (
        spec.model_info.get("category") == "forex"
        or spec.model_info.get("dataset_type") == "forex"
        or spec.model_info.get("optimal_key") == "forex_predictor"
    )
    if os.environ.get("RANK", "0") == "0" and spec.is_llm:
        ctx_len = rec_res or spec.model_info.get("input_size") or 2048
        print(
            f"[CURRICULUM] Active LLM instruction manifold: {len(train_ds)} samples "
            f"({shown_frac * 100:.0f}% data fraction) | Context: {ctx_len} tokens | "
            f"Batch: {curr_batch} | Total Batches: {len(data.train_loader)}",
            flush=True,
        )
    elif os.environ.get("RANK", "0") == "0" and is_forex:
        fold_val = getattr(spec, "fold", None) or spec.model_info.get("fold")
        fold_str = f"Fold: {fold_val} | " if fold_val is not None else ""
        print(
            "[CURRICULUM] Active Forex time-series manifold: "
            f"{len(train_ds)}/{total_ds_samples} samples "
            f"({shown_frac * 100:.0f}% data fraction) | {fold_str}"
            f"Batch: {curr_batch} | Total Batches: {len(data.train_loader)}",
            flush=True,
        )
    elif os.environ.get("RANK", "0") == "0":
        print(
            "[CURRICULUM] Active training manifold: "
            f"{len(train_ds)}/{total_ds_samples} samples "
            f"({shown_frac * 100:.0f}% data fraction) | "
            f"Res: {rec_res}px | Batch: {curr_batch} | "
            f"Total Batches: {len(data.train_loader)}",
            flush=True,
        )
    logger.info(
        "Synchronized training dataset and loader with recovered governor state: res=%s, frac=%.2f",
        rec_res,
        shown_frac,
    )


def _clamp_resumed_batch(
    spec: RunSpec, train: TrainState, rung: tuple[Any, float | None], fallback_batch: int
) -> int:
    """The restored micro-batch, clamped to the device-memory budget of ``rung``.

    ``rung`` is the restored ``(resolution, data fraction)``; ``fallback_batch`` is used
    when the governor records no batch.

    Every GPU backend is audited through its device-memory adapter; the CPU has no device
    budget, so the restored batch is kept there. A clamp keeps the effective batch exact
    (the curriculum's largest-divisor rule, shared with the refit and the OOM throttle).
    """
    governor = train.governor
    rec_res, rec_frac = rung
    restored_batch = int(getattr(governor, "current_batch", fallback_batch))
    if device_memory_for(spec.device, spec.config).budget() is None:
        return restored_batch
    hw_safe_batch = audit_hardware_vram(
        model_key=spec.model_key,
        model_info=spec.model_info,
        config=spec.config,
        model=train.model,
        probe=VramProbe(
            device=spec.device,
            res_override=rec_res,
            mode="train",
            sample_fraction=rec_frac if rec_frac is not None else 1.0,
            fold=getattr(spec.args, "fold", None),
            pairs=getattr(spec.args, "pairs", None) or spec.model_info.get("pairs"),
        ),
    )
    curr_batch = min(restored_batch, hw_safe_batch)
    curriculum = getattr(governor, "curriculum", None)
    cfg_batch = spec.model_info.get("batch_size")
    if not isinstance(cfg_batch, int) or cfg_batch <= 0:
        target_eff = spec.model_info.get("target_effective_batch")
        if isinstance(target_eff, int) and target_eff > 0:
            cfg_batch = target_eff
    if (
        isinstance(cfg_batch, int)
        and cfg_batch > curr_batch
        and hw_safe_batch > curr_batch
    ):
        target_batch = min(cfg_batch, hw_safe_batch)
        if curriculum is not None:
            curriculum.update_batch_and_accumulation(target_batch)
            curr_batch = int(curriculum.current_batch)
        else:
            curr_batch = target_batch
        logger.info(
            "[RESUME SCALE] Scaled %s restored batch %d -> %d within VRAM budget (%d)",
            spec.model_key,
            restored_batch,
            curr_batch,
            hw_safe_batch,
        )
    elif curr_batch != restored_batch and curriculum is not None:
        # Same effective batch as before the resume: largest divisor within the budget.
        curriculum.fit_batch_to_budget(hw_safe_batch)
        curr_batch = int(curriculum.current_batch)
    if curr_batch < restored_batch:
        logger.warning(
            "[RESUME CLAMP] Clamped restored batch %d -> %d to prevent "
            "OOM on current hardware at res %s",
            restored_batch,
            curr_batch,
            rec_res,
        )
    return _broadcast_resume_batch(curr_batch, curriculum)


def _broadcast_resume_batch(curr_batch: int, curriculum: Any) -> int:
    """Broadcast rank-0 clamped batch size across DDP ranks so DataLoaders stay in lockstep."""
    if not (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    ):
        return curr_batch
    backend = torch.distributed.get_backend()
    b_dev = torch.device("cuda" if backend == "nccl" and torch.cuda.is_available() else "cpu")
    b_tensor = torch.tensor([curr_batch], dtype=torch.int64, device=b_dev)
    torch.distributed.broadcast(b_tensor, src=0)
    synced = int(b_tensor.item())
    if curriculum is not None and int(curriculum.current_batch) != synced:
        curriculum.current_batch = synced
    return synced


def _reset_governor_for_new_fold(
    spec: RunSpec, loaded: dict, train: TrainState, metrics_csv: Path | None
) -> bool:
    """Reset fold-specific SOTA/plateau state when transitioning to a new walk-forward fold."""
    req_fold = _requested_forex_fold(spec)
    if req_fold is None:
        return False
    saved_fold = _checkpoint_fold(loaded, metrics_csv)
    if saved_fold is None or saved_fold == req_fold:
        return False
    governor = train.governor
    if hasattr(governor, "sota") and hasattr(governor.sota, "reset_best"):
        governor.sota.reset_best()
    else:
        governor.best_quality = 0.0
        if hasattr(governor, "history") and isinstance(governor.history, list):
            governor.history.clear()
    if hasattr(governor, "failure_log") and isinstance(governor.failure_log, dict):
        governor.failure_log.clear()
    if hasattr(governor, "cooldown_remaining"):
        governor.cooldown_remaining = 0
    if hasattr(governor, "current_stress"):
        governor.current_stress = 0.0
    logger.info(
        "[FOREX] Fold transition (%d -> %d): reset governor SOTA baseline for new validation year.",
        saved_fold,
        req_fold,
    )
    return True


def _restore_governor(
    spec: RunSpec, loaded: dict, train: TrainState, data: LoaderState, metrics_csv: Path | None
) -> bool:
    """Restore the governor's curriculum state and resynchronize the train loader with it.

    Returns whether the train dataset and loader were rebuilt.
    """
    governor = train.governor
    gov_state = dict(loaded.get("governor_state") or {})
    ckpt_epoch = int(loaded.get("epoch", 0) or 0)
    if ckpt_epoch > 0:
        gov_state["epoch_count"] = max(int(gov_state.get("epoch_count", 0) or 0), ckpt_epoch)
    if not hasattr(governor, "load_state"):
        return False
    try:
        governor.load_state(gov_state)
        calibrate_quality_anchor(spec, governor)
        _reset_governor_for_new_fold(spec, loaded, train, metrics_csv)
        reconcile_metrics_csv(
            governor,
            metrics_csv,
            data.sample_fraction,
            active_fold=_requested_forex_fold(spec),
        )
        _resync_train_loader(spec, train, data)
    except STATE_RESTORE_ERRORS as gov_err:
        logger.warning("Governor state could not be loaded cleanly: %s", gov_err)
        return False
    return True


def _rebuild_for_locality(spec: RunSpec, data: LoaderState) -> None:
    """Rebuild the train subset and loader under the pinned ``data.locality`` settings."""
    train_ds = data.train_ds
    if hasattr(train_ds, "update_strategy"):
        train_ds.update_strategy(fraction=data.sample_fraction)
    data.train_loader = rebuild_resumed_train_loader(
        spec, train_ds, data.train_loader, data.batch_size
    )
    logger.info("[LOCALITY] Train subset and loader rebuilt under the recorded settings.")


def _restore_sota_best(loaded: dict, train: TrainState, *, fold_switched: bool = False) -> None:
    """Carry the checkpoint's best quality score into the SOTA tracker."""
    if not hasattr(train.sota_tracker, "best_quality"):
        return
    if fold_switched:
        train.sota_tracker.best_quality = float(getattr(train.governor, "best_quality", 0.0) or 0.0)
        return
    task_type = str(getattr(train.governor, "task_type", ""))
    risk = risk_per_trade(getattr(train.governor, "model_info", None))
    if not anchor_is_comparable(payload_quality_scheme(loaded), task_type, risk):
        logger.warning(
            "Checkpoint best quality is on another score scale; the SOTA tracker starts "
            "from the restored governor's best instead."
        )
        loaded = {}
    saved_best = (
        loaded.get("best_quality_score")
        or loaded.get("best_quality")
        or getattr(train.governor, "best_quality", None)
    )
    if saved_best is None:
        return
    try:
        train.sota_tracker.best_quality = max(
            float(train.sota_tracker.best_quality), float(saved_best)
        )
    except (ValueError, TypeError) as best_err:
        logger.warning("Ignoring non-numeric saved best quality %r: %s", saved_best, best_err)


def pin_resumed_emd_form(recorded: str | None, criterion: Any) -> str | None:
    """Keep the quality loss on the checkpoint's EMD form; return the form now in use.

    The form is fixed for a run (``training.loss_emd``); ``recorded`` is the checkpoint's
    (``ResumeState.governance.emd_form``). A run-settings record makes a changed form a
    frozen-setting refusal, so this pin serves checkpoints written before that record; a
    quality checkpoint without a recorded form trained with :data:`LEGACY_EMD_FORM`.
    """
    current = getattr(criterion, "emd_form", None)
    if current is None or getattr(criterion, "task_type", None) != "quality":
        return current
    recorded = recorded or LEGACY_EMD_FORM
    if recorded != current:
        logger.warning(
            "[EMD] Resumed run keeps its EMD form %r (configured %r applies to fresh runs; "
            "use --clean to switch).",
            recorded,
            current,
        )
        criterion.emd_form = recorded
    return recorded


def pin_recorded_settings(
    spec: RunSpec, train: TrainState, loaded: dict, tracker: RunSettingsTracker
) -> None:
    """Check the frozen settings and put the checkpoint's epoch settings in effect.

    The recorded settings stay in effect until the epoch after the checkpoint's; then the
    epoch loop switches to the configured ones (``training.run_settings``). A scheduler
    of another LR schedule is rebuilt from the recorded one, so the checkpoint's
    scheduler state is loaded into the schedule it was saved from.

    Raises:
        FrozenSettingsChanged: a frozen setting changed without ``--override-frozen``.
    """
    configured_schedule = tracker.active.get(LR_SCHEDULE)
    try:
        pinned = tracker.resume(
            loaded,
            int(loaded.get("epoch", 0) or 0),
            FrozenPolicy.from_args(spec.args),
            parse_resume_state(loaded).is_intra_epoch,
        )
    except FrozenSettingsChanged as refused:
        logger.error("[SETTINGS] %s", refused)
        raise
    pin_config_settings(spec.config, spec.args, pinned)
    recorded_schedule = pinned.get(LR_SCHEDULE)
    if recorded_schedule is not None and canonical_json(recorded_schedule) != canonical_json(
        configured_schedule
    ):
        train.scheduler = build_recorded_scheduler(train.optimizer, recorded_schedule)


def resume_from_checkpoint(
    spec: RunSpec,
    train: TrainState,
    data: LoaderState,
    metrics_csv: Path | None,
    tracker: RunSettingsTracker,
):
    """Restore the best checkpoint into ``train`` and ``data``; return its resume state.

    Returns ``None`` when there is no usable checkpoint. ``data.train_loader`` is replaced
    when the restored curriculum changes the dataset or batch size.

    Raises:
        FrozenSettingsChanged: a frozen setting changed without ``--override-frozen``.
    """
    ckpt_candidate = select_resume_candidate(spec)
    if not (ckpt_candidate and ckpt_candidate.exists()):
        return None
    loaded = safe_load_checkpoint(ckpt_candidate, map_location=spec.device)
    if not loaded:
        return None
    req_fold = _requested_forex_fold(spec)
    saved_fold = _checkpoint_fold(loaded, metrics_csv) if req_fold is not None else None
    fold_switched = bool(req_fold and saved_fold and saved_fold != req_fold)
    if fold_switched and parse_resume_state(loaded).is_intra_epoch:
        loaded = {
            k: v
            for k, v in loaded.items()
            if k not in ("progress_metadata", "train_accumulators", "val_accumulators")
        }
    built_with = LocalityConfig.from_config(spec.config)
    pin_recorded_settings(spec, train, loaded, tracker)
    _restore_weights_and_optimizer(spec, loaded, train)
    resynced = _restore_governor(spec, loaded, train, data, metrics_csv)
    if LocalityConfig.from_config(spec.config) != built_with and not resynced:
        _rebuild_for_locality(spec, data)
    _restore_sota_best(loaded, train, fold_switched=fold_switched)
    # Last, so rebuilding the model, optimizer and loaders above cannot advance them.
    restore_rng_state(loaded)
    return parse_resume_state(loaded)
