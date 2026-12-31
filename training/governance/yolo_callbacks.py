"""Ultralytics callbacks installed by the YOLOv8n curriculum governor.

Cancellation hooks, the pretrain-routine and epoch-start hooks, and ``GovernedEpochHook``,
the fit-epoch-end hook that records telemetry, mirrors checkpoints, detects SOTA and, on
ladder rungs, decides when the rung advances (``RungAdvanceMonitor``). Rungs advance on a
quality plateau or on overfitting, never on an epoch count, and only ever forward.
"""

from __future__ import annotations

import csv
import logging
import os
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from training.governance.yolo_ladder import YOLOLadderStage
from training.telemetry import EpochLosses, EpochRow
from training.utils.error_types import EPOCH_CALLBACK_ERRORS

if TYPE_CHECKING:
    from training.governance.yolo_run import YoloRunMixin

logger = logging.getLogger("lemtrain.governance.yolo")

# Failure modes of one governed epoch callback: metrics/CSV parsing, checkpoint and
# filesystem sync, and the caller-supplied on_epoch_end (formatting, log broadcast).
# Anything outside this set is a bug and propagates out of the Ultralytics fit loop.
_EPOCH_CALLBACK_ERRORS: tuple[type[BaseException], ...] = (
    *EPOCH_CALLBACK_ERRORS,
    IndexError,
    ZeroDivisionError,
)

TRAINING_CANCELLED = "Training cancelled by user request."
VALIDATION_CANCELLED = "Validation cancelled by user request."


def stop_if_cancelled(
    cancel_check: Callable[[], bool] | None, target: Any, message: str = TRAINING_CANCELLED
) -> None:
    """Flag ``target`` to stop and raise ``InterruptedError`` when cancellation is requested."""
    if cancel_check is not None and cancel_check():
        if hasattr(target, "stop"):
            target.stop = True
        raise InterruptedError(message)


def make_progress_checkpoint_hook(
    hub_ckpt_dir: Path,
    interval_sec: float = 300.0,
) -> Callable[[Any], None]:
    """Build an ``on_train_batch_end`` hook that saves intra-epoch ``progress.pth``.

    Runs on rank 0 only (DDP-safe), triggers every ``interval_sec`` seconds, and
    atomically mirrors Ultralytics' ``last.pt`` to ``hub_ckpt_dir / 'progress.pth'``.
    Superseded automatically when ``on_fit_epoch_end`` saves ``latest.pth``/``best.pth``.
    """
    last_saved = [time.monotonic()]

    def on_train_batch_end(trainer: Any) -> None:
        if int(getattr(trainer, "rank", -1)) not in (-1, 0):
            return
        now = time.monotonic()
        if now - last_saved[0] < interval_sec:
            return
        save_model = getattr(trainer, "save_model", None)
        last_pt = getattr(trainer, "last", None)
        if not callable(save_model) or last_pt is None:
            return
        last_saved[0] = now
        had_none_metrics = hasattr(trainer, "metrics") and trainer.metrics is None
        try:
            if had_none_metrics:
                trainer.metrics = {}
            save_model()
            src = Path(last_pt)
            if not src.is_file():
                return
            hub_ckpt_dir.mkdir(parents=True, exist_ok=True)
            dst = hub_ckpt_dir / "progress.pth"
            tmp = hub_ckpt_dir / "progress.pth.tmp"
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
            epoch_idx = int(getattr(trainer, "epoch", 0)) + 1
            logger.info(
                "[PROGRESS] Saved intra-epoch YOLO checkpoint: %s (epoch %d)",
                dst.name,
                epoch_idx,
            )
        except _EPOCH_CALLBACK_ERRORS as exc:
            logger.warning("Intra-epoch YOLO progress checkpoint failed: %s", exc)
        finally:
            if had_none_metrics:
                trainer.metrics = None

    return on_train_batch_end


def make_cancel_hook(
    cancel_check: Callable[[], bool] | None, message: str = TRAINING_CANCELLED
) -> Callable[[Any], None]:
    """Build a trainer/validator hook that aborts the fit loop on cancellation."""

    def on_event(target: Any) -> None:
        stop_if_cancelled(cancel_check, target, message)

    return on_event


def restore_trainer_checkpoint_state(trainer: Any, ckpt: dict[str, Any]) -> None:
    """Restore optimizer, EMA and epoch state from ``ckpt`` into an Ultralytics trainer.

    Private-API adapter: Ultralytics ``BaseTrainer`` restores this state only through its
    private ``_load_checkpoint_state``. The public ``resume_training`` does nothing unless
    the trainer was started with ``resume=True``, and it also resets ``start_epoch`` and
    ``epochs``, which this governor sets itself for each curriculum stage. The method is
    looked up by name, so an Ultralytics release that drops it raises ``AttributeError``,
    which the caller already handles.
    """
    load_state = getattr(trainer, "_load_checkpoint_state", None)
    if load_state is None:
        raise AttributeError(
            f"{type(trainer).__name__} has no _load_checkpoint_state; "
            "this Ultralytics release cannot resume a curriculum stage in place"
        )
    load_state(ckpt)


def make_pretrain_routine_end(
    start_epoch: int, total_epochs: int, resume_ckpt: dict[str, Any] | None
) -> Callable[[Any], None]:
    """Build the hook that positions the trainer at the global epoch before training starts.

    With ``resume_ckpt`` the optimizer, EMA and epoch state are restored from it as well.
    """

    def on_pretrain_routine_end(trainer: Any) -> None:
        trainer.start_epoch = start_epoch
        trainer.epochs = total_epochs
        if resume_ckpt:
            try:
                restore_trainer_checkpoint_state(trainer, resume_ckpt)
            except (KeyError, ValueError, TypeError, AttributeError, RuntimeError) as load_err:
                logger.warning(
                    "Failed restoring checkpoint state in on_pretrain_routine_end: %s", load_err
                )
        if hasattr(trainer, "scheduler") and trainer.scheduler:
            trainer.scheduler.last_epoch = trainer.start_epoch - 1
        if hasattr(trainer, "validator") and trainer.validator:
            trainer.validator.get_desc = lambda: f"{'Validation':>15}"

    return on_pretrain_routine_end


def make_epoch_start_hook(
    default_total: int, describe: Callable[[int], str]
) -> Callable[[Any], None]:
    """Build the hook that keeps the epoch ceiling ahead and prints the epoch banner.

    ``describe`` maps the 1-based global epoch to the banner's rung description.
    """

    def on_train_epoch_start(trainer: Any) -> None:
        curr_global = int(getattr(trainer, "epoch", 0)) + 1
        # Epoch count is not a stage boundary: keep the global ceiling ahead of training
        if curr_global + 1 >= int(getattr(trainer, "epochs", default_total)):
            trainer.epochs = int(trainer.epochs) + 100
        if int(getattr(trainer, "rank", -1)) in (-1, 0):
            print(
                f"\n[GOVERNOR] >>> Global Epoch {curr_global}/{int(trainer.epochs)} | "
                f"{describe(curr_global)}",
                flush=True,
            )

    return on_train_epoch_start


@dataclass(frozen=True)
class ClassAPMetrics:
    """Per-class average precision metrics across IoU thresholds."""

    ap50: dict[str, float] = field(default_factory=dict)
    ap50_95: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class DetectionLosses:
    """Bounding box, classification, distribution focal loss, and training total loss."""

    box_loss: float
    cls_loss: float
    dfl_loss: float
    train_loss: float

    @property
    def val_loss(self) -> float:
        """Sum of the box, class and DFL losses."""
        return self.box_loss + self.cls_loss + self.dfl_loss


@dataclass(frozen=True)
class EpochMetrics:
    """Losses, mAP, P/R/F1, tightness, per-class AP and LR at epoch end."""

    map50: float
    map50_95: float
    losses: DetectionLosses
    lr: float
    precision: float = 0.0
    recall: float = 0.0
    class_ap: ClassAPMetrics = field(default_factory=ClassAPMetrics)

    @property
    def f1(self) -> float:
        """Harmonic mean of precision and recall."""
        denom = self.precision + self.recall
        return (2.0 * self.precision * self.recall / denom) if denom > 0.0 else 0.0

    @property
    def tightness(self) -> float:
        """Localization tightness ratio (mAP50-95 / mAP50)."""
        return (self.map50_95 / self.map50) if self.map50 > 0.0 else 0.0

    @property
    def box_loss(self) -> float:
        """Bounding box regression loss."""
        return self.losses.box_loss

    @property
    def cls_loss(self) -> float:
        """Classification focal loss."""
        return self.losses.cls_loss

    @property
    def dfl_loss(self) -> float:
        """Distribution focal loss."""
        return self.losses.dfl_loss

    @property
    def train_loss(self) -> float:
        """Training total loss."""
        return self.losses.train_loss

    @property
    def class_ap50(self) -> dict[str, float]:
        """Per-class AP at IoU=0.5."""
        return self.class_ap.ap50

    @property
    def class_ap50_95(self) -> dict[str, float]:
        """Per-class AP at IoU=0.5:0.95."""
        return self.class_ap.ap50_95

    @property
    def val_loss(self) -> float:
        """Sum of the box, class and DFL losses."""
        return self.losses.val_loss

    @property
    def quality(self) -> float:
        """Combined quality used for plateau detection and best-model export."""
        return (self.map50_95 * 0.7) + (self.map50 * 0.3)

    @classmethod
    def from_trainer(cls, trainer: Any) -> EpochMetrics:
        """Read the epoch's metrics from an Ultralytics trainer (validation losses first)."""
        raw = getattr(trainer, "metrics", {}) or {}

        def loss(name: str) -> float:
            return float(raw.get(f"val/{name}", 0.0) or raw.get(f"train/{name}", 0.0))

        box_loss, cls_loss, dfl_loss = loss("box_loss"), loss("cls_loss"), loss("dfl_loss")
        lr_val = 0.01
        if hasattr(trainer, "optimizer") and trainer.optimizer and trainer.optimizer.param_groups:
            lr_val = float(trainer.optimizer.param_groups[0].get("lr", 0.01))

        class_ap50, class_ap50_95 = _extract_per_class_ap(trainer)
        t_loss = float(getattr(trainer, "loss", 0.0) or (box_loss + cls_loss + dfl_loss))

        return cls(
            map50=float(raw.get("metrics/mAP50(B)", 0.0)),
            map50_95=float(raw.get("metrics/mAP50-95(B)", 0.0)),
            precision=float(raw.get("metrics/precision(B)", 0.0)),
            recall=float(raw.get("metrics/recall(B)", 0.0)),
            losses=DetectionLosses(
                box_loss=box_loss,
                cls_loss=cls_loss,
                dfl_loss=dfl_loss,
                train_loss=t_loss,
            ),
            lr=lr_val,
            class_ap=ClassAPMetrics(ap50=class_ap50, ap50_95=class_ap50_95),
        )


def _extract_per_class_ap(trainer: Any) -> tuple[dict[str, float], dict[str, float]]:
    """Extract per-class mAP@0.5 and mAP@0.5:0.95 from trainer.validator.metrics if present."""
    class_ap50: dict[str, float] = {}
    class_ap50_95: dict[str, float] = {}
    validator = getattr(trainer, "validator", None)
    if validator is None:
        return class_ap50, class_ap50_95

    val_metrics = getattr(validator, "metrics", None)
    if val_metrics is None:
        return class_ap50, class_ap50_95

    names = getattr(validator, "names", {}) or {}
    ap_indices = getattr(val_metrics, "ap_class_index", None)
    box_metric = getattr(val_metrics, "box", None)
    all_ap = getattr(box_metric, "all_ap", None) if box_metric is not None else None

    if ap_indices is not None and all_ap is not None and len(all_ap) > 0:
        for idx, cls_idx in enumerate(ap_indices):
            c_name = names.get(cls_idx, str(cls_idx))
            if idx < len(all_ap):
                class_ap50[c_name] = float(all_ap[idx, 0])
                class_ap50_95[c_name] = float(all_ap[idx].mean())
    return class_ap50, class_ap50_95


@dataclass
class RungHistory:
    """Per-epoch train loss, validation loss and mAP50 of the current rung."""

    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    map50: list[float] = field(default_factory=list)

    def record(self, metrics: EpochMetrics) -> None:
        """Append one epoch's readings."""
        self.train_loss.append(metrics.train_loss)
        self.val_loss.append(metrics.val_loss)
        self.map50.append(metrics.map50)


@dataclass
class RungAdvanceMonitor:
    """Plateau, overfitting, and per-class forgetting monitor for a ladder rung.

    Fraction and resolution progression is never tied to an epoch count. A rung advances
    only when combined mAP quality stops improving (plateau) or when train/val divergence
    indicates overfitting on the current data manifold.
    """

    min_epochs: int
    patience: int
    min_delta: float
    best: float = -1.0
    stall: int = 0
    rescued_overfitting: bool = False
    forgetting_cooldown: int = 0
    lr_restart_cooldown: int = 0
    best_class_ap50: dict[str, float] = field(default_factory=dict)
    history: RungHistory = field(default_factory=RungHistory)

    def observe(
        self, trainer: Any, stage: YOLOLadderStage, metrics: EpochMetrics, rung_epochs: int
    ) -> None:
        """Record one epoch and apply plateau, overfitting, or forgetting interventions."""
        self.history.record(metrics)
        self._check_forgetting(trainer, metrics)
        self._check_lr_floor_plateau(trainer, metrics)

        if metrics.quality > self.best + self.min_delta:
            self.best = metrics.quality
            self.stall = 0
        else:
            self.stall += 1

        if rung_epochs >= self.min_epochs and self.stall >= self.patience:
            print(
                f"\n[GOVERNOR] [PLATEAU DETECTED] No quality improvement for "
                f"{self.stall} epochs at {stage.resolution}px @ "
                f"{stage.fraction * 100:.0f}% data (best quality "
                f"{self.best:.4f}). "
                f"Advancing to next ladder stage.",
                flush=True,
            )
            if hasattr(trainer, "stop"):
                trainer.stop = True

        if (
            rung_epochs >= self.min_epochs
            and len(self.history.train_loss) >= 4
            and not self.rescued_overfitting
        ):
            self._check_overfitting(trainer, stage)

    @staticmethod
    def _scale_optimizer_lr(trainer: Any, factor: float) -> float | None:
        """Scale all optimizer param-group LRs by ``factor``; return new primary LR."""
        opt = getattr(trainer, "optimizer", None)
        if opt is None or not getattr(opt, "param_groups", None):
            return None
        for pg in opt.param_groups:
            pg["lr"] = max(1e-6, float(pg.get("lr", 1e-4)) * factor)
        return float(opt.param_groups[0]["lr"])

    def _check_forgetting(self, trainer: Any, metrics: EpochMetrics) -> None:
        """Detect per-class AP50 regressions and dampen LR to prevent catastrophic forgetting."""
        if not metrics.class_ap50:
            return
        if self.forgetting_cooldown > 0:
            self.forgetting_cooldown -= 1
        drops: list[tuple[str, float, float]] = []
        for cls_name, ap in metrics.class_ap50.items():
            prev_best = self.best_class_ap50.get(cls_name, 0.0)
            if prev_best >= 0.50 and (prev_best - ap) >= 0.06:
                drops.append((cls_name, prev_best, ap))
            if ap > prev_best:
                self.best_class_ap50[cls_name] = ap
        if drops and self.forgetting_cooldown == 0:
            drops.sort(key=lambda item: item[1] - item[2], reverse=True)
            top = ", ".join(f"{c}: {b:.3f}->{a:.3f}" for c, b, a in drops[:3])
            new_lr = self._scale_optimizer_lr(trainer, 0.7)
            self.forgetting_cooldown = 3
            lr_msg = f" | Dampened LR -> {new_lr:.6f}" if new_lr is not None else ""
            print(
                f"\n[GOVERNOR] [FORGETTING GUARD] Per-class AP50 regression detected "
                f"({len(drops)} classes: {top}){lr_msg}",
                flush=True,
            )

    def _check_lr_floor_plateau(self, trainer: Any, metrics: EpochMetrics) -> None:
        """Trigger a bounded LR warm-restart when stalled at LR floor below P/R targets."""
        if self.lr_restart_cooldown > 0:
            self.lr_restart_cooldown -= 1
            return
        val_losses = self.history.val_loss
        if len(val_losses) < 4 or metrics.lr > 1e-4:
            return
        if metrics.precision >= 0.78 and metrics.recall >= 0.72:
            return
        val_delta = abs(val_losses[-1] - val_losses[-4])
        if val_delta >= 0.002:
            return
        target_lr = min(3e-4, max(metrics.lr * 3.0, 1.5e-4))
        opt = getattr(trainer, "optimizer", None)
        if opt is None or not getattr(opt, "param_groups", None):
            return
        for pg in opt.param_groups:
            pg["lr"] = target_lr
        cls_msg = ""
        args = getattr(trainer, "args", None)
        if metrics.precision < 0.75 and args is not None and hasattr(args, "cls"):
            new_cls = min(1.20, float(getattr(args, "cls", 0.5)) + 0.10)
            args.cls = new_cls
            cls_msg = f" | cls -> {new_cls:.2f}"
        self.lr_restart_cooldown = 6
        print(
            f"\n[GOVERNOR] [LR-FLOOR WARM RESTART] Val_Loss flat (delta={val_delta:.5f}) "
            f"at LR={metrics.lr:.6f} with P={metrics.precision:.4f}/R={metrics.recall:.4f} "
            f"below target -> LR={target_lr:.6f}{cls_msg}",
            flush=True,
        )

    def _check_overfitting(self, trainer: Any, stage: YOLOLadderStage) -> None:
        history = self.history
        losses, val_losses, maps = history.train_loss, history.val_loss, history.map50
        train_trend = losses[-1] - losses[-3]
        val_trend = val_losses[-1] - val_losses[-3]
        val_consecutive_rise = (
            val_losses[-1] > val_losses[-2] > val_losses[-3] and losses[-1] <= losses[-2]
        )
        map_stagnant = (max(maps[-3:]) <= max(maps[:-3]) + 0.002) and (train_trend < -0.05)
        if not ((train_trend < -0.05 and val_trend > 0.05) or val_consecutive_rise or map_stagnant):
            return
        self.rescued_overfitting = True
        if stage.fraction >= 0.99:
            new_lr = self._scale_optimizer_lr(trainer, 0.5)
            lr_msg = f" Dampened LR -> {new_lr:.6f}." if new_lr is not None else ""
            print(
                "\n[GOVERNOR] [OVERFITTING DAMPEN] Final-stage overfitting detected "
                f"({stage.resolution}px @ 100%). Train Trend: {train_trend:+.4f} | "
                f"Val Trend: {val_trend:+.4f}.{lr_msg}",
                flush=True,
            )
            return
        print(
            "\n[GOVERNOR] [OVERFITTING RESCUE] Overfitting attractor "
            "detected on "
            f"data manifold ({stage.fraction * 100:.0f}% @ "
            f"{stage.resolution}px rung). "
            f"Train Trend: {train_trend:+.4f} | Val Trend: "
            f"{val_trend:+.4f}. "
            "Halting stage early to expand dataset manifold and "
            "introduce sample variety!",
            flush=True,
        )
        if hasattr(trainer, "stop"):
            trainer.stop = True


@dataclass(frozen=True)
class EpochHookSpec:
    """Per-call-site behaviour of ``GovernedEpochHook``.

    ``summary_label`` heads the epoch summary line, ``default_total`` is the epoch ceiling
    shown when the trainer has none, ``top_res`` is the resolution a rung must reach before
    SOTA can end training (``None`` for SOTA extension cycles, which always qualify),
    ``monitor`` decides rung advancement (``None`` on extension cycles), ``cancel_first``
    checks cancellation before anything else, and ``failure_log`` names the hook in logs.
    """

    summary_label: str
    default_total: int
    failure_log: str
    top_res: int | None = None
    monitor: RungAdvanceMonitor | None = None
    cancel_first: bool = False


_HISTORY_HEADERS = (
    "epoch",
    "timestamp",
    "is_best",
    "checkpoint_path",
    "epoch_time",
    "grad_norm",
    "lr",
    "map50",
    "map50-95",
    "precision",
    "recall",
    "f1",
    "tightness",
    "data",
    "temp",
    "clamp",
    "cooldown",
    "batch",
    "accumulation",
    "stress",
    "quality_score",
    "train_loss",
    "val_loss",
    "val_time",
)


def _append_yolo_history_row(
    hub_dir: Path,
    global_epoch: int,
    m: EpochMetrics,
    stage: YOLOLadderStage,
    is_best: bool,
) -> None:
    """Append one epoch row to ``hub_dir / 'history.csv'`` for YOLO runs."""
    history_path = hub_dir / "history.csv"
    quality_score = (m.map50 * 50.0) + (m.map50_95 * 50.0)
    row = {
        "epoch": str(global_epoch),
        "timestamp": str(int(time.time())),
        "is_best": "1" if is_best else "0",
        "checkpoint_path": "checkpoints/best.pth" if is_best else "checkpoints/latest.pth",
        "epoch_time": "",
        "grad_norm": "",
        "lr": f"{m.lr:.8f}",
        "map50": f"{m.map50:.4f}",
        "map50-95": f"{m.map50_95:.4f}",
        "precision": f"{m.precision:.4f}",
        "recall": f"{m.recall:.4f}",
        "f1": f"{m.f1:.4f}",
        "tightness": f"{m.tightness:.4f}",
        "data": f"{stage.fraction:.2f}",
        "temp": "1.5000",
        "clamp": "15.0",
        "cooldown": "0",
        "batch": str(stage.batch_size),
        "accumulation": "1",
        "stress": "0.000000",
        "quality_score": f"{quality_score:.4f}",
        "train_loss": f"{m.train_loss:.8f}",
        "val_loss": f"{m.val_loss:.8f}",
        "val_time": "",
    }
    try:
        hub_dir.mkdir(parents=True, exist_ok=True)
        write_header = not history_path.is_file() or history_path.stat().st_size == 0
        if not write_header:
            with history_path.open("r", encoding="utf-8", newline="") as rf:
                existing_header = next(csv.reader(rf), [])
            headers = existing_header if existing_header else list(_HISTORY_HEADERS)
        else:
            headers = list(_HISTORY_HEADERS)
        with history_path.open("a", encoding="utf-8", newline="") as wf:
            writer = csv.DictWriter(wf, fieldnames=headers, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow(row)
    except OSError as exc:
        logger.debug("Non-fatal YOLO history.csv write error: %s", exc)


@dataclass(eq=False)
class GovernedEpochHook:
    """``on_fit_epoch_end`` hook: telemetry, checkpoint sync, SOTA and rung advancement."""

    governor: YoloRunMixin
    stage: YOLOLadderStage
    prior_epochs: int
    target_dir: Path
    spec: EpochHookSpec
    recorded: set[int] = field(default_factory=set, init=False)
    epochs_recorded: int = field(default=0, init=False)

    def __call__(self, trainer: Any) -> None:
        """Process one finished epoch; expected failures are logged, never fatal."""
        gov = self.governor
        if self.spec.cancel_first:
            stop_if_cancelled(gov.cancel_check, trainer)
        try:
            curr_global = int(getattr(trainer, "epoch", 0)) + 1
            if curr_global in self.recorded:
                return
            self.recorded.add(curr_global)
            self.epochs_recorded = curr_global - self.prior_epochs
            metrics = EpochMetrics.from_trainer(trainer)
            self._record(trainer, curr_global, metrics)
            if self._sota_reached(metrics) and hasattr(trainer, "stop"):
                trainer.stop = True
            stop_if_cancelled(gov.cancel_check, trainer)
            if self.spec.monitor is not None:
                self.spec.monitor.observe(trainer, self.stage, metrics, self.epochs_recorded)
            if gov.on_epoch_end is not None:
                gov.on_epoch_end(curr_global, self._stream_payload(curr_global, metrics))
        except (InterruptedError, KeyboardInterrupt):
            raise
        except _EPOCH_CALLBACK_ERRORS:
            # Boundary: Ultralytics callback wrapping caller-supplied on_epoch_end;
            # an expected failure is logged with traceback and must not abort the
            # Ultralytics fit loop.
            logger.exception(self.spec.failure_log)

    def _record(self, trainer: Any, global_epoch: int, m: EpochMetrics) -> None:
        """Update best metrics, write the telemetry row, print the summary and sync."""
        gov, stage = self.governor, self.stage
        best = gov.best_overall_metrics
        is_best = m.map50_95 > best.get("map50_95", 0.0)
        for key, val in (
            ("map50", m.map50),
            ("map50_95", m.map50_95),
            ("precision", m.precision),
            ("recall", m.recall),
            ("f1", m.f1),
            ("tightness", m.tightness),
        ):
            if val > best.get(key, 0.0):
                best[key] = val
        telemetry_metrics: dict[str, float] = {
            "map50": m.map50,
            "map50_95": m.map50_95,
            "precision": m.precision,
            "recall": m.recall,
            "f1": m.f1,
            "tightness": m.tightness,
            "box_loss": m.box_loss,
            "cls_loss": m.cls_loss,
            "dfl_loss": m.dfl_loss,
        }
        for c_name, val in m.class_ap50.items():
            telemetry_metrics[f"map50_{c_name}"] = val
        for c_name, val in m.class_ap50_95.items():
            telemetry_metrics[f"map50_95_{c_name}"] = val

        gov.telemetry.write_epoch_row(
            EpochRow(
                epoch=global_epoch,
                losses=EpochLosses(train_loss=m.train_loss, val_loss=m.val_loss, lr=m.lr),
                metrics=telemetry_metrics,
                quality_score=(m.map50 * 50.0) + (m.map50_95 * 50.0),
                governor_state={
                    "input_size": stage.resolution,
                    "sample_fraction": stage.fraction,
                    "batch_size": stage.batch_size,
                    "accumulation_steps": 1,
                    "cooldown_remaining": 0,
                },
                stress=0.0,
            )
        )
        _append_yolo_history_row(gov.models_hub_dir, global_epoch, m, stage, is_best)
        summary_msg = (
            f"\n[GOVERNOR] [{self.spec.summary_label} "
            f"{global_epoch}/{int(getattr(trainer, 'epochs', self.spec.default_total))} "
            "SUMMARY] "
            f"Train Loss: {m.train_loss:.4f} | Val Loss: {m.val_loss:.4f} "
            f"(Box: {m.box_loss:.4f}, Cls: {m.cls_loss:.4f}, Dfl: {m.dfl_loss:.4f}) | "
            f"mAP50: {m.map50:.4f} | mAP50-95: {m.map50_95:.4f} | "
            f"P: {m.precision:.4f} | R: {m.recall:.4f} | F1: {m.f1:.4f} | "
            f"Tight: {m.tightness:.3f}"
        )
        if m.class_ap50:
            ranked = sorted(m.class_ap50.items(), key=lambda kv: kv[1])
            worst = [f"{c}: {v:.3f}" for c, v in ranked[:3]]
            summary_msg += f" | Worst Classes mAP50: [{', '.join(worst)}]"
        print(summary_msg, flush=True)
        # Synchronize checkpoints and metrics CSV to the models hub
        gov.synchronize_checkpoints(
            self.target_dir,
            stage.resolution,
            fraction=stage.fraction,
            stage_index=stage.stage_index,
            global_epoch=global_epoch,
        )

    def _sota_reached(self, m: EpochMetrics) -> bool:
        """Mark SOTA on the governor when all targets are met on a qualifying rung."""
        gov, stage = self.governor, self.stage
        targets = gov.sota_targets
        met = (
            m.map50 >= targets.get("map50", 0.54)
            and m.map50_95 >= targets.get("map50_95", 0.39)
            and m.precision >= targets.get("precision", 0.0)
            and m.recall >= targets.get("recall", 0.0)
            and m.f1 >= targets.get("f1", 0.0)
            and m.tightness >= targets.get("tightness", 0.0)
        )
        if self.spec.top_res is not None:
            met = met and stage.resolution >= self.spec.top_res and stage.fraction >= 0.99
        if met:
            gov.sota_achieved = True
        return met

    def _stream_payload(self, global_epoch: int, m: EpochMetrics) -> dict[str, float]:
        stage = self.stage
        return {
            "epoch": float(global_epoch),
            "map50": m.map50,
            "map50_95": m.map50_95,
            "precision": m.precision,
            "recall": m.recall,
            "f1": m.f1,
            "tightness": m.tightness,
            "train_loss": m.train_loss,
            "val_loss": m.val_loss,
            "resolution": float(stage.resolution),
            "data_fraction": float(stage.fraction),
            "batch_size": float(stage.batch_size),
            "governor_active": 1.0,
        }
