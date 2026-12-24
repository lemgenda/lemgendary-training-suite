"""Telemetry engine: metrics.csv schema management, row logging, and Quality Score math."""

import logging
import math
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from training.checkpoint.manager import _resilient_replace
from training.governance.metrics import FACE_DETECTION_METRICS
from training.governance.quality_score import score_metrics
from training.telemetry.csv_merge import merge_epoch_csv_files
from training.telemetry.schemas import (
    VISION_METRIC_COLUMNS as _VISION_METRICS,
)
from training.utils.atomic import remove_temp_file_safely
from training.utils.lazy_imports import load_mean_average_precision

# --- 2026 Resilience: Extended Mathematical Governance (SSOT Delegation) ---
logger = logging.getLogger("lemtrain.telemetry")


@dataclass(frozen=True)
class EpochLosses:
    """Train/validation loss and learning rate of one epoch."""

    train_loss: float
    val_loss: float
    lr: float


@dataclass(frozen=True)
class ForexRowTag:
    """Forex-only columns: pair count (``None`` uses the governor's ``input_size``), phase, fold."""

    num_pairs: int | None = None
    phase: int = 1
    fold: int = 1


@dataclass(frozen=True)
class EpochRow:
    """One metrics.csv row: losses, metrics, Quality Score and the pre-audit governor state.

    ``forex`` is written for Forex models only.
    """

    epoch: int
    losses: EpochLosses
    metrics: dict[str, Any]
    quality_score: float
    governor_state: dict[str, Any] | None
    stress: float
    forex: ForexRowTag = ForexRowTag()


def _governor_columns(gov: dict[str, Any] | None) -> str:
    """Format the Data,Temp,Clamp,Cooldown,Batch,Accumulation columns."""
    data = gov.get("sample_fraction", 0.15) if gov else 0.15
    temp = gov.get("softmax_temp", 1.5) if gov else 1.5
    clamp = gov.get("logit_clamp", 15.0) if gov else 15.0
    cooldown = gov.get("cooldown_remaining", 0) if gov else 0
    batch = gov.get("batch_size", 1) if gov else 1
    accum = gov.get("accumulation_steps", 24) if gov else 24
    return f"{data:.2f},{temp:.4f},{clamp:.1f},{cooldown},{batch},{accum}"


def _epoch_index(epoch: int) -> int:
    return epoch if epoch >= 1 else epoch + 1


def _cell(value: Any) -> str:
    """A ``.4f`` metric cell; empty when the value was not measured (absent, NaN, None).

    An unmeasured metric is never written as ``0`` or as a substitute value (R2-T10);
    ``+inf``/``-inf`` (e.g. the profit factor of a run without losses) are kept.
    """
    if value is None:
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    return "" if math.isnan(number) else f"{number:.4f}"


def _metric_columns(metrics: dict[str, Any], names: tuple[str, ...]) -> str:
    """Format ``names`` from ``metrics`` as comma-separated cells (missing = empty)."""
    return ",".join(_cell(metrics.get(name)) for name in names)


_FOREX_METRICS = (
    "dir_acc",
    "win_rate",
    "profit_factor",
    "sharpe_ratio",
    "sortino_ratio",
    "max_drawdown",
    "tp_mae",
    "sl_mae",
)


def _forex_line(row: EpochRow) -> tuple[str, tuple[str, ...]]:
    """Return the 24-column Forex CSV line and its (phase, fold, epoch) key."""
    gov = row.governor_state
    epoch_idx = _epoch_index(row.epoch)
    pairs = (
        row.forex.num_pairs
        if row.forex.num_pairs is not None
        else (gov.get("input_size", 16) if gov else 16)
    )
    new_line = (
        f"{row.forex.phase},{row.forex.fold},{epoch_idx},{row.losses.train_loss:.8f},"
        f"{row.losses.val_loss:.8f},{row.losses.lr:.8f},"
        f"{_metric_columns(row.metrics, _FOREX_METRICS)},{_cell(row.metrics.get('dir_entropy'))},"
        f"{_cell(row.quality_score)},{pairs},{_governor_columns(gov)},{row.stress:.6f}\n"
    )
    return new_line, (str(row.forex.phase), str(row.forex.fold), str(epoch_idx))


def _spatial_line(row: EpochRow, names: tuple[str, ...]) -> tuple[str, tuple[str, ...]]:
    """Return a spatial-model CSV line with the ``names`` metric columns and its (epoch,) key."""
    gov = row.governor_state
    epoch_idx = _epoch_index(row.epoch)
    res = gov.get("input_size", 512) if gov else 512
    new_line = (
        f"{epoch_idx},{row.losses.train_loss:.8f},{row.losses.val_loss:.8f},{row.losses.lr:.8f},"
        f"{_metric_columns(row.metrics, names)},{_cell(row.quality_score)},"
        f"{res},{_governor_columns(gov)},{row.stress:.6f}\n"
    )
    return new_line, (str(epoch_idx),)


def _vision_line(row: EpochRow) -> tuple[str, tuple[str, ...]]:
    """Return the vision restoration CSV line and its (epoch,) key."""
    return _spatial_line(row, _RESTORATION_METRICS)


def _face_detection_line(row: EpochRow) -> tuple[str, tuple[str, ...]]:
    """Return the 17-column single-box face detection CSV line and its (epoch,) key."""
    return _spatial_line(row, FACE_DETECTION_METRICS)


def _face_line(row: EpochRow) -> tuple[str, tuple[str, ...]]:
    """Return the face restoration (CodeFormer) CSV line and its (epoch,) key."""
    return _spatial_line(row, _FACE_METRICS)


def _quality_line(row: EpochRow) -> tuple[str, tuple[str, ...]]:
    """Return the quality assessment (PLCC, SRCC) CSV line and its (epoch,) key."""
    return _spatial_line(row, _QUALITY_METRICS)


def _quality_technical_line(row: EpochRow) -> tuple[str, tuple[str, ...]]:
    """Return the quality assessment (PLCC, SRCC, Rank_Margin) CSV line and its (epoch,) key."""
    return _spatial_line(row, _QUALITY_TECHNICAL_METRICS)


def _classification_line(row: EpochRow) -> tuple[str, tuple[str, ...]]:
    """Return the classification (Accuracy) CSV line and its (epoch,) key."""
    return _spatial_line(row, _CLASSIFICATION_METRICS)


def _segmentation_line(row: EpochRow) -> tuple[str, tuple[str, ...]]:
    """Return the segmentation (mIoU) CSV line and its (epoch,) key."""
    return _spatial_line(row, _SEGMENTATION_METRICS)


def _parameter_prediction_line(row: EpochRow) -> tuple[str, tuple[str, ...]]:
    """Return the parameter prediction (MAE) CSV line and its (epoch,) key."""
    return _spatial_line(row, _PARAMETER_PREDICTION_METRICS)


def _detection_line(row: EpochRow) -> tuple[str, tuple[str, ...]]:
    """Return the detection (mAP50, mAP50-95) CSV line and its (epoch,) key."""
    return _spatial_line(row, _DETECTION_METRICS)


def _llm_line(row: EpochRow) -> tuple[str, tuple[str, ...]]:
    """Return the Causal LLM instruction-tuning CSV line and its (epoch,) key."""
    return _spatial_line(row, _LLM_METRICS)


@dataclass(frozen=True)
class CsvLayout:
    """Header and row writer of one ``metrics.csv`` layout."""

    header: str
    line: Callable[[EpochRow], tuple[str, tuple[str, ...]]]

    @property
    def columns(self) -> int:
        """Number of columns of the layout."""
        return len(self.header.strip().split(","))


_SPATIAL_TAIL = "Quality_Score,Res,Data,Temp,Clamp,Cooldown,Batch,Accumulation,Stress\n"

# SOTA Target Metrics Tuples
_RESTORATION_METRICS = ("psnr", "ssim", "lpips", "fid")
_FACE_METRICS = ("fid", "psnr", "ssim", "lpips")
_QUALITY_METRICS = ("plcc", "srcc")
_QUALITY_TECHNICAL_METRICS = ("plcc", "srcc", "rank_margin")
_CLASSIFICATION_METRICS = ("accuracy",)
_SEGMENTATION_METRICS = ("miou",)
_PARAMETER_PREDICTION_METRICS = ("mae",)
_DETECTION_METRICS = ("map50", "map50_95", "precision", "recall", "f1", "tightness")
_LLM_METRICS = ("eval_loss", "perplexity", "token_accuracy")

FOREX_LAYOUT = CsvLayout(
    header=(
        "Phase,Fold,Epoch,Train_Loss,Val_Loss,LR,DirAcc,WinRate,ProfitFactor,"
        "Sharpe,Sortino,MaxDD,TP_MAE,SL_MAE,DirEntropy,Quality_Score,Pairs,Data,"
        "Temp,Clamp,Cooldown,Batch,Accumulation,Stress\n"
    ),
    line=_forex_line,
)

RESTORATION_LAYOUT = CsvLayout(
    header="Epoch,Train_Loss,Val_Loss,LR,PSNR,SSIM,LPIPS,FID," + _SPATIAL_TAIL,
    line=_vision_line,
)
VISION_LAYOUT = RESTORATION_LAYOUT

FACE_LAYOUT = CsvLayout(
    header="Epoch,Train_Loss,Val_Loss,LR,FID,PSNR,SSIM,LPIPS," + _SPATIAL_TAIL,
    line=_face_line,
)

FACE_DETECTION_LAYOUT = CsvLayout(
    header="Epoch,Train_Loss,Val_Loss,LR,Box_IoU,AP50,AP50_95,Landmark_NME," + _SPATIAL_TAIL,
    line=_face_detection_line,
)

QUALITY_LAYOUT = CsvLayout(
    header="Epoch,Train_Loss,Val_Loss,LR,PLCC,SRCC," + _SPATIAL_TAIL,
    line=_quality_line,
)

QUALITY_TECHNICAL_LAYOUT = CsvLayout(
    header="Epoch,Train_Loss,Val_Loss,LR,PLCC,SRCC,Rank_Margin," + _SPATIAL_TAIL,
    line=_quality_technical_line,
)

CLASSIFICATION_LAYOUT = CsvLayout(
    header="Epoch,Train_Loss,Val_Loss,LR,Accuracy," + _SPATIAL_TAIL,
    line=_classification_line,
)

SEGMENTATION_LAYOUT = CsvLayout(
    header="Epoch,Train_Loss,Val_Loss,LR,mIoU," + _SPATIAL_TAIL,
    line=_segmentation_line,
)

PARAMETER_PREDICTION_LAYOUT = CsvLayout(
    header="Epoch,Train_Loss,Val_Loss,LR,MAE," + _SPATIAL_TAIL,
    line=_parameter_prediction_line,
)

DETECTION_LAYOUT = CsvLayout(
    header=(
        "Epoch,Train_Loss,Val_Loss,LR,mAP50,mAP50-95,Precision,Recall,F1,Tightness,"
        + _SPATIAL_TAIL
    ),
    line=_detection_line,
)

LLM_LAYOUT = CsvLayout(
    header="Epoch,Train_Loss,Val_Loss,LR,Eval_Loss,Perplexity,Token_Accuracy," + _SPATIAL_TAIL,
    line=_llm_line,
)

LEGACY_VISION_FULL_LAYOUT = CsvLayout(
    header=(
        "Epoch,Train_Loss,Val_Loss,LR,PLCC,SRCC,PSNR,SSIM,LPIPS,FID,mAP50,mAP50-95,"
        "Accuracy,Rank_Margin,MAE,mIoU,mAP_Medium,mAP_Hard,Accuracy_VQA," + _SPATIAL_TAIL
    ),
    line=lambda row: _spatial_line(row, _VISION_METRICS),
)

_LAYOUTS: dict[str, CsvLayout] = {
    "forex": FOREX_LAYOUT,
    "face_detection": FACE_DETECTION_LAYOUT,
    "restoration": RESTORATION_LAYOUT,
    "image": RESTORATION_LAYOUT,
    "face": FACE_LAYOUT,
    "quality": QUALITY_LAYOUT,
    "quality_technical": QUALITY_TECHNICAL_LAYOUT,
    "classification": CLASSIFICATION_LAYOUT,
    "segmentation": SEGMENTATION_LAYOUT,
    "parameter_prediction": PARAMETER_PREDICTION_LAYOUT,
    "detection": DETECTION_LAYOUT,
    "yolo": DETECTION_LAYOUT,
    "text_instruction": LLM_LAYOUT,
    "llm": LLM_LAYOUT,
}


def csv_layout(task_type: str) -> CsvLayout:
    """The ``metrics.csv`` layout of ``task_type`` (the restoration layout by default)."""
    norm = task_type.lower().strip() if task_type else ""
    return _LAYOUTS.get(norm, RESTORATION_LAYOUT)


def _extract_row_key(task_type: str, row_line: str) -> tuple[str, ...]:
    """Extract comparison key from existing row line."""
    parts = [p.strip() for p in row_line.split(",")]
    if task_type == "forex" and len(parts) >= 3:
        return (parts[0], parts[1], parts[2])
    if len(parts) >= 1:
        return (parts[0],)
    return ()


def _write_atomic_lines(target_path: Path, header: str, rows: list[str]) -> None:
    """Write lines atomically via temporary file and replace."""
    parent_dir = target_path.parent
    parent_dir.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_path_str = tempfile.mkstemp(
        prefix="metrics_out_", suffix=".tmp", dir=str(parent_dir)
    )
    tmp_path = Path(tmp_path_str)
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f_out:
            f_out.write(header if header.endswith("\n") else header + "\n")
            f_out.writelines(rows)
            f_out.flush()
            os.fsync(f_out.fileno())
        _resilient_replace(tmp_path, target_path)
    finally:
        remove_temp_file_safely(tmp_path)


class TelemetryEngine:
    """Owns a model's metrics.csv and computes Quality Score and auxiliary task metrics."""

    def __init__(self, export_dir: str, task_type: str = "image"):
        self.export_dir = export_dir
        self.task_type = task_type
        self.metrics_csv_path = os.path.join(export_dir, "metrics.csv")

    def validate_and_initialize_csv(self):
        """2026 Schema Guard: Force-rebuild or transition the CSV to hardware-aware parity."""
        schema_ok = False
        layout = csv_layout(self.task_type)
        expected_cols = layout.columns
        header_str = layout.header

        if os.path.exists(self.metrics_csv_path):
            try:
                with open(self.metrics_csv_path, "r", encoding="utf-8") as f:
                    header = f.readline().strip()
                    if len(header.split(",")) == expected_cols:
                        schema_ok = True
            except (OSError, UnicodeDecodeError) as e:
                logger.warning(
                    "Could not read metrics CSV header %s; treating schema as legacy: %s",
                    self.metrics_csv_path,
                    e,
                )

        if not schema_ok:
            legacy_path = self.metrics_csv_path.replace(".csv", "_legacy.csv")
            if os.path.exists(self.metrics_csv_path):
                try:
                    # Use atomic-friendly naming if legacy already exists
                    if os.path.exists(legacy_path):
                        legacy_path = legacy_path.replace(".csv", f"_{int(time.time())}.csv")
                    os.rename(self.metrics_csv_path, legacy_path)
                    print(
                        " [TELEMETRY] Legacy or corrupted metrics detected. Archiving to "
                        f"{os.path.basename(legacy_path)} and initializing "
                        f"{expected_cols}-column SOTA log."
                    )
                except OSError as e:
                    logger.warning(
                        "Could not archive legacy metrics CSV %s -> %s: %s",
                        self.metrics_csv_path,
                        legacy_path,
                        e,
                    )

            with open(self.metrics_csv_path, "w", encoding="utf-8") as f:
                f.write(header_str)
            if os.path.exists(legacy_path):
                merge_epoch_csv_files(
                    Path(self.metrics_csv_path),
                    Path(legacy_path),
                    target_headers=[c.strip() for c in header_str.strip().split(",")],
                )

    def write_epoch_row(self, row: EpochRow) -> None:
        """Append one epoch row to metrics.csv with deduplication and schema safety."""
        self.validate_and_initialize_csv()
        new_line, key_tuple = csv_layout(self.task_type).line(row)
        self._upsert_line(new_line, key_tuple)

    def _upsert_line(self, new_line: str, key_tuple: tuple[str, ...]) -> None:
        """Replace the row whose key equals ``key_tuple``, else append ``new_line``."""
        existing_lines = []
        if os.path.exists(self.metrics_csv_path):
            try:
                with open(self.metrics_csv_path, "r", encoding="utf-8") as f:
                    existing_lines = f.readlines()
            except OSError as err:
                logger.warning("Could not read %s for upsert: %s", self.metrics_csv_path, err)

        header = existing_lines[0] if existing_lines else csv_layout(self.task_type).header
        replaced = False
        updated_rows = []

        if existing_lines:
            for row in existing_lines[1:]:
                row_key = _extract_row_key(self.task_type, row)
                if row_key == key_tuple:
                    updated_rows.append(new_line)
                    replaced = True
                else:
                    updated_rows.append(row if row.endswith("\n") else row + "\n")

        if not replaced:
            updated_rows.append(new_line)

        _write_atomic_lines(Path(self.metrics_csv_path), header, updated_rows)

    def compute_quality_score(self, curr_metrics, sota_targets, task_type):
        """Quality score of one epoch's metrics (see ``training.governance.quality_score``).

        Restoration, enhancement and face models score ``PSNR + 20*SSIM - 20*LPIPS`` on
        every epoch; FID stays out of the score. Other tasks use the weighted sum of the
        SOTA targets measured this epoch; an absent target contributes nothing.
        Returns ``(score, collapsed)``; ``collapsed`` flags a NaN or negative PLCC/SRCC
        of a quality model (Metric Singularity and Polarity Shield).
        """
        if task_type == "quality":
            plcc_val = curr_metrics.get("plcc", 0.0)
            srcc_val = curr_metrics.get("srcc", 0.0)
            if np.isnan(plcc_val) or np.isnan(srcc_val) or plcc_val < 0.0 or srcc_val < 0.0:
                return 0.0, True
        return score_metrics(curr_metrics, sota_targets, task_type), False

    def calculate_miou(self, preds, targets):
        """2026 mIoU Integration for ParseNet."""
        # preds: logits [B, C, H, W]
        # targets: [B, H, W]
        try:
            pred_class = torch.argmax(preds, dim=1)
            intersection = torch.logical_and(targets > 0, pred_class == targets).sum().item()
            union = torch.logical_or(targets > 0, pred_class > 0).sum().item()
            if union == 0:
                return 0.0
            return float(intersection) / float(union)
        except (RuntimeError, TypeError, AttributeError, IndexError) as exc:
            logger.warning("mIoU computation failed; reporting 0.0: %s", exc)
            return 0.0

    def calculate_vqa_accuracy(self, preds, targets):
        """2026 VQA Accuracy via string exact match or contained match."""
        try:
            if not isinstance(preds, list) or not isinstance(targets, list):
                return 0.0
            correct = 0
            for p, t in zip(preds, targets):
                p_clean = str(p).lower().strip()
                t_clean = str(t).lower().strip()
                if t_clean in p_clean or p_clean in t_clean:
                    correct += 1
            return float(correct) / max(1, len(targets))
        except (TypeError, ValueError) as exc:
            logger.warning("VQA accuracy computation failed; reporting 0.0: %s", exc)
            return 0.0

    # Multi-box COCO mAP. The single-box RetinaFace metrics live in
    # ``training.training.face_detection_metrics``.
    def calculate_map(self, preds, targets):
        """2026 mAP Hooks for Detection (YOLO/Face)."""
        try:
            # preds/targets: lists of dicts {'boxes': [N,4], 'scores': [N], 'labels': [N]}
            map_metric = load_mean_average_precision()(iou_type="bbox")
            map_metric.update(preds, targets)
            res = map_metric.compute()
            return res.get("map_50", torch.tensor(0.0)).item(), res.get(
                "map", torch.tensor(0.0)
            ).item()
        except (ImportError, RuntimeError, ValueError, TypeError, KeyError, AttributeError) as e:
            logger.warning("mAP evaluation failed; reporting 0.0: %s", e)
            return 0.0, 0.0
