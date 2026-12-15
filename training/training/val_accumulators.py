"""Running validation totals, grouped by metric family.

The flat snapshot written into intra-epoch progress checkpoints (``val_accumulators``) keeps
its historical key names and order; :meth:`ValAccumulators.snapshot` and
:meth:`ValAccumulators.restore` translate between it and the groups.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, fields
from typing import Any

# Field metadata marking totals that are not part of the progress-checkpoint snapshot.
_TRANSIENT = {"snapshot": False}


@dataclass
class ImageTotals:
    """Reconstruction fidelity totals (SSIM, MSE, LPIPS, FID batches)."""

    total_ssim: float = 0.0
    total_mse: float = 0.0
    total_lpips: float = 0.0
    lpips_count: int = 0
    fid_batches_accumulated: int = 0
    has_image_metrics: bool = False
    # True when the FID real/fake feature sets no longer cover the same images (a failed
    # half-pair, or a resumed pass whose Inception state was not saved); FID is then dropped.
    fid_incomplete: bool = field(default=False, metadata=_TRANSIENT)


@dataclass
class ForexDirectionTotals:
    """Directional prediction totals of Forex models."""

    has_forex_metrics: bool = False
    total_forex_samples: int = 0
    correct_forex_samples: int = 0
    total_trades: int = 0
    winning_trades: int = 0
    total_forex_entropy: float = 0.0
    calib_bin_counts: list[int] = field(default_factory=lambda: [0] * 10, metadata=_TRANSIENT)
    calib_bin_correct: list[int] = field(default_factory=lambda: [0] * 10, metadata=_TRANSIENT)
    calib_bin_conf_sum: list[float] = field(
        default_factory=lambda: [0.0] * 10, metadata=_TRANSIENT
    )


@dataclass
class ForexTradeTotals:
    """Take-profit / stop-loss errors and simulated trade returns of Forex models."""

    total_tp_mae: float = 0.0
    total_sl_mae: float = 0.0
    total_mag_samples: int = 0
    trade_returns: list[float] = field(default_factory=list)
    # Outcome of each trade in units of its stop-loss risk (``training.training.forex_equity``).
    trade_risk_multiples: list[float] = field(default_factory=list)


@dataclass
class QualityTotals:
    """Quality-assessment scores (NIMA / AARD) and the rank-margin loss."""

    quality_preds_list: list[float] = field(default_factory=list)
    quality_targets_list: list[float] = field(default_factory=list)
    total_rank_margin_loss: float = field(default=0.0, metadata=_TRANSIENT)
    rank_margin_count: int = field(default=0, metadata=_TRANSIENT)


@dataclass
class TaskTotals:
    """Classification, parameter-prediction and segmentation totals."""

    total_cls_correct: int = 0
    total_cls_samples: int = 0
    total_upn_mae: float = 0.0
    upn_mae_count: int = 0
    total_miou_inter: float = 0.0
    total_miou_union: float = 0.0


@dataclass
class FaceDetectionTotals:
    """One entry per validation image of the single-box face detector (RetinaFace).

    The confidence and the box IoU of each image, whether it holds a labelled face, and
    the landmark NME of each face image with labelled landmarks
    (``training.training.face_detection_metrics``).
    """

    face_confidences: list[float] = field(default_factory=list)
    face_ious: list[float] = field(default_factory=list)
    face_present: list[bool] = field(default_factory=list)
    face_nme: list[float] = field(default_factory=list)


@dataclass
class LlmTotals:
    """Next-token accuracy totals of causal LLMs (labels ``!= -100``)."""

    total_llm_correct_tokens: int = 0
    total_llm_valid_tokens: int = 0


@dataclass
class ImageMetricModules:
    """Lazily built LPIPS and FID modules: None before the first try, False after a failure."""

    lpips: Any = None
    fid: Any = None


@dataclass
class ForexTotals:
    """Forex direction and trade totals."""

    direction: ForexDirectionTotals = field(default_factory=ForexDirectionTotals)
    trades: ForexTradeTotals = field(default_factory=ForexTradeTotals)


@dataclass
class VisionTaskTotals:
    """Classification / segmentation / parameter totals and the face detection records."""

    scalar: TaskTotals = field(default_factory=TaskTotals)
    faces: FaceDetectionTotals = field(default_factory=FaceDetectionTotals)


_Group = (
    ImageTotals
    | ForexDirectionTotals
    | ForexTradeTotals
    | QualityTotals
    | TaskTotals
    | FaceDetectionTotals
    | LlmTotals
)


def _snapshot_items(group: _Group) -> Iterator[tuple[str, Any]]:
    for spec in fields(group):
        if spec.metadata.get("snapshot", True):
            value = getattr(group, spec.name)
            yield spec.name, list(value) if isinstance(value, list) else value


def _restore_group(group: _Group, saved: dict[str, Any]) -> None:
    for spec in fields(group):
        if spec.metadata.get("snapshot", True):
            current = getattr(group, spec.name)
            setattr(group, spec.name, type(current)(saved.get(spec.name, current)))


@dataclass
class ValAccumulators:
    """All running totals of one validation pass."""

    total_loss: float = 0.0
    image: ImageTotals = field(default_factory=ImageTotals)
    forex: ForexTotals = field(default_factory=ForexTotals)
    quality: QualityTotals = field(default_factory=QualityTotals)
    vision_tasks: VisionTaskTotals = field(default_factory=VisionTaskTotals)
    llm: LlmTotals = field(default_factory=LlmTotals)
    modules: ImageMetricModules = field(default_factory=ImageMetricModules)

    @property
    def tasks(self) -> TaskTotals:
        """Classification, parameter-prediction and segmentation totals."""
        return self.vision_tasks.scalar

    @property
    def faces(self) -> FaceDetectionTotals:
        """Per-image records of the single-box face detector."""
        return self.vision_tasks.faces

    @property
    def direction(self) -> ForexDirectionTotals:
        """Forex direction totals."""
        return self.forex.direction

    @property
    def trades(self) -> ForexTradeTotals:
        """Forex take-profit / stop-loss and trade-return totals."""
        return self.forex.trades

    def _groups(self) -> tuple[_Group, ...]:
        return (
            self.image,
            self.direction,
            self.trades,
            self.quality,
            self.tasks,
            self.faces,
            self.llm,
        )

    def snapshot(self) -> dict[str, Any]:
        """Return the flat progress-checkpoint snapshot (lists are copied)."""
        snap: dict[str, Any] = {"total_loss": self.total_loss}
        for group in self._groups():
            snap.update(_snapshot_items(group))
        return snap

    def restore(self, saved: dict[str, Any]) -> None:
        """Load totals from a progress-checkpoint snapshot; missing keys keep their defaults."""
        self.total_loss = float(saved.get("total_loss", 0.0))
        for group in self._groups():
            _restore_group(group, saved)

    def transient_payload(self) -> dict[str, Any]:
        """Return transient histogram counters not persisted in progress checkpoints."""
        return {
            "calib_bin_counts": list(self.direction.calib_bin_counts),
            "calib_bin_correct": list(self.direction.calib_bin_correct),
            "calib_bin_conf_sum": list(self.direction.calib_bin_conf_sum),
            "total_rank_margin_loss": self.quality.total_rank_margin_loss,
            "rank_margin_count": self.quality.rank_margin_count,
        }

    def restore_transient(self, saved: dict[str, Any]) -> None:
        """Restore transient counters after DDP reduction."""
        if "calib_bin_counts" in saved:
            self.direction.calib_bin_counts = [int(v) for v in saved["calib_bin_counts"]]
        if "calib_bin_correct" in saved:
            self.direction.calib_bin_correct = [int(v) for v in saved["calib_bin_correct"]]
        if "calib_bin_conf_sum" in saved:
            self.direction.calib_bin_conf_sum = [float(v) for v in saved["calib_bin_conf_sum"]]
        self.quality.total_rank_margin_loss = float(saved.get("total_rank_margin_loss", 0.0))
        self.quality.rank_margin_count = int(saved.get("rank_margin_count", 0))


_BOOL_KEYS = frozenset({"has_image_metrics", "has_forex_metrics", "fid_incomplete"})
_LIST_KEYS = frozenset(
    {
        "trade_returns",
        "trade_risk_multiples",
        "quality_preds_list",
        "quality_targets_list",
        "face_confidences",
        "face_ious",
        "face_present",
        "face_nme",
    }
)
_SENTINEL = object()


def merge_ddp_accumulators(
    rank_payloads: Sequence[tuple[int, dict[str, Any], dict[str, Any]]],
) -> tuple[int, dict[str, Any], dict[str, Any]]:
    """Combine per-rank ``(step_count, snapshot, transient)`` payloads across DDP ranks.

    Numeric scalar accumulators are summed, boolean flags OR-ed, calibration histograms
    summed element-wise, and strided per-rank sample lists interleaved back into fold order.
    """
    if not rank_payloads:
        return 0, {}, {}
    total_steps = sum(int(step) for step, _, _ in rank_payloads)
    first_snap = rank_payloads[0][1]
    merged_snap: dict[str, Any] = {}
    for key, val in first_snap.items():
        if key in _BOOL_KEYS:
            merged_snap[key] = any(bool(snap.get(key, False)) for _, snap, _ in rank_payloads)
        elif key in _LIST_KEYS:
            rank_lists = [list(snap.get(key, [])) for _, snap, _ in rank_payloads]
            merged_snap[key] = [
                item
                for interleaved in itertools.zip_longest(*rank_lists, fillvalue=_SENTINEL)
                for item in interleaved
                if item is not _SENTINEL
            ]
        elif isinstance(val, int):
            merged_snap[key] = sum(int(snap.get(key, 0)) for _, snap, _ in rank_payloads)
        elif isinstance(val, float):
            merged_snap[key] = sum(float(snap.get(key, 0.0)) for _, snap, _ in rank_payloads)
        else:
            merged_snap[key] = val

    merged_trans: dict[str, Any] = {
        "calib_bin_counts": [
            sum(int(trans.get("calib_bin_counts", [0] * 10)[i]) for _, _, trans in rank_payloads)
            for i in range(10)
        ],
        "calib_bin_correct": [
            sum(int(trans.get("calib_bin_correct", [0] * 10)[i]) for _, _, trans in rank_payloads)
            for i in range(10)
        ],
        "calib_bin_conf_sum": [
            sum(
                float(trans.get("calib_bin_conf_sum", [0.0] * 10)[i])
                for _, _, trans in rank_payloads
            )
            for i in range(10)
        ],
        "total_rank_margin_loss": sum(
            float(trans.get("total_rank_margin_loss", 0.0)) for _, _, trans in rank_payloads
        ),
        "rank_margin_count": sum(
            int(trans.get("rank_margin_count", 0)) for _, _, trans in rank_payloads
        ),
    }
    return total_steps, merged_snap, merged_trans
