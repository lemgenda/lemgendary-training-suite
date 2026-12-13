"""Telemetry package: exports atomic recorders, schemas, and validators.

Public names resolve lazily (PEP 562) so importing a light submodule such as
``training.telemetry.csv_merge`` does not eagerly load ``torch``,
``training.checkpoint``, or ``models.factory`` during sidecar server startup.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from training.utils.lazy_imports import resolve_lazy_export

_EXPORTS: dict[str, str] = {
    "COMMON_HISTORY_COLUMNS": "training.telemetry.schemas",
    "COMMON_STEP_COLUMNS": "training.telemetry.schemas",
    "FACE_DETECTION_LAYOUT": "training.telemetry.engine",
    "FACE_DETECTION_METRIC_COLUMNS": "training.telemetry.schemas",
    "FOREX_METRIC_COLUMNS": "training.telemetry.schemas",
    "GOVERNOR_TELEMETRY_COLUMNS": "training.telemetry.schemas",
    "LLM_METRIC_COLUMNS": "training.telemetry.schemas",
    "VISION_METRIC_COLUMNS": "training.telemetry.schemas",
    "YOLO_METRIC_COLUMNS": "training.telemetry.schemas",
    "AtomicCsvRecorder": "training.telemetry.recorder",
    "EpochLosses": "training.telemetry.engine",
    "EpochRow": "training.telemetry.engine",
    "ForexRowTag": "training.telemetry.engine",
    "HistoryRecord": "training.telemetry.schemas",
    "StepRecord": "training.telemetry.schemas",
    "TaskFamily": "training.telemetry.schemas",
    "TelemetryCsvValidator": "training.telemetry.validator",
    "TelemetryEngine": "training.telemetry.engine",
    "TelemetrySchemaError": "training.telemetry.validator",
    "csv_layout": "training.telemetry.engine",
}

if TYPE_CHECKING:
    from training.telemetry.engine import (
        FACE_DETECTION_LAYOUT,
        EpochLosses,
        EpochRow,
        ForexRowTag,
        TelemetryEngine,
        csv_layout,
    )
    from training.telemetry.recorder import AtomicCsvRecorder
    from training.telemetry.schemas import (
        COMMON_HISTORY_COLUMNS,
        COMMON_STEP_COLUMNS,
        FACE_DETECTION_METRIC_COLUMNS,
        FOREX_METRIC_COLUMNS,
        GOVERNOR_TELEMETRY_COLUMNS,
        LLM_METRIC_COLUMNS,
        VISION_METRIC_COLUMNS,
        YOLO_METRIC_COLUMNS,
        HistoryRecord,
        StepRecord,
        TaskFamily,
    )
    from training.telemetry.validator import TelemetryCsvValidator, TelemetrySchemaError


def __getattr__(name: str) -> Any:
    """Resolve exported telemetry symbols on first access."""
    return resolve_lazy_export(__name__, globals(), _EXPORTS, name)


def __dir__() -> list[str]:
    return sorted([*globals(), *_EXPORTS])


__all__ = [
    "COMMON_HISTORY_COLUMNS",
    "COMMON_STEP_COLUMNS",
    "FACE_DETECTION_LAYOUT",
    "FACE_DETECTION_METRIC_COLUMNS",
    "FOREX_METRIC_COLUMNS",
    "GOVERNOR_TELEMETRY_COLUMNS",
    "LLM_METRIC_COLUMNS",
    "VISION_METRIC_COLUMNS",
    "YOLO_METRIC_COLUMNS",
    "AtomicCsvRecorder",
    "EpochLosses",
    "EpochRow",
    "ForexRowTag",
    "HistoryRecord",
    "StepRecord",
    "TaskFamily",
    "TelemetryCsvValidator",
    "TelemetryEngine",
    "TelemetrySchemaError",
    "csv_layout",
]
