"""S.O.L.I.D. In-Process Services Layer for LemGendary Model Training Suite.

Decouples core business workflows from CLI frameworks, HTTP endpoints, and subprocesses.
Public names resolve lazily (PEP 562) so importing a single service module during
sidecar startup does not eagerly load ``torch``, ``models.factory``, or ``torchmetrics``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from training.utils.lazy_imports import resolve_lazy_export

_EXPORTS: dict[str, str] = {
    "AuditService": "training.services.audit_service",
    "CheckpointService": "training.services.checkpoint_service",
    "CloudSyncService": "training.services.sync_service",
    "EvaluationService": "training.services.eval_service",
    "ExportService": "training.services.export_service",
    "ModelTopologyRestructuringService": "training.services.restructuring",
    "NotebookService": "training.services.notebook_service",
    "TrainingService": "training.services.training_service",
    "VerificationService": "training.services.verification_service",
    "run_restructuring_sweep": "training.services.restructuring",
}

if TYPE_CHECKING:
    from training.services.audit_service import AuditService
    from training.services.checkpoint_service import CheckpointService
    from training.services.eval_service import EvaluationService
    from training.services.export_service import ExportService
    from training.services.notebook_service import NotebookService
    from training.services.restructuring import (
        ModelTopologyRestructuringService,
        run_restructuring_sweep,
    )
    from training.services.sync_service import CloudSyncService
    from training.services.training_service import TrainingService
    from training.services.verification_service import VerificationService


def __getattr__(name: str) -> Any:
    """Resolve exported service symbols on first access."""
    return resolve_lazy_export(__name__, globals(), _EXPORTS, name)


def __dir__() -> list[str]:
    return sorted([*globals(), *_EXPORTS])


__all__ = [
    "AuditService",
    "CheckpointService",
    "CloudSyncService",
    "EvaluationService",
    "ExportService",
    "ModelTopologyRestructuringService",
    "NotebookService",
    "TrainingService",
    "VerificationService",
    "run_restructuring_sweep",
]
