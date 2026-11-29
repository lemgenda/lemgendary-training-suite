"""Pydantic v2 schema for ``lemgendary-training-suite/config.yaml``."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_ABS_PATH_RE = re.compile(r"^(?:[A-Za-z]:[/\\]|/|file:///)")


def _ensure_relative_path(value: str, field_name: str) -> str:
    if _ABS_PATH_RE.match(value.strip()):
        raise ValueError(f"{field_name} must be a relative path, got '{value}'")
    return value


class HardwareConfig(BaseModel):
    """Hardware and DataLoader worker settings."""

    model_config = ConfigDict(extra="allow")

    target_device: Literal["cuda", "directml", "cpu", "mps", "xla"] = "cuda"
    cudnn_workspace_cap_val: int | None = Field(default=None, gt=0)
    cudnn_workspace_cap_train: int | None = Field(default=None, gt=0)
    directml_assumed_free_gb: float | None = Field(default=None, gt=0.0)
    enable_expandable_segments: bool = True
    num_workers: int | Literal["auto"] = "auto"
    val_num_workers: int | Literal["auto"] = "auto"
    pin_memory: bool = True
    use_fp16: bool = True


class ManifoldGovernorConfig(BaseModel):
    """Dynamic manifold progression parameters."""

    model_config = ConfigDict(extra="allow")

    resolution_stride: int = Field(default=128, ge=32)
    max_resolution: int = Field(default=1024, ge=32)
    initial_fraction: float = Field(default=0.15, gt=0.0, le=1.0)
    fraction_increment: float = Field(default=0.20, ge=0.0, le=1.0)
    maturity_soak: int = Field(default=5, ge=1)
    plateau_patience: int = Field(default=6, ge=1)

    @model_validator(mode="after")
    def _validate_resolution_bounds(self) -> ManifoldGovernorConfig:
        if self.max_resolution < self.resolution_stride:
            raise ValueError("max_resolution must be >= resolution_stride")
        return self


class QualityAnchorRecalibration(BaseModel):
    """Optional quality anchor recalibration settings."""

    model_config = ConfigDict(extra="forbid")

    above: float = Field(gt=0.0)
    reset_to: float = Field(gt=0.0)


class GovernorConfig(BaseModel):
    """Sawtooth Governor tuning configuration."""

    model_config = ConfigDict(extra="allow")

    manifold: ManifoldGovernorConfig = Field(default_factory=ManifoldGovernorConfig)
    emergency_breakout_threshold: float = Field(default=0.10, gt=0.0, le=1.0)
    jolt_cooldown_epochs: int = Field(default=5, ge=0)
    sharpening_cooling_rate: float = Field(default=0.98, gt=0.0, le=1.0)
    stabilization_lock_epochs: int = Field(default=3, ge=0)
    logit_clamp: float = Field(default=10.0, gt=0.0)
    quality_anchor_recalibration: QualityAnchorRecalibration | None = None


class KaggleSessionConfig(BaseModel):
    """Kaggle session deadline and auto-resume settings."""

    model_config = ConfigDict(extra="forbid")

    limit_hours: float = Field(default=12.0, gt=0.0, le=12.0)
    margin_minutes: float = Field(default=30.0, ge=0.0)
    auto_resume: bool = False
    max_resumes: int = Field(default=3, ge=0)

    @model_validator(mode="after")
    def _validate_margin(self) -> KaggleSessionConfig:
        if self.margin_minutes >= self.limit_hours * 60.0:
            raise ValueError("margin_minutes must be strictly less than limit_hours * 60")
        return self


class FleetConfig(BaseModel):
    """Fleet synchronization and cloud backup settings."""

    model_config = ConfigDict(extra="allow")

    auto_sync: bool = True
    kaggle_sync_every_epochs: int = Field(default=1, ge=0)
    kaggle_sync_on_best: bool = True
    force_kaggle_sync: bool = False
    retry_attempts: int = Field(default=3, ge=0)
    model_hub_repo: str = Field(min_length=1)
    failure_log: str = "fleet_failure_report.json"
    google_drive_folder_id: str = ""
    google_drive_folder_url: str = ""
    google_drive_sync: bool = True
    google_drive_token_file: str = ".GOOGLE_DRIVE"
    sync_exit_timeout_sec: int = Field(default=300, ge=0)


class PathsConfig(BaseModel):
    """Relative orchestration paths."""

    model_config = ConfigDict(extra="allow")

    datasets_root: str = "../LemGendaryDatasets"
    checkpoints_root: str | None = None
    export_root: str | None = None

    @field_validator("datasets_root")
    @classmethod
    def _relative_datasets_root(cls, value: str) -> str:
        return _ensure_relative_path(value, "paths.datasets_root")

    @field_validator("checkpoints_root", "export_root")
    @classmethod
    def _relative_optional_paths(cls, value: str | None) -> str | None:
        if value is not None:
            return _ensure_relative_path(value, "paths")
        return value


class DefaultsConfig(BaseModel):
    """Default training hyperparameters."""

    model_config = ConfigDict(extra="allow")

    img_size: int | Literal["auto"] = "auto"
    batch_size: int | Literal["auto"] = "auto"
    lr: float = Field(default=0.00025, gt=0.0)
    epochs: int = Field(default=300, ge=1)
    patience: int = Field(default=100, ge=1)


class TrainingBudgetConfig(BaseModel):
    """Epoch budget extension governance."""

    model_config = ConfigDict(extra="forbid")

    extension_epochs: int = Field(default=10, ge=0)
    max_extension_epochs: int = Field(default=0, ge=0)


class SwaConfig(BaseModel):
    """Stochastic Weight Averaging configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    start_epoch: int | None = Field(default=None, ge=1)
    start_fraction: float = Field(default=0.75, ge=0.0, le=1.0)
    swa_lr: float | None = Field(default=None, gt=0.0)
    anneal_epochs: int = Field(default=5, ge=0)
    anneal_strategy: Literal["cos", "linear"] = "cos"
    update_every: int = Field(default=1, ge=1)
    eval_every: int = Field(default=0, ge=0)
    bn_update_batches: int | None = Field(default=None, ge=1)


class LocalityConfig(BaseModel):
    """Shard locality windowing settings."""

    model_config = ConfigDict(extra="forbid")

    window_shards: int = Field(default=4, ge=0)
    fraction_block_size: int = Field(default=256, ge=0)


class DataConfig(BaseModel):
    """Data loading configuration."""

    model_config = ConfigDict(extra="allow")

    locality: LocalityConfig = Field(default_factory=LocalityConfig)


class ExecutionConfig(BaseModel):
    """Execution mode and dataset size suffix mapping."""

    model_config = ConfigDict(extra="allow")

    mode: Literal["training", "single_epoch_test", "vetting"] = "training"
    suffixes: dict[str, str] = Field(default_factory=dict)


class TrainingSuiteConfig(BaseModel):
    """Root Pydantic v2 schema for ``lemgendary-training-suite/config.yaml``."""

    model_config = ConfigDict(extra="allow")

    unified_models: str = "unified_models_v2.yaml"
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    governor: GovernorConfig = Field(default_factory=GovernorConfig)
    kaggle_session: KaggleSessionConfig = Field(default_factory=KaggleSessionConfig)
    fleet: FleetConfig = Field(default_factory=lambda: FleetConfig(model_hub_repo=""))
    paths: PathsConfig = Field(default_factory=PathsConfig)
    defaults: DefaultsConfig = Field(default_factory=DefaultsConfig)
    training_budget: TrainingBudgetConfig = Field(default_factory=TrainingBudgetConfig)
    swa: SwaConfig = Field(default_factory=SwaConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)

    @field_validator("unified_models")
    @classmethod
    def _relative_unified_models(cls, value: str) -> str:
        return _ensure_relative_path(value, "unified_models")


def load_suite_config(path: Path) -> TrainingSuiteConfig:
    """Load and validate ``config.yaml``."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"config.yaml root must be a mapping in {path}")
    return TrainingSuiteConfig.model_validate(raw)
