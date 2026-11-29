"""Pydantic v2 schema for ``lemgendary-training-suite/presets.yaml``."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class TrainingPresetEntry(BaseModel):
    """Single training preset profile entry."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    precision: Literal["fp32", "amp_fp16", "amp_bf16", "int8"] = "amp_fp16"
    batch_size: int = Field(default=32, ge=1)
    learning_rate: float = Field(default=0.00025, gt=0.0)
    optimizer: str = Field(min_length=1)
    scheduler: str = Field(min_length=1)
    epochs: int = Field(default=50, ge=1)
    curriculum_enabled: bool = True
    sota_tracking: bool = True
    vram_sentinel: bool = True


class TrainingPresetsConfig(BaseModel):
    """Root schema for ``lemgendary-training-suite/presets.yaml``."""

    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1)
    presets: dict[str, TrainingPresetEntry] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_names(self) -> TrainingPresetsConfig:
        for key, entry in self.presets.items():
            if entry.name != key:
                raise ValueError(f"Preset '{key}' has mismatched name='{entry.name}'")
        return self


def load_training_presets(path: Path) -> TrainingPresetsConfig:
    """Load and validate ``presets.yaml``."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"presets.yaml root must be a mapping in {path}")
    return TrainingPresetsConfig.model_validate(raw)
