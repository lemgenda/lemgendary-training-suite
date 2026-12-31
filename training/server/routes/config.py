"""Configuration and preset discovery endpoints."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import yaml
from fastapi import APIRouter, HTTPException, Request

from training.utils.paths import get_project_root

router = APIRouter(tags=["config"])


def _get_project_root(request: Request) -> Path:
    if hasattr(request.app.state, "server_state"):
        return request.app.state.server_state.project_root
    return get_project_root()


@router.get("/config")
def get_config(request: Request) -> dict[str, Any]:
    """Retrieve suite configuration manifest."""
    root = _get_project_root(request)
    cfg_path = root / "config.yaml"
    if not cfg_path.exists():
        return {}
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _get_training_service(root: Path) -> Any:
    """Lazily load ``TrainingService`` so startup avoids importing ``torch``."""
    mod = importlib.import_module("training.services.training_service")
    return mod.TrainingService(project_root=root)


@router.get("/presets")
def get_presets(request: Request) -> dict[str, Any]:
    """List all canonical training presets."""
    return _get_training_service(_get_project_root(request)).load_presets()


@router.get("/presets/{preset_name}")
def get_preset(preset_name: str, request: Request) -> dict[str, Any]:
    """Retrieve configuration for a specific preset."""
    preset = _get_training_service(_get_project_root(request)).get_preset(preset_name)
    if preset is None:
        raise HTTPException(status_code=404, detail=f"Preset '{preset_name}' not found")
    return preset
