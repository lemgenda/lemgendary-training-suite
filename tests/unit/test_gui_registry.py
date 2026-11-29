"""Tests for training-suite registry CRUD, 7-point compatibility, meta dry-run, and config.yaml."""

from __future__ import annotations

import asyncio
from http import HTTPStatus
from pathlib import Path

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from training.config.presets_schema import load_training_presets
from training.config.suite_config_schema import load_suite_config
from training.config.yaml_patcher import patch_mapping_preserve_comments
from training.server.routes import gui_registry
from training.services.registry_validator import (
    introspect_architectures,
    validate_and_dry_run_model,
)

_REAL_ROOT = Path(__file__).resolve().parent.parent.parent


def _fake_request(project_root: Path) -> Request:
    ss = type("SS", (), {"project_root": project_root})()
    app_state = type("State", (), {"server_state": ss})()
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": [],
        "app": type("App", (), {"state": app_state})(),
    }
    return Request(scope)


def test_suite_config_and_presets_validate_repo_files() -> None:
    """Real config.yaml and presets.yaml pass Pydantic validation."""
    cfg = load_suite_config(_REAL_ROOT / "config.yaml")
    assert cfg.paths.datasets_root == "../LemGendaryDatasets"
    presets = load_training_presets(_REAL_ROOT / "presets.yaml")
    assert "quick-sota" in presets.presets


def test_config_yaml_patch_preserves_comments() -> None:
    """Leaf-level patching updates scalars without stripping YAML comments."""
    sample = (
        "---\n"
        "# Hardware comment\n"
        "hardware:\n"
        "  target_device: \"cuda\"\n"
        "  use_fp16: true\n"
    )
    updated = patch_mapping_preserve_comments(
        sample,
        {"hardware": {"target_device": "cpu", "use_fp16": False}},
    )
    assert "# Hardware comment" in updated
    assert "target_device: cpu" in updated
    assert "use_fp16: false" in updated


def test_introspect_architectures_exposes_factory_classes() -> None:
    """Factory introspection returns NAFNet, NIMA_Model, ForexPredictor, and YOLO."""
    archs = {a["class_name"]: a for a in introspect_architectures()}
    assert "NAFNet" in archs
    assert "NIMA_Model" in archs
    assert "ForexPredictor" in archs
    assert "YOLO" in archs
    assert archs["NAFNet"]["supports_meta_dry_run"] is True


def _ckpt_policy(metric: str) -> dict[str, object]:
    return {"save_best": True, "save_last": True, "metric": metric, "mode": "max"}


def test_model_validator_catches_task_mismatch_and_computes_params(tmp_path: Path) -> None:
    """NIMA_Model with restoration dataset fails; valid NAFNet computes params."""
    ws = tmp_path / "ws"
    ds_dir = ws / "lemgendary-datasets"
    ds_dir.mkdir(parents=True)
    (ds_dir / "unified_data.yaml").write_text(
        "---\n"
        "_registry_metadata:\n"
        "  version: '1.0'\n"
        "  name_prefix: LemGendized\n"
        "  name_suffix: ''\n"
        "  output_folder_name: ../LemGendaryDatasets\n"
        "datasets:\n"
        "  denoise:\n"
        "    name: Denoise\n"
        "    task: restoration\n"
        "    dataset_type: vision\n"
        "    canonical_format: webdataset\n",
        encoding="utf-8",
    )
    models_yaml = _REAL_ROOT / "unified_models_v2.yaml"

    bad_report = validate_and_dry_run_model(
        "bad_nima",
        {
            "name": "Bad NIMA",
            "category": "quality",
            "class_name": "NIMA_Model",
            "architecture_type": "MobileNetV3-Small Quality Scorer",
            "dataset_type": "quality",
            "datasets": ["LemGendizedDenoise"],
            "optimizer": {"type": "adamw", "lr": 0.0001},
            "lr_schedule": {"type": "cosine"},
            "batch_size": 16,
            "precision": "amp_fp16",
            "checkpoint_policy": _ckpt_policy("plcc"),
            "export_targets": ["pytorch_fp32"],
            "validation_suite": {"metrics": ["plcc"], "primary_metric": "plcc"},
            "seed": 42,
            "kwargs": {"backbone": "mobilenet_v3_small", "hidden_dim": 256},
        },
        is_new=True,
        models_yaml_path=models_yaml,
        workspace_root=ws,
    )
    assert bad_report["valid"] is False
    assert any("NIMA_Model" in e["message"] for e in bad_report["errors"])

    good_report = validate_and_dry_run_model(
        "good_nafnet",
        {
            "name": "Good NAFNet",
            "category": "restoration",
            "class_name": "NAFNet",
            "architecture_type": "NAFNet Restoration",
            "dataset_type": "restoration",
            "datasets": ["LemGendizedDenoise"],
            "optimizer": {"type": "adamw", "lr": 0.0002},
            "lr_schedule": {"type": "cosine"},
            "batch_size": 16,
            "precision": "amp_fp16",
            "checkpoint_policy": _ckpt_policy("psnr"),
            "export_targets": ["pytorch_fp32"],
            "validation_suite": {"metrics": ["psnr"], "primary_metric": "psnr"},
            "seed": 42,
            "kwargs": {
                "width": 16,
                "enc_blk_nums": [1, 1],
                "middle_blk_num": 1,
                "dec_blk_nums": [1, 1],
            },
        },
        is_new=True,
        models_yaml_path=models_yaml,
        workspace_root=ws,
    )
    assert good_report["valid"] is True
    assert good_report["computed_parameters_m"] is not None
    assert good_report["computed_parameters_m"] > 0.0


def test_delete_last_training_preset_blocked(tmp_path: Path) -> None:
    """Deleting the last remaining training preset raises 409 Conflict."""
    (tmp_path / "presets.yaml").write_text(
        "---\n"
        "version: '1.0'\n"
        "presets:\n"
        "  only_one:\n"
        "    name: only_one\n"
        "    title: Only\n"
        "    description: Only preset\n"
        "    optimizer: adamw\n"
        "    scheduler: cosine\n",
        encoding="utf-8",
    )
    with pytest.raises(HTTPException) as exc:
        asyncio.run(gui_registry.delete_training_preset("only_one", _fake_request(tmp_path)))
    assert exc.value.status_code == HTTPStatus.CONFLICT
