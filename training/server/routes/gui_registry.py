"""GUI-facing CRUD, 7-point compatibility validation, and suite config routes."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import yaml
from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field, ValidationError

from training import ecosystem
from training.config.presets_schema import (
    TrainingPresetEntry,
    TrainingPresetsConfig,
    load_training_presets,
)
from training.config.schema_validator import load_model_schema, validate_registry_file
from training.config.suite_config_schema import TrainingSuiteConfig, load_suite_config
from training.config.yaml_patcher import (
    YamlPatchError,
    atomic_write_with_backup,
    delete_mapping_entry,
    patch_mapping_preserve_comments,
    upsert_mapping_entry,
)
from training.services.registry_validator import (
    introspect_architectures,
    validate_and_dry_run_model,
)
from training.utils.paths import get_project_root, get_workspace_root

logger = logging.getLogger("lemtrain.server.gui_registry")

router = APIRouter(prefix="/gui/registry", tags=["gui-registry"])


class ModelMutationRequest(BaseModel):
    """Payload for validating or creating a model entry."""

    key: str = Field(min_length=2, max_length=64)
    entry: dict[str, Any]
    is_new: bool = False


class ModelUpdateRequest(BaseModel):
    """Payload for updating an existing model entry."""

    entry: dict[str, Any]


class SuiteConfigMutationRequest(BaseModel):
    """Payload for validating or saving ``config.yaml``."""

    config: dict[str, Any]


class TrainingPresetMutationRequest(BaseModel):
    """Payload for creating or updating a training preset."""

    name: str = Field(min_length=1, max_length=64)
    entry: dict[str, Any]


def _root_of(request: Request) -> Path:
    if hasattr(request.app.state, "server_state"):
        return Path(request.app.state.server_state.project_root)
    return get_project_root()


def _assert_no_active_model_job(request: Request, model_key: str) -> None:
    if not hasattr(request.app.state, "server_state"):
        return
    jobs = request.app.state.server_state.list_jobs()
    for job in jobs:
        if job.get("status") in ("running", "pending") and job.get("model_key") == model_key:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Cannot modify model '{model_key}' while a training/sync job is active.",
            )


def _model_templates() -> dict[str, dict[str, Any]]:
    return {
        "restoration": {
            "status": "DATASET_READY",
            "name": "LemGendary Custom Restorer",
            "class_name": "NAFNet",
            "category": "restoration",
            "architecture_type": "NAFNet Restoration",
            "dataset_type": "restoration",
            "datasets": ["LemGendizedNafNetDenoising"],
            "canonical_format": "webdataset",
            "input_size": [3, 256, 256],
            "batch_size": "auto",
            "learning_rate": 0.0002,
            "loss_fn": "l1_charbonnier",
            "preferred_parallel": "ddp",
            "precision": "amp_fp16",
            "optimizer": {"type": "adamw", "lr": 0.0002, "weight_decay": 0.01},
            "lr_schedule": {"type": "cosine", "warmup_epochs": 5, "min_lr": 1.0e-06},
            "checkpoint_policy": {
                "save_best": True,
                "save_last": True,
                "metric": "psnr",
                "mode": "max",
            },
            "export_targets": ["pytorch_fp32", "onnx_fp32", "onnx_fp16"],
            "validation_suite": {"metrics": ["psnr", "ssim", "lpips"], "primary_metric": "psnr"},
            "seed": 42,
            "kwargs": {
                "width": 32,
                "enc_blk_nums": [1, 1, 1, 8],
                "middle_blk_num": 1,
                "dec_blk_nums": [1, 1, 1, 1],
            },
        },
        "quality": {
            "status": "DATASET_READY",
            "name": "LemGendary Custom Quality Scorer",
            "class_name": "NIMA_Model",
            "category": "quality",
            "architecture_type": "MobileNetV3-Small Quality Scorer",
            "dataset_type": "quality",
            "datasets": ["LemGendizedNimaAesthetic"],
            "canonical_format": "webdataset",
            "input_size": [3, 224, 224],
            "batch_size": "auto",
            "learning_rate": 5.0e-05,
            "loss_fn": "emd",
            "preferred_parallel": "ddp",
            "precision": "amp_fp16",
            "optimizer": {"type": "adamw", "lr": 5.0e-05, "weight_decay": 0.01},
            "lr_schedule": {"type": "cosine", "warmup_epochs": 3, "min_lr": 1.0e-06},
            "checkpoint_policy": {
                "save_best": True,
                "save_last": True,
                "metric": "plcc",
                "mode": "max",
            },
            "export_targets": ["pytorch_fp32", "onnx_fp32", "onnx_fp16"],
            "validation_suite": {"metrics": ["plcc", "srcc", "val_loss"], "primary_metric": "plcc"},
            "seed": 42,
            "kwargs": {"backbone": "mobilenet_v3_small", "hidden_dim": 256},
        },
        "classification": {
            "status": "DATASET_READY",
            "name": "LemGendary Custom Classifier",
            "class_name": "UniversalClassifier",
            "category": "classification",
            "architecture_type": "EfficientNet Classifier",
            "dataset_type": "classification",
            "datasets": ["LemGendizedClassificationMaster"],
            "canonical_format": "webdataset",
            "input_size": [3, 224, 224],
            "batch_size": "auto",
            "learning_rate": 0.0001,
            "loss_fn": "cross_entropy",
            "preferred_parallel": "ddp",
            "precision": "amp_fp16",
            "class_names": ["class_a", "class_b"],
            "optimizer": {"type": "adamw", "lr": 0.0001, "weight_decay": 0.01},
            "lr_schedule": {"type": "cosine", "warmup_epochs": 3, "min_lr": 1.0e-06},
            "checkpoint_policy": {
                "save_best": True,
                "save_last": True,
                "metric": "accuracy",
                "mode": "max",
            },
            "export_targets": ["pytorch_fp32", "onnx_fp32", "onnx_fp16"],
            "validation_suite": {"metrics": ["accuracy", "f1_macro"], "primary_metric": "accuracy"},
            "seed": 42,
            "kwargs": {"num_classes": 2},
        },
        "forex": {
            "status": "DATASET_READY",
            "name": "LemGendary Custom Forex Predictor",
            "class_name": "ForexPredictor",
            "category": "forex",
            "architecture_type": "Multi-Scale CNN-Transformer",
            "dataset_type": "forex",
            "datasets": ["LemGendizedForexUniverse"],
            "canonical_format": "parquet",
            "input_size": None,
            "batch_size": 128,
            "learning_rate": 0.0001,
            "loss_fn": "forex_dual",
            "preferred_parallel": "single",
            "precision": "amp_fp16",
            "optimizer": {"type": "adamw", "lr": 0.0001, "weight_decay": 0.01},
            "lr_schedule": {"type": "plateau", "warmup_epochs": 0, "min_lr": 1.0e-06},
            "checkpoint_policy": {
                "save_best": True,
                "save_last": True,
                "metric": "val_loss",
                "mode": "min",
            },
            "export_targets": ["pytorch_fp32", "onnx_fp32", "onnx_fp16"],
            "validation_suite": {
                "metrics": ["dir_acc", "win_rate", "profit_factor"],
                "primary_metric": "dir_acc",
            },
            "seed": 42,
            "kwargs": {
                "pairs": ["EURUSD", "GBPUSD"],
                "active_timeframes": [1, 5, 15, 60],
                "d_model": 192,
                "n_heads": 6,
                "n_layers": 4,
            },
        },
        "llm": {
            "status": "DATASET_READY",
            "name": "LemGendary Custom Causal LLM",
            "class_name": "GenericCausalLLM",
            "category": "llm",
            "architecture_type": "QLoRA Causal Transformer",
            "dataset_type": "text_instruction",
            "datasets": ["LemGendizedAIHelperLemGend"],
            "canonical_format": "jsonl",
            "input_size": None,
            "batch_size": 4,
            "learning_rate": 0.0002,
            "loss_fn": "cross_entropy",
            "preferred_parallel": "single",
            "precision": "amp_bf16",
            "optimizer": {"type": "adamw", "lr": 0.0002, "weight_decay": 0.01},
            "lr_schedule": {"type": "cosine", "warmup_epochs": 1, "min_lr": 1.0e-06},
            "checkpoint_policy": {
                "save_best": True,
                "save_last": True,
                "metric": "val_loss",
                "mode": "min",
            },
            "export_targets": ["pytorch_fp32"],
            "validation_suite": {
                "metrics": ["val_loss", "perplexity"],
                "primary_metric": "val_loss",
            },
            "seed": 42,
            "kwargs": {"use_lora": True, "lora_r": 16, "lora_alpha": 32},
        },
    }


def _update_models_count_in_yaml(yaml_text: str) -> str:
    parsed = yaml.safe_load(yaml_text) or {}
    count = len([k for k in parsed if k != "_registry_metadata"])
    meta = dict(parsed.get("_registry_metadata") or {})
    meta["models_count"] = max(1, count)
    return upsert_mapping_entry(yaml_text, None, "_registry_metadata", meta)


@router.get("/schema")
async def get_training_registry_schema() -> dict[str, Any]:
    """Return model JSON Schema, suite config schema, factory architectures, and templates."""
    loop = asyncio.get_running_loop()
    architectures = await loop.run_in_executor(None, introspect_architectures)
    accelerators = ecosystem.kaggle_accelerators()
    return {
        "model_schema": load_model_schema(),
        "suite_config_schema": TrainingSuiteConfig.model_json_schema(),
        "presets_schema": TrainingPresetsConfig.model_json_schema(),
        "architectures": architectures,
        "accelerators": [
            {"id": a.id, "label": a.label, "kind": a.kind} for a in accelerators
        ],
        "loss_functions": [
            "l1",
            "l1_charbonnier",
            "l1_perceptual",
            "mse",
            "emd",
            "bce",
            "cross_entropy",
            "forex_dual",
            "yolo_v8",
            "retinaface",
            "parsenet_dice_ce",
        ],
        "optimizers": ["adamw", "adam", "sgd", "rmsprop", "lion"],
        "schedulers": ["cosine", "cosine_annealing_warm_restarts", "plateau", "linear", "constant"],
        "templates": _model_templates(),
    }


@router.get("/models")
async def list_registry_models(request: Request) -> dict[str, Any]:
    """Return ``_registry_metadata``, raw model definitions, and checkpoint presence."""
    root = _root_of(request)
    models_yaml = root / "unified_models_v2.yaml"
    if not models_yaml.exists():
        raise HTTPException(status_code=404, detail="unified_models_v2.yaml not found")
    raw = yaml.safe_load(models_yaml.read_text(encoding="utf-8")) or {}
    meta = raw.get("_registry_metadata") or {}
    models = {k: v for k, v in raw.items() if k != "_registry_metadata" and isinstance(v, dict)}
    hub_root = get_workspace_root() / "LemGendaryModels"
    has_checkpoints = {
        k: (hub_root / k / "checkpoints").exists()
        and any((hub_root / k / "checkpoints").glob("*.pth"))
        for k in models
    }
    return {
        "registry_metadata": meta,
        "models": models,
        "has_checkpoints": has_checkpoints,
    }


@router.post("/models/validate")
async def validate_model_entry(req: ModelMutationRequest, request: Request) -> dict[str, Any]:
    """Validate a model entry against 7-point compatibility and meta-device dry-run."""
    root = _root_of(request)
    models_yaml = root / "unified_models_v2.yaml"
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None,
        lambda: validate_and_dry_run_model(
            req.key,
            req.entry,
            is_new=req.is_new,
            models_yaml_path=models_yaml,
            workspace_root=get_workspace_root(),
        ),
    )


@router.post("/models")
async def create_model_entry(req: ModelMutationRequest, request: Request) -> dict[str, Any]:
    """Create a new model entry in ``unified_models_v2.yaml`` with ``.bak`` backup."""
    _assert_no_active_model_job(request, req.key)
    root = _root_of(request)
    models_yaml = root / "unified_models_v2.yaml"
    loop = asyncio.get_running_loop()

    def _create() -> dict[str, Any]:
        report = validate_and_dry_run_model(
            req.key,
            req.entry,
            is_new=True,
            models_yaml_path=models_yaml,
            workspace_root=get_workspace_root(),
        )
        if not report["valid"]:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=report)
        raw_text = models_yaml.read_text(encoding="utf-8")
        try:
            updated = upsert_mapping_entry(raw_text, None, req.key, req.entry)
            updated = _update_models_count_in_yaml(updated)
        except YamlPatchError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        atomic_write_with_backup(models_yaml, updated)
        validate_registry_file(models_yaml)
        return {"status": "created", "key": req.key}

    return await loop.run_in_executor(None, _create)


@router.put("/models/{model_key}")
async def update_model_entry(
    model_key: str,
    req: ModelUpdateRequest,
    request: Request,
) -> dict[str, Any]:
    """Update an existing model entry in ``unified_models_v2.yaml`` preserving comments."""
    _assert_no_active_model_job(request, model_key)
    root = _root_of(request)
    models_yaml = root / "unified_models_v2.yaml"
    loop = asyncio.get_running_loop()

    def _update() -> dict[str, Any]:
        report = validate_and_dry_run_model(
            model_key,
            req.entry,
            is_new=False,
            models_yaml_path=models_yaml,
            workspace_root=get_workspace_root(),
        )
        if not report["valid"]:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=report)
        raw_text = models_yaml.read_text(encoding="utf-8")
        try:
            updated = upsert_mapping_entry(raw_text, None, model_key, req.entry)
        except YamlPatchError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        atomic_write_with_backup(models_yaml, updated)
        validate_registry_file(models_yaml)
        return {"status": "updated", "key": model_key}

    return await loop.run_in_executor(None, _update)


@router.delete("/models/{model_key}")
async def delete_model_entry(model_key: str, request: Request) -> dict[str, Any]:
    """Delete a model entry from ``unified_models_v2.yaml`` (registry-only)."""
    _assert_no_active_model_job(request, model_key)
    root = _root_of(request)
    models_yaml = root / "unified_models_v2.yaml"
    loop = asyncio.get_running_loop()

    def _delete() -> dict[str, Any]:
        raw_text = models_yaml.read_text(encoding="utf-8")
        parsed = yaml.safe_load(raw_text) or {}
        if model_key not in parsed or model_key == "_registry_metadata":
            raise HTTPException(status_code=404, detail=f"Model '{model_key}' not found.")
        updated = delete_mapping_entry(raw_text, None, model_key)
        updated = _update_models_count_in_yaml(updated)
        atomic_write_with_backup(models_yaml, updated)
        validate_registry_file(models_yaml)
        return {"status": "deleted", "key": model_key, "registry_only": True}

    return await loop.run_in_executor(None, _delete)


@router.get("/suite-config")
async def get_suite_config_structured(request: Request) -> dict[str, Any]:
    """Return validated ``config.yaml`` payload."""
    cfg_path = _root_of(request) / "config.yaml"
    if not cfg_path.exists():
        raise HTTPException(status_code=404, detail="config.yaml not found")
    cfg = load_suite_config(cfg_path)
    return {"config": cfg.model_dump(mode="json")}


@router.post("/suite-config/validate")
async def validate_suite_config_payload(
    req: SuiteConfigMutationRequest,
    request: Request,
) -> dict[str, Any]:
    """Validate ``config.yaml`` changes and preview comment-preserved diff."""
    cfg_path = _root_of(request) / "config.yaml"
    errors: list[dict[str, str]] = []
    try:
        TrainingSuiteConfig.model_validate(req.config)
    except ValidationError as exc:
        for err in exc.errors():
            loc = ".".join(str(p) for p in err["loc"]) if err["loc"] else "config"
            errors.append({"field": loc, "message": err["msg"]})
    raw_text = cfg_path.read_text(encoding="utf-8") if cfg_path.exists() else ""
    preview = patch_mapping_preserve_comments(raw_text, req.config) if raw_text else ""
    return {"valid": len(errors) == 0, "errors": errors, "yaml_preview": preview}


@router.put("/suite-config")
async def save_suite_config_payload(
    req: SuiteConfigMutationRequest,
    request: Request,
) -> dict[str, Any]:
    """Validate and patch ``config.yaml`` in-place preserving all comments."""
    cfg_path = _root_of(request) / "config.yaml"
    try:
        TrainingSuiteConfig.model_validate(req.config)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=exc.errors(),
        ) from exc
    raw_text = cfg_path.read_text(encoding="utf-8")
    updated = patch_mapping_preserve_comments(raw_text, req.config)
    atomic_write_with_backup(cfg_path, updated)
    load_suite_config(cfg_path)
    return {"status": "updated"}


@router.get("/presets")
async def get_training_presets_registry(request: Request) -> dict[str, Any]:
    """Return validated ``lemgendary-training-suite/presets.yaml``."""
    presets_path = _root_of(request) / "presets.yaml"
    cfg = load_training_presets(presets_path)
    return cfg.model_dump(mode="json")


@router.post("/presets")
async def create_training_preset(
    req: TrainingPresetMutationRequest,
    request: Request,
) -> dict[str, Any]:
    """Create a new training preset in ``presets.yaml``."""
    presets_path = _root_of(request) / "presets.yaml"
    cfg = load_training_presets(presets_path)
    if req.name in cfg.presets:
        raise HTTPException(status_code=409, detail=f"Preset '{req.name}' already exists.")
    payload = {**req.entry, "name": req.name}
    try:
        validated = TrainingPresetEntry.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=exc.errors(),
        ) from exc
    raw_text = presets_path.read_text(encoding="utf-8")
    updated = upsert_mapping_entry(
        raw_text, "presets", req.name, validated.model_dump(mode="json")
    )
    atomic_write_with_backup(presets_path, updated)
    load_training_presets(presets_path)
    return {"status": "created", "name": req.name}


@router.put("/presets/{preset_name}")
async def update_training_preset(
    preset_name: str,
    req: TrainingPresetMutationRequest,
    request: Request,
) -> dict[str, Any]:
    """Update an existing training preset in ``presets.yaml``."""
    presets_path = _root_of(request) / "presets.yaml"
    cfg = load_training_presets(presets_path)
    if preset_name not in cfg.presets:
        raise HTTPException(status_code=404, detail=f"Preset '{preset_name}' not found.")
    payload = {**req.entry, "name": preset_name}
    try:
        validated = TrainingPresetEntry.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=exc.errors(),
        ) from exc
    raw_text = presets_path.read_text(encoding="utf-8")
    updated = upsert_mapping_entry(
        raw_text, "presets", preset_name, validated.model_dump(mode="json")
    )
    atomic_write_with_backup(presets_path, updated)
    load_training_presets(presets_path)
    return {"status": "updated", "name": preset_name}


@router.delete("/presets/{preset_name}")
async def delete_training_preset(preset_name: str, request: Request) -> dict[str, Any]:
    """Delete a training preset from ``presets.yaml``."""
    presets_path = _root_of(request) / "presets.yaml"
    cfg = load_training_presets(presets_path)
    if preset_name not in cfg.presets:
        raise HTTPException(status_code=404, detail=f"Preset '{preset_name}' not found.")
    if len(cfg.presets) <= 1:
        raise HTTPException(status_code=409, detail="Cannot delete the last remaining preset.")
    raw_text = presets_path.read_text(encoding="utf-8")
    updated = delete_mapping_entry(raw_text, "presets", preset_name)
    atomic_write_with_backup(presets_path, updated)
    load_training_presets(presets_path)
    return {"status": "deleted", "name": preset_name}
