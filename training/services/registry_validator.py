"""7-point model registry compatibility validator, factory introspector, and meta-device dry-run."""

from __future__ import annotations

import dataclasses
import inspect
import logging
import re
import types
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

import torch
import yaml

from models import factory as model_factory
from training.config.schema_validator import ModelConfigValidationError, validate_model_config
from training.data.task_resolution import DATASETS_TO_INTERNAL_TASK
from training.registry.class_names import ClassNamesError, class_names
from training.utils.paths import get_workspace_root

logger = logging.getLogger("lemtrain.services.registry_validator")

_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
_EMOJI_RE = re.compile(
    "["
    "\U0001f300-\U0001faff"
    "\U00002700-\U000027bf"
    "\U0001f000-\U0001f02f"
    "\U0001f0a0-\U0001f0ff"
    "]",
    flags=re.UNICODE,
)
_ABS_PATH_RE = re.compile(
    r"(?:^|[\s'\"])(?:[A-Za-z]:[/\\]|/(?:home|Users|root|var|opt|etc)/|file:///)",
    flags=re.MULTILINE,
)

# Classes whose __init__ fetches remote weights or uses external runners;
# skip meta-device instantiation.
_EXTERNAL_WRAPPER_CLASSES = frozenset(
    {
        "YOLO",
        "GenericCausalLLM",
        "AIHelperLemGend",
        "StableDiffusionXL",
        "Flux1_Master",
        "LLaVA_v1_5",
        "BLIP_2",
    }
)

# Expected internal task families for each factory class_name.
_CLASS_COMPATIBLE_TASKS: dict[str, set[str]] = {
    "ForexPredictor": {"forex"},
    "GenericCausalLLM": {"text_instruction"},
    "AIHelperLemGend": {"text_instruction"},
    "ParseNet": {"segmentation"},
    "NIMA_Model": {"quality"},
    "AuthenticityScorer": {"quality"},
    "UniversalClassifier": {"classification"},
    "RetinaFace": {"face_detection", "detection"},
    "YOLO": {"yolo", "detection", "face_detection", "classification"},
    "UPN_v2": {"parameter_prediction", "restoration"},
    "NAFNet": {"restoration"},
    "FFANet": {"restoration"},
    "BranchedFFANet": {"restoration"},
    "MIRNet": {"restoration"},
    "MPRNet": {"restoration"},
    "UltraZoom": {"restoration"},
    "UltraZoomMaster": {"restoration"},
    "UniversalFilmRestorer": {"restoration"},
    "MultiTaskRestorer": {"restoration"},
    "GenericRestoration": {"restoration"},
    "CodeFormer": {"restoration"},
}

_CATEGORY_TO_INTERNAL_TASK: dict[str, set[str]] = {
    "forex": {"forex"},
    "quality": {"quality"},
    "enhance": {"quality", "restoration"},
    "restoration": {"restoration"},
    "super_resolution": {"restoration"},
    "segmentation": {"segmentation"},
    "detection": {"detection", "face_detection"},
    "yolo": {"yolo", "detection"},
    "classification": {"classification"},
    "face": {"restoration", "face_detection"},
    "face_detection": {"face_detection", "detection"},
    "llm": {"text_instruction"},
}


def _infer_param_type(default_val: Any) -> str:
    if isinstance(default_val, bool):
        return "boolean"
    if isinstance(default_val, int):
        return "integer"
    if isinstance(default_val, float):
        return "number"
    if isinstance(default_val, (list, tuple)):
        return "array"
    return "string"


def _extract_dataclass_config_type(cls: type[Any]) -> type[Any] | None:
    try:
        hints = get_type_hints(cls.__init__)
    except (NameError, TypeError, AttributeError):
        return None
    cfg_hint = hints.get("config")
    if cfg_hint is None:
        return None
    if isinstance(cfg_hint, type) and dataclasses.is_dataclass(cfg_hint):
        return cfg_hint
    origin = get_origin(cfg_hint)
    if origin in (Union, types.UnionType):
        for arg in get_args(cfg_hint):
            if isinstance(arg, type) and dataclasses.is_dataclass(arg):
                return arg
    return None


def _inspect_dataclass_fields(dc_type: type[Any]) -> list[dict[str, Any]]:
    fields_out: list[dict[str, Any]] = []
    for field in dataclasses.fields(dc_type):
        if field.default is not dataclasses.MISSING:
            fdefault, freq = field.default, False
        elif field.default_factory is not dataclasses.MISSING:
            fdefault, freq = field.default_factory(), False
        else:
            fdefault, freq = None, True
        fields_out.append(
            {
                "name": field.name,
                "type": _infer_param_type(fdefault),
                "default": list(fdefault) if isinstance(fdefault, tuple) else fdefault,
                "required": freq,
            }
        )
    return fields_out


def _inspect_class_params(cls: type[Any]) -> tuple[list[dict[str, Any]], bool]:
    params: list[dict[str, Any]] = []
    accepts_var_kwargs = False
    try:
        sig = inspect.signature(cls.__init__)
        dc_type = _extract_dataclass_config_type(cls)
        for pname, param in sig.parameters.items():
            if pname == "self" or param.kind == inspect.Parameter.VAR_POSITIONAL:
                continue
            if pname == "config" and dc_type is not None:
                params.extend(_inspect_dataclass_fields(dc_type))
                continue
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                accepts_var_kwargs = True
                continue
            dval = None if param.default is inspect.Parameter.empty else param.default
            params.append(
                {
                    "name": pname,
                    "type": _infer_param_type(dval),
                    "default": list(dval) if isinstance(dval, tuple) else dval,
                    "required": param.default is inspect.Parameter.empty,
                }
            )
    except (ValueError, TypeError) as exc:
        logger.debug("Could not inspect %s.__init__: %s", cls.__name__, exc)
    return params, accepts_var_kwargs


def introspect_architectures() -> list[dict[str, Any]]:
    """Inspect ``models/factory.py`` and return each class's ``__init__`` kwargs schema."""
    specs: list[dict[str, Any]] = []
    for class_name, cls in sorted(model_factory.list_model_classes().items()):
        params, accepts_var_kwargs = _inspect_class_params(cls)
        specs.append(
            {
                "class_name": class_name,
                "params": params,
                "accepts_var_kwargs": accepts_var_kwargs,
                "supports_meta_dry_run": class_name not in _EXTERNAL_WRAPPER_CLASSES,
                "compatible_tasks": sorted(_CLASS_COMPATIBLE_TASKS.get(class_name, set())),
            }
        )

    specs.append(
        {
            "class_name": "YOLO",
            "params": [
                {
                    "name": "model_variant",
                    "type": "string",
                    "default": "yolov8n.pt",
                    "required": False,
                }
            ],
            "accepts_var_kwargs": True,
            "supports_meta_dry_run": False,
            "compatible_tasks": sorted(_CLASS_COMPATIBLE_TASKS["YOLO"]),
        }
    )
    return specs


def _load_datasets_registry(workspace_root: Path) -> tuple[dict[str, Any], Path | None]:
    ds_yaml = workspace_root / "lemgendary-datasets" / "unified_data.yaml"
    if not ds_yaml.exists():
        return {}, None
    raw = yaml.safe_load(ds_yaml.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        return {}, None
    meta = raw.get("_registry_metadata") or {}
    prefix = str(meta.get("name_prefix", "LemGendized"))
    suffix = str(meta.get("name_suffix", ""))
    out_folder = str(meta.get("output_folder_name", "../LemGendaryDatasets"))
    output_root = (ds_yaml.parent / out_folder).resolve()

    by_name: dict[str, dict[str, Any]] = {}
    for ds_key, ds_entry in (raw.get("datasets") or {}).items():
        if not isinstance(ds_entry, dict):
            continue
        mod_folder = str(
            ds_entry.get("modernized_folder")
            or f"{prefix}{ds_entry.get('name', '')}{suffix}"
        )
        ds_task = str(ds_entry.get("task") or ds_entry.get("task_override") or "restoration")
        internal_task = DATASETS_TO_INTERNAL_TASK.get(ds_task, ds_task)
        enriched = {
            "key": ds_key,
            "modernized_folder": mod_folder,
            "dataset_task": ds_task,
            "internal_task": internal_task,
            "dataset_type": str(ds_entry.get("dataset_type") or "vision"),
            "canonical_format": str(
                ds_entry.get("canonical_format")
                or (ds_entry.get("container") or {}).get("primary")
                or "webdataset"
            ),
            "compiled_on_disk": (output_root / mod_folder).exists(),
            "pairs": ds_entry.get("pairs") or [],
            "timeframe_rungs": ds_entry.get("timeframe_rungs") or [],
        }
        by_name[ds_key] = enriched
        by_name[mod_folder] = enriched
    return by_name, output_root


def _check_forex_compatibility(
    ds_ref: str,
    ds_info: dict[str, Any],
    entry: dict[str, Any],
    reason: str,
) -> tuple[bool, str]:
    kwargs = entry.get("kwargs") or {}
    ds_pairs = set(ds_info.get("pairs") or [])
    m_pairs = set(kwargs.get("pairs") or [])
    if ds_pairs and m_pairs and not m_pairs.issubset(ds_pairs):
        missing_pairs = sorted(m_pairs - ds_pairs)
        return False, f"Forex pairs {missing_pairs} missing from dataset '{ds_ref}'."
    ds_tfs = set(ds_info.get("timeframe_rungs") or [])
    m_tfs = set(kwargs.get("active_timeframes") or [])
    if ds_tfs and m_tfs and not m_tfs.issubset(ds_tfs):
        missing_tfs = sorted(m_tfs - ds_tfs)
        return False, f"Timeframes {missing_tfs} missing from dataset '{ds_ref}'."
    return True, reason


def _check_dataset_compatibility(
    entry: dict[str, Any],
    ds_map: dict[str, dict[str, Any]],
    errors: list[dict[str, str]],
    warnings: list[str],
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    class_name = str(entry.get("class_name") or "")
    category = str(entry.get("category") or "")
    allowed_by_class = _CLASS_COMPATIBLE_TASKS.get(class_name)
    allowed_by_cat = _CATEGORY_TO_INTERNAL_TASK.get(category)

    for ds_ref in entry.get("datasets") or []:
        ds_info = ds_map.get(str(ds_ref))
        if ds_info is None:
            errors.append(
                {
                    "field": "datasets",
                    "message": f"Dataset '{ds_ref}' is not registered in unified_data.yaml.",
                }
            )
            checks.append({"dataset": ds_ref, "status": "unregistered", "compatible": False})
            continue

        internal_task = ds_info["internal_task"]
        compatible = True
        reason = f"Task '{ds_info['dataset_task']}' ({ds_info['canonical_format']}) matches."

        if allowed_by_class is not None and internal_task not in allowed_by_class:
            compatible = False
            reason = (
                f"Architecture '{class_name}' expects {sorted(allowed_by_class)}, "
                f"but dataset '{ds_ref}' has task '{ds_info['dataset_task']}' ({internal_task})."
            )
        elif allowed_by_cat is not None and internal_task not in allowed_by_cat:
            compatible = False
            reason = (
                f"Model category '{category}' expects {sorted(allowed_by_cat)}, "
                f"but dataset '{ds_ref}' has task '{ds_info['dataset_task']}' ({internal_task})."
            )

        if compatible and class_name == "ForexPredictor":
            compatible, reason = _check_forex_compatibility(ds_ref, ds_info, entry, reason)

        if not compatible:
            errors.append({"field": "datasets", "message": reason})
        elif not ds_info["compiled_on_disk"]:
            warnings.append(
                f"Dataset '{ds_ref}' is registered in unified_data.yaml "
                "but not yet compiled on disk."
            )

        checks.append(
            {
                "dataset": ds_ref,
                "status": "ready" if ds_info["compiled_on_disk"] else "needs_compile",
                "compatible": compatible,
                "task": ds_info["dataset_task"],
                "format": ds_info["canonical_format"],
                "message": reason,
            }
        )
    return checks


def _filter_init_kwargs(
    cls: type[Any],
    class_name: str,
    kwargs: dict[str, Any],
    warnings: list[str],
) -> dict[str, Any]:
    sig = inspect.signature(cls.__init__)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    unknown = sorted(k for k in kwargs if k not in sig.parameters)
    if unknown:
        warnings.append(
            f"kwargs keys {unknown} are not accepted by "
            f"{class_name}.__init__ and will be ignored."
        )
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _run_meta_device_dry_run(
    model_key: str,
    entry: dict[str, Any],
    warnings: list[str],
    errors: list[dict[str, str]],
) -> tuple[float | None, float | None]:
    class_name = str(entry.get("class_name") or "")
    if class_name in _EXTERNAL_WRAPPER_CLASSES or not class_name:
        return None, None
    cls = model_factory.list_model_classes().get(class_name)
    if cls is None:
        errors.append(
            {
                "field": "class_name",
                "message": f"Architecture '{class_name}' is not registered in models/factory.py.",
            }
        )
        return None, None

    try:
        filtered = _filter_init_kwargs(
            cls, class_name, dict(entry.get("kwargs") or {}), warnings
        )
        with torch.device("meta"):
            instance = cls(**filtered)
        total_params = sum(p.numel() for p in instance.parameters())
        return round(total_params / 1_000_000.0, 4), round((total_params * 4) / (1024 * 1024), 2)
    except (TypeError, ValueError, RuntimeError) as exc:
        msg = f"Meta-device instantiation of {class_name} for '{model_key}' failed: {exc}"
        errors.append({"field": "kwargs", "message": msg})
        return None, None


def _frozen_settings_warning(
    model_key: str,
    entry: dict[str, Any],
    existing_models: dict[str, Any],
    workspace_root: Path,
) -> str | None:
    if model_key not in existing_models:
        return None
    ckpt_dir = workspace_root / "LemGendaryModels" / model_key / "checkpoints"
    if not ckpt_dir.exists() or not any(ckpt_dir.glob("*.pth")):
        return None
    prev = existing_models[model_key]
    frozen_fields = ("class_name", "kwargs", "input_size", "loss_fn")
    changed = [f for f in frozen_fields if prev.get(f) != entry.get(f)]
    if not changed:
        return None
    return (
        f"Existing checkpoints found for '{model_key}'. Changing frozen field(s) "
        f"{', '.join(changed)} will trigger FrozenSettingsChanged on resume unless you pass "
        "--clean or --override-frozen."
    )


def _check_entry_text_and_schema(
    model_key: str,
    entry: dict[str, Any],
    raw_doc: dict[str, Any],
    *,
    is_new: bool,
    errors: list[dict[str, str]],
) -> str:
    if not _KEY_RE.match(model_key):
        errors.append(
            {
                "field": "key",
                "message": "Model key must be snake_case (2-64 chars: a-z, 0-9, _).",
            }
        )

    yaml_preview = yaml.safe_dump(
        {model_key: entry},
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
        width=96,
    )
    if _EMOJI_RE.search(yaml_preview):
        errors.append({"field": "root", "message": "Emojis are prohibited in model entries."})
    if _ABS_PATH_RE.search(yaml_preview):
        errors.append(
            {
                "field": "root",
                "message": "Absolute filesystem paths are prohibited in model entries.",
            }
        )

    if is_new and model_key in raw_doc:
        errors.append({"field": "key", "message": f"Model '{model_key}' already exists."})
    if not is_new and model_key not in raw_doc:
        errors.append({"field": "key", "message": f"Model '{model_key}' does not exist."})

    meta = dict(raw_doc.get("_registry_metadata") or {})
    existing_count = len([k for k in raw_doc if k != "_registry_metadata"])
    meta["models_count"] = max(1, existing_count + (1 if is_new else 0))
    try:
        validate_model_config({"_registry_metadata": meta, model_key: entry})
    except ModelConfigValidationError as exc:
        errors.append({"field": "schema", "message": str(exc)})
    return yaml_preview


def _check_metric_consistency(entry: dict[str, Any], errors: list[dict[str, str]]) -> None:
    val_suite = entry.get("validation_suite") or {}
    metrics = val_suite.get("metrics") or []
    primary = val_suite.get("primary_metric")
    if primary and metrics and primary not in metrics:
        errors.append(
            {
                "field": "validation_suite.primary_metric",
                "message": (
                    f"primary_metric '{primary}' must be included in "
                    f"validation_suite.metrics {metrics}."
                ),
            }
        )


def validate_and_dry_run_model(
    model_key: str,
    entry: dict[str, Any],
    *,
    is_new: bool,
    models_yaml_path: Path,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Run 7-point validation and zero-VRAM meta-device dry-run on a model entry."""
    ws_root = workspace_root or get_workspace_root()
    errors: list[dict[str, str]] = []
    warnings: list[str] = []
    raw_doc = yaml.safe_load(models_yaml_path.read_text(encoding="utf-8")) or {}

    try:
        class_names(entry)
    except ClassNamesError as exc:
        errors.append({"field": "class_names", "message": str(exc)})
    _check_metric_consistency(entry, errors)

    ds_map, _ = _load_datasets_registry(ws_root)
    dataset_checks = _check_dataset_compatibility(entry, ds_map, errors, warnings)
    params_m, fp32_mb = _run_meta_device_dry_run(model_key, entry, warnings, errors)
    frozen_warn = (
        None if is_new else _frozen_settings_warning(model_key, entry, raw_doc, ws_root)
    )
    if frozen_warn:
        warnings.append(frozen_warn)

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "computed_parameters_m": params_m,
        "estimated_fp32_mb": fp32_mb,
        "frozen_settings_warning": frozen_warn,
        "dataset_checks": dataset_checks,
        "yaml_preview": _check_entry_text_and_schema(
            model_key, entry, raw_doc, is_new=is_new, errors=errors
        ),
    }
