"""Causal Language Model Exporter for LemGendary AI Studio Assistant.

Exports trained or adapted AIHelperLemGend models to:
1. PyTorch FP32 standalone checkpoint (dist/kaggle/pytorch/AIHelperLemGend.pt)
2. ONNX FP32 with external tensor data sidecar (dist/kaggle/onnx_fp32/AIHelperLemGend_FP32.onnx)
3. ONNX FP16 with embedded weights (dist/kaggle/onnx_fp16/AIHelperLemGend.onnx); a model
   whose FP16 weights exceed 2 GB (the 1.5B backbone) gets AIHelperLemGend.onnx.data instead

ONNX export uses ``torch.onnx.export(dynamo=True)`` (the ``torch.export`` path), which is
fully symbolic. The legacy TorchScript trace (``dynamo=False``) records a static trace and
emits ``TracerWarning`` when Hugging Face masking code branches on tensor values; that
graph does not generalise to variable-length sequences. Warnings are not suppressed: the
root cause is removed by using the symbolic exporter.
"""

from __future__ import annotations

import contextlib
import gc
import logging
import os
import shutil
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any, cast

import onnx
import torch
from torch import nn

from training.export.base import (
    EXPORT_ERRORS,
    MODEL_IO_ERRORS,
    BaseModelExporter,
    spec_dataset_types,
)
from training.export.common import DEFAULT_ONNX_OPSET, ExportError, unwrap_export_model
from training.export.onnx_variants import (
    ONNX_FP16_VARIANT,
    ONNX_FP32_VARIANT,
    ONNX_INT8_VARIANT,
    convert_proto_to_fp16,
)
from training.export.onnx_weights import save_program, save_proto
from training.registry import ModelSpecification
from training.utils.lazy_imports import load_peft, load_transformers
from training.utils.paths import get_model_hub_dir

logger = logging.getLogger("lemtrain.export.llm")


_LLM_STEMS = {
    "ai_helper_lemgend": "AIHelperLemGend",
    "test_llm": "TestLLM",
}

# Upper bound of the dynamic batch dimension of the exported graph.
_MAX_EXPORT_BATCH = 32
DEFAULT_MAX_SEQ_LENGTH = 2048


def _hf_config(model: nn.Module) -> Any:
    """Return the Hugging Face config of ``model`` (or its ``.model``), else None."""
    hf_cfg = getattr(model, "config", None)
    if hf_cfg is None:
        inner = getattr(model, "model", None)
        hf_cfg = getattr(inner, "config", None)
    return hf_cfg


@contextlib.contextmanager
def _kv_cache_disabled(model: nn.Module) -> Generator[None]:
    """Turn off ``config.use_cache`` for the export and restore it afterwards.

    The KV cache returns dynamically sized tensors that ``torch.export`` cannot
    represent; disabling it is standard Hugging Face ONNX practice and configures
    the graph rather than hiding a warning.
    """
    hf_cfg = _hf_config(model)
    orig_use_cache = getattr(hf_cfg, "use_cache", None)
    if orig_use_cache is not None:
        hf_cfg.use_cache = False
    try:
        yield
    finally:
        if orig_use_cache is not None:
            hf_cfg.use_cache = orig_use_cache


def _rebuild_unquantized(raw: nn.Module) -> nn.Module | None:
    """Float32 CPU base model with ``raw``'s LoRA weights merged in; None when that fails."""
    logger.info("Detected quantized weights; loading unquantized float32 base model on CPU...")
    base_name = getattr(raw, "base_model_name", None) or "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    try:
        transformers = load_transformers()
        peft = load_peft()
        base_model = transformers.AutoModelForCausalLM.from_pretrained(
            base_name,
            torch_dtype=torch.float32,
            device_map="cpu",
            low_cpu_mem_usage=True,
        )
        # Find LoRA state dict from raw
        lora_sd = {k.replace("model.", ""): v for k, v in raw.state_dict().items() if "lora_" in k}
        inferred_r = next(
            (int(v.shape[0]) for k, v in lora_sd.items() if "lora_A" in k and v.ndim == 2),
            16,
        )
        lora_settings = getattr(raw, "lora_settings", None)
        target_modules = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
        peft_cfg = peft.LoraConfig(
            r=int(getattr(lora_settings, "lora_r", inferred_r)),
            lora_alpha=int(getattr(lora_settings, "lora_alpha", inferred_r * 2)),
            lora_dropout=float(getattr(lora_settings, "lora_dropout", 0.05)),
            use_rslora=bool(getattr(lora_settings, "use_rslora", False)),
            target_modules=target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        peft_m = peft.get_peft_model(base_model, peft_cfg)
        if lora_sd:
            peft_m.load_state_dict(lora_sd, strict=False)
        merged = peft_m.merge_and_unload()
        merged.eval()
        return merged
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        logger.warning(
            "Failed unquantized base reconstruction: %s; falling back to raw model.", exc
        )
        return None


def _prepare_unquantized_llm(model: nn.Module) -> nn.Module:
    """Unwrap or merge quantized LoRA backbones into clean float32 modules for export."""
    raw = unwrap_export_model(model)
    inner_model = getattr(raw, "model", None)
    target = inner_model if isinstance(inner_model, nn.Module) else raw

    # Detect if parameters are quantized (e.g. bitsandbytes Params4bit) before merging
    is_quantized = any(
        "Params4bit" in type(p).__name__ or "Int8" in type(p).__name__ for p in raw.parameters()
    )

    # If it is an unquantized PeftModel, merge and unload LoRA adapters into clean base model
    merge_fn: Callable[[], nn.Module] | None = getattr(cast(Any, target), "merge_and_unload", None)
    if not is_quantized and callable(merge_fn):
        try:
            logger.info(
                "Merging PeftModel adapters into unquantized base module for ONNX export..."
            )
            merged: nn.Module = merge_fn()
            merged = merged.float()
            merged.eval()
            return merged
        except (AttributeError, RuntimeError, ValueError) as exc:
            logger.warning(
                "Could not merge_and_unload directly (%s); attempting reconstruction.", exc
            )

    if is_quantized:
        rebuilt = _rebuild_unquantized(raw)
        if rebuilt is not None:
            return rebuilt

    return target


def _optimum_python_executable() -> Path | None:
    """Locate the isolated ``AILemGend`` venv Python for Optimum-ONNX export, if present."""
    workspace_root = Path(__file__).resolve().parents[3]
    for rel in ("AILemGend/.venv/Scripts/python.exe", "AILemGend/.venv/bin/python"):
        candidate = workspace_root / rel
        if candidate.is_file():
            return candidate
    return None


def _export_fp32_optimum(model: nn.Module, fp32_onnx_path: Path) -> dict[str, Path] | None:
    """Export FP32 ONNX with KV-cache and position_ids via Optimum-ONNX; None if unavailable."""
    if not hasattr(model, "save_pretrained"):
        return None

    import subprocess
    import tempfile

    opt_py = _optimum_python_executable()
    if opt_py is None:
        return None

    logger.info(
        "Exporting FP32 ONNX LLM graph to %s via Optimum-ONNX (%s, use_cache=True)...",
        fp32_onnx_path,
        opt_py,
    )
    fp32_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lem_optimum_hf_") as tmp_hf:
        with tempfile.TemporaryDirectory(prefix="lem_optimum_onnx_") as tmp_onnx:
            cast(Any, model).save_pretrained(tmp_hf)
            script = (
                "import sys; "
                "from optimum.exporters.onnx import main_export; "
                "main_export(sys.argv[1], output=sys.argv[2], "
                "task='text-generation-with-past', no_post_process=True)"
            )
            proc = subprocess.run(
                [str(opt_py), "-c", script, tmp_hf, tmp_onnx],
                check=False,
                capture_output=True,
                text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if proc.returncode != 0:
                logger.warning(
                    "Optimum-ONNX subprocess export failed (rc=%d): %s",
                    proc.returncode,
                    (proc.stderr or proc.stdout).strip()[-500:],
                )
                return None
            src_onnx = Path(tmp_onnx) / "model.onnx"
            if not src_onnx.exists():
                return None
            loaded = onnx.load(str(src_onnx), load_external_data=True)
            data_path = save_proto(loaded, fp32_onnx_path, ONNX_FP32_VARIANT.layout)
            del loaded
            gc.collect()
    exported = {ONNX_FP32_VARIANT.key: fp32_onnx_path}
    if data_path is not None:
        exported[ONNX_FP32_VARIANT.data_key] = data_path
    return exported


def _export_fp32_with_sidecar(
    model: nn.Module, fp32_onnx_path: Path, max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH
) -> dict[str, Path]:
    """FP32 ONNX graph with weights in a ``.onnx.data`` sidecar; {} on failure."""
    optimum_result = _export_fp32_optimum(model, fp32_onnx_path)
    if optimum_result is not None:
        return optimum_result
    logger.info(
        "Exporting FP32 ONNX LLM graph to %s (dynamo=True, torch.export path)...",
        fp32_onnx_path,
    )
    device = torch.device("cpu")
    dummy_input_ids = torch.randint(1, 1000, (2, 16), dtype=torch.long, device=device)
    dummy_attention_mask = torch.ones((2, 16), dtype=torch.long, device=device)
    batch_dim = torch.export.Dim("batch", min=1, max=_MAX_EXPORT_BATCH)
    seq_dim = torch.export.Dim("sequence", min=1, max=max_seq_length)
    # attention_mask shares the batch/sequence symbols of input_ids; naming them twice makes
    # the ONNX exporter warn that the second names are unused. Dim.AUTO lets torch.export
    # infer the equality from the graph, so each axis is named exactly once.
    dynamic_shapes = {
        "input_ids": {0: batch_dim, 1: seq_dim},
        "attention_mask": {0: torch.export.Dim.AUTO, 1: torch.export.Dim.AUTO},
    }
    try:
        with _kv_cache_disabled(model), torch.no_grad():
            program = torch.onnx.export(
                model,
                args=(dummy_input_ids,),
                kwargs={"attention_mask": dummy_attention_mask},
                input_names=["input_ids", "attention_mask"],
                output_names=["logits"],
                dynamic_shapes=dynamic_shapes,
                opset_version=DEFAULT_ONNX_OPSET,
                dynamo=True,
                # Progress lines contain symbols a cp1252 console cannot encode.
                verbose=False,
            )
        if program is None:
            raise ExportError("ONNX_EXPORT_FAILED", "torch.onnx.export returned no ONNX program")
        data_path = save_program(program, fp32_onnx_path, ONNX_FP32_VARIANT.layout)
    except EXPORT_ERRORS:
        logger.exception(
            "Dynamo ONNX export failed for %s. Check the model forward() signature "
            "(input_ids, attention_mask) against torch.export.",
            fp32_onnx_path.name,
        )
        return {}
    exported = {ONNX_FP32_VARIANT.key: fp32_onnx_path}
    if data_path is not None:
        exported[ONNX_FP32_VARIANT.data_key] = data_path
    return exported


def _export_fp16_integrated(fp32_onnx_path: Path, fp16_onnx_path: Path) -> dict[str, Path]:
    """Convert the FP32 ONNX graph to FP16 (FP32 I/O); embedded below 2 GB; {} on failure."""
    logger.info("Converting FP32 ONNX LLM graph to FP16: %s...", fp16_onnx_path)
    if not fp32_onnx_path.exists():
        logger.error("FP16 ONNX export skipped: FP32 source %s does not exist.", fp32_onnx_path)
        return {}
    try:
        model = onnx.load(str(fp32_onnx_path), load_external_data=True)
        m16 = convert_proto_to_fp16(model, keep_io_types=True, disable_shape_infer=True)
        del model
        gc.collect()
        data_path = save_proto(m16, fp16_onnx_path, ONNX_FP16_VARIANT.layout)
        del m16
        gc.collect()
    except EXPORT_ERRORS:
        logger.exception("FP16 ONNX conversion failed for %s", fp16_onnx_path)
        return {}
    exported = {ONNX_FP16_VARIANT.key: fp16_onnx_path}
    if data_path is not None:
        exported[ONNX_FP16_VARIANT.data_key] = data_path
    return exported


def _export_int8_integrated(fp32_onnx_path: Path, int8_onnx_path: Path) -> dict[str, Path]:
    """Quantize the FP32 ONNX LLM graph to INT8 (per-channel QInt8); {} on failure."""
    logger.info("Quantizing FP32 ONNX LLM graph to INT8: %s...", int8_onnx_path)
    if not fp32_onnx_path.exists():
        logger.error("INT8 ONNX export skipped: FP32 source %s does not exist.", fp32_onnx_path)
        return {}
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8_onnx_path.parent.mkdir(parents=True, exist_ok=True)
        source = _quant_pre_process(fp32_onnx_path, int8_onnx_path.parent)
        quantize_dynamic(
            model_input=str(source),
            model_output=str(int8_onnx_path),
            weight_type=QuantType.QInt8,
            per_channel=True,
            use_external_data_format=False,
        )
        gc.collect()
    except EXPORT_ERRORS:
        logger.exception("INT8 ONNX quantization failed for %s", int8_onnx_path)
        return {}
    finally:
        _remove_pre_process_files(int8_onnx_path.parent)
    return {ONNX_INT8_VARIANT.key: int8_onnx_path}


_PRE_PROCESS_STEM = ".int8_preprocessed"
"""Temporary file stem of the quantization pre-processed FP32 graph (and its data)."""


def _quant_pre_process(fp32_onnx_path: Path, work_dir: Path) -> Path:
    """Run ORT quantization pre-processing (shape inference) on the FP32 graph.

    ``quantize_dynamic`` needs inferred shapes to pick per-channel axes and tags the result
    with ``onnx.quant.pre_process``; without it ORT warns and quantizes blind. The ORT graph
    optimizer is skipped: it cannot serialize graphs above the 2 GB protobuf limit. Weights
    go to one external data file, since the FP32 LLM exceeds that limit.
    """
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre_path = work_dir / f"{_PRE_PROCESS_STEM}.onnx"
    quant_pre_process(
        input_model=str(fp32_onnx_path),
        output_model_path=str(pre_path),
        skip_optimization=True,
        skip_symbolic_shape=True,
        auto_merge=True,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        external_data_location=f"{_PRE_PROCESS_STEM}.onnx.data",
    )
    return pre_path


def _export_genai_int8(
    onnx_module: nn.Module, base_model_name: str | None, out_dir: Path
) -> dict[str, Path]:
    """Build an onnxruntime-genai INT8 CPU bundle (native KV-cache) via ``AILemGend\\.venv``."""
    opt_py = _optimum_python_executable()
    if opt_py is None or not hasattr(onnx_module, "save_pretrained") or not base_model_name:
        return {}

    import subprocess
    import tempfile

    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Building onnxruntime-genai INT8 CPU bundle in %s...", out_dir)
    with tempfile.TemporaryDirectory(prefix="lem_genai_hf_") as tmp_hf:
        cast(Any, onnx_module).save_pretrained(tmp_hf)
        prep_script = (
            "import json, sys; from pathlib import Path; "
            "from transformers import AutoConfig, AutoTokenizer; "
            "base_id, hf_dir = sys.argv[1], Path(sys.argv[2]); "
            "AutoConfig.from_pretrained(base_id, local_files_only=True).save_pretrained(hf_dir); "
            "cfg_p = hf_dir / 'config.json'; "
            "cfg = json.loads(cfg_p.read_text(encoding='utf-8')); "
            "cfg['rope_scaling'] = cfg.get('rope_scaling') or {'rope_type': 'default'}; "
            "cfg_p.write_text(json.dumps(cfg, indent=2), encoding='utf-8'); "
            "AutoTokenizer.from_pretrained(base_id, local_files_only=True).save_pretrained(hf_dir)"
        )
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        prep = subprocess.run(
            [str(opt_py), "-c", prep_script, base_model_name, tmp_hf],
            check=False,
            capture_output=True,
            text=True,
            creationflags=flags,
        )
        if prep.returncode != 0:
            logger.warning(
                "GenAI config/tokenizer prep failed (rc=%d): %s",
                prep.returncode,
                (prep.stderr or prep.stdout).strip()[-400:],
            )
            return {}
        build = subprocess.run(
            [
                str(opt_py),
                "-m",
                "onnxruntime_genai.models.builder",
                "-i",
                tmp_hf,
                "-o",
                str(out_dir),
                "-p",
                "int8",
                "-e",
                "cpu",
            ],
            check=False,
            capture_output=True,
            text=True,
            creationflags=flags,
        )
        if build.returncode != 0:
            logger.warning(
                "onnxruntime-genai INT8 build failed (rc=%d): %s",
                build.returncode,
                (build.stderr or build.stdout).strip()[-400:],
            )
            return {}
    genai_onnx = out_dir / "model.onnx"
    return {"genai_int8": genai_onnx} if genai_onnx.exists() else {}


def _remove_pre_process_files(work_dir: Path) -> None:
    """Delete the temporary pre-processed graph so it never lands in the variation dir."""
    for leftover in work_dir.glob(f"{_PRE_PROCESS_STEM}*"):
        leftover.unlink(missing_ok=True)


def llm_pt_payload(model: nn.Module, model_key: str) -> dict[str, Any]:
    """The LLM ``.pt`` payload: ``model_state`` and ``metadata`` (the suite's dict format).

    The same keys as the vision and forex ``.pt`` files, so one loader
    (:func:`training.utils.model_payload.load_model_payload`) reads all of them. The module
    object is not pickled (a quantized or adapter-wrapped backbone does not pickle portably);
    ``metadata`` names the model key, the architecture class and the base model.
    """
    metadata: dict[str, Any] = {"model_key": model_key, "architecture": type(model).__name__}
    base_model = getattr(model, "base_model_name", None)
    if isinstance(base_model, str):
        metadata["base_model"] = base_model
    return {"model_state": model.state_dict(), "metadata": metadata}


def export_llm_tri_format(
    model: nn.Module,
    model_key: str = "ai_helper_lemgend",
    output_dir: Path | str | None = None,
    max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH,
) -> dict[str, Path]:
    """Export Causal LLM into all 3 required isolated Kaggle variations.

    ``max_seq_length`` bounds the dynamic sequence dimension of the ONNX graph.
    """
    target_dir = Path(output_dir).resolve() if output_dir else get_model_hub_dir(model_key)
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.path.exists("/kaggle"):
        shutil.rmtree(target_dir / ".export_staging", ignore_errors=True)
        logger.info(
            "Skipping in-process LLM export on Kaggle to preserve 19.5 GiB /kaggle/working disk; "
            "push checkpoints and run post-training variation-by-variation export."
        )
        return {}

    target_dir.mkdir(parents=True, exist_ok=True)

    dist_dir = target_dir / "dist" / "kaggle"
    dirs = {name: dist_dir / name for name in ("pytorch", "onnx_fp32", "onnx_fp16", "onnx_int8")}
    for variation_dir in dirs.values():
        variation_dir.mkdir(parents=True, exist_ok=True)

    exported_files: dict[str, Path] = {}

    model_to_export = unwrap_export_model(model)
    model_to_export.eval()
    model_to_export.to(torch.device("cpu"))

    binary_stem = _LLM_STEMS.get(model_key, "".join(part.title() for part in model_key.split("_")))

    # 1. PyTorch Standalone Binary (.pt)
    pt_path = dirs["pytorch"] / f"{binary_stem}.pt"
    logger.info("Saving standalone PyTorch LLM weights to %s...", pt_path)
    try:
        torch.save(llm_pt_payload(model_to_export, model_key), str(pt_path))
        exported_files["pt"] = pt_path
    except MODEL_IO_ERRORS as exc:
        logger.error("Failed saving PyTorch LLM weights to %s: %s", pt_path, exc)

    # 2. ONNX FP32 with External Tensor Data Sidecar
    onnx_module = _prepare_unquantized_llm(model_to_export)
    fp32_onnx_path = dirs["onnx_fp32"] / f"{binary_stem}_FP32.onnx"
    exported_files.update(_export_fp32_with_sidecar(onnx_module, fp32_onnx_path, max_seq_length))

    # 3. ONNX FP16 with Integrated Weights (.onnx)
    exported_files.update(
        _export_fp16_integrated(fp32_onnx_path, dirs["onnx_fp16"] / f"{binary_stem}.onnx")
    )

    # 4. ONNX INT8 Quantized (_INT8.onnx)
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.path.exists("/kaggle"):
        logger.info(
            "Skipping in-process INT8 ONNX quantization on Kaggle to avoid 30 GB RAM OOM; "
            "run post-training quantization after train.py exits."
        )
    else:
        exported_files.update(
            _export_int8_integrated(fp32_onnx_path, dirs["onnx_int8"] / f"{binary_stem}_INT8.onnx")
        )
        raw_base = getattr(model_to_export, "base_model_name", None)
        base_model_name = raw_base if isinstance(raw_base, str) else None
        exported_files.update(
            _export_genai_int8(onnx_module, base_model_name, target_dir / "dist" / "genai_int8")
        )

    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.path.exists("/kaggle"):
        shutil.rmtree(target_dir / ".export_staging", ignore_errors=True)

    return exported_files


class LLMModelExporter(BaseModelExporter):
    """Exporter for Causal LLM architectures adhering to S.O.L.I.D. contracts."""

    def supports(self, model_key: str, spec: ModelSpecification | None = None) -> bool:
        """Determines if the model is an instruction-tuned or causal LLM."""
        resolved_spec = self.resolve_spec(model_key, spec)
        if resolved_spec:
            cat = (resolved_spec.category or "").lower()
            d_types = spec_dataset_types(resolved_spec)
            return (
                cat == "llm" or "text_instruction" in d_types or "llm" in resolved_spec.key.lower()
            )
        return "llm" in model_key.lower() or "ai_helper" in model_key.lower()

    def export(
        self,
        model: Any,
        model_key: str,
        output_dir: Path | str | None = None,
        spec: ModelSpecification | None = None,
        **kwargs: Any,
    ) -> dict[str, Path]:
        """Export Causal LLM into all 3 required isolated Kaggle variations.

        ``max_seq_length`` (kwarg) bounds the graph's dynamic sequence dimension.
        """
        target_dir = self.resolve_destination(model_key, output_dir)
        return export_llm_tri_format(
            model=model,
            model_key=model_key,
            output_dir=target_dir,
            max_seq_length=int(kwargs.get("max_seq_length", DEFAULT_MAX_SEQ_LENGTH)),
        )
