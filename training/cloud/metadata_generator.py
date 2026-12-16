"""Kaggle Models Hub metadata generator.

Builds ``model_metadata.yaml`` for every model from the registry (``unified_models_v2.yaml``) and
``canonical_capabilities.yaml``. The Kaggle owner is always resolved from the active credentials,
never hardcoded. Regeneration rebuilds generated fields and preserves any field listed under
``hand_edited`` in the existing file.
"""

from __future__ import annotations

import importlib
import json
import logging
import textwrap
from pathlib import Path

import yaml

from training.cloud.credentials import resolve_kaggle_credentials
from training.cloud.model_metadata import (
    METADATA_FILENAME,
    MetadataValidationError,
    ModelMetadata,
    ModelPublishing,
    ModelSection,
    ModelText,
    VariationLicensing,
    VariationLineage,
    VariationSection,
)
from training.cloud.variations import (
    ALL_KNOWN_VARIATIONS,
    ONNX_FP16,
    ONNX_GENAI,
    ONNX_INT8,
    PT_SUFFIX,
    PYTORCH_DEFAULT,
    PYTORCH_FP32,
    VARIATIONS,
    KaggleVariation,
    variation_files,
)
from training.ecosystem import docs_url
from training.registry import KaggleModelMetadata, ModelSpecification, get_model_registry
from training.registry.kaggle_datasets import model_kaggle_dataset_urls
from training.utils.paths import get_model_hub_dir, get_workspace_root

logger = logging.getLogger("lemtrain.cloud.metadata")

DEFAULT_LICENSE = "CC BY-NC 4.0"
_DEFAULT_SUBTITLE_PREFIX = "Authoritative checkpoint for"


def resolve_whitepaper_url(model_key: str) -> str:
    """Resolve the published GitHub Pages HTML URL for a given model's technical whitepaper."""
    try:
        docs_dir = (get_workspace_root() / "lemgendary-docs").resolve()
        caps_path = docs_dir / "canonical_capabilities.yaml"
        manifest_path = docs_dir / "manifest" / "documents.json"

        if caps_path.exists() and manifest_path.exists():
            caps = yaml.safe_load(caps_path.read_text(encoding="utf-8")) or {}
            models = caps.get("models", [])
            target_model = next((m for m in models if m.get("id") == model_key), None)

            if target_model:
                whitepaper_ref = target_model.get("evidence", {}).get("whitepaper", "")
                md_filename = Path(whitepaper_ref).name

                docs_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                for doc in docs_manifest.get("documents", []):
                    doc_md_filename = Path(doc.get("md_path", "")).name
                    if doc_md_filename == md_filename or (
                        model_key == "ai_helper_lemgend" and doc.get("id") == "foundation-llm"
                    ):
                        return f"{docs_url()}/{doc.get('html_path')}"
    except (
        OSError,
        UnicodeDecodeError,
        ValueError,
        yaml.YAMLError,
        AttributeError,
        TypeError,
    ) as exc:
        # OSError: unreadable docs files; ValueError: json.JSONDecodeError;
        # Attribute/TypeError: capability/manifest entries of unexpected shape.
        logger.warning("Could not resolve whitepaper URL for %s: %s", model_key, exc)

    return f"{docs_url()}/index.html"


def _provenance_sources(
    k_meta: KaggleModelMetadata | None, spec: ModelSpecification, whitepaper_url: str
) -> list[str]:
    """Registry provenance sources plus the academic link and whitepaper URL (no duplicates)."""
    sources = list(k_meta.provenance_sources) if k_meta else []
    ref = spec.academic_reference
    if ref and ref.link and ref.link not in sources:
        sources.append(ref.link)
    if whitepaper_url and whitepaper_url not in sources:
        sources.append(whitepaper_url)
    return sources


def _model_section(
    model_key: str, spec: ModelSpecification, owner: str, dataset_urls: list[str]
) -> ModelSection:
    """The generated ``model`` section from the registry's Kaggle metadata."""
    k_meta = spec.kaggle_metadata
    slug = k_meta.slug if k_meta and k_meta.slug else model_key.replace("_", "-").lower()
    subtitle = k_meta.subtitle if k_meta and k_meta.subtitle else ""
    if not subtitle or subtitle.startswith(_DEFAULT_SUBTITLE_PREFIX):
        subtitle = spec.architecture_type
    keywords = list(k_meta.tags) if k_meta else []
    whitepaper_url = resolve_whitepaper_url(model_key)
    return ModelSection(
        owner=owner,
        slug=slug,
        text=ModelText(
            title=k_meta.title if k_meta and k_meta.title else spec.name,
            subtitle=subtitle,
            description=_build_description(
                spec, (owner, slug), dataset_urls, whitepaper_url, keywords
            ),
        ),
        publishing=ModelPublishing(
            is_private=False,
            license=k_meta.license if k_meta and k_meta.license else DEFAULT_LICENSE,
            keywords=keywords,
            provenance_sources=_provenance_sources(k_meta, spec, whitepaper_url),
            publish_time=None,
        ),
    )


def _build_description(
    spec: ModelSpecification,
    owner_slug: tuple[str, str],
    dataset_urls: list[str],
    whitepaper_url: str | None = None,
    keywords: list[str] | None = None,
) -> str:
    """Return the Kaggle model description; ``owner_slug`` is ``(owner, slug)``."""
    lines = _description_overview_lines(spec, owner_slug, dataset_urls, keywords)
    lines.extend(_citation_lines(spec, whitepaper_url or resolve_whitepaper_url(spec.key)))
    return "\n".join(lines).strip() + "\n"


def _description_overview_lines(
    spec: ModelSpecification,
    owner_slug: tuple[str, str],
    dataset_urls: list[str],
    keywords: list[str] | None,
) -> list[str]:
    """Description, architecture, keywords, training data and variation handles."""
    owner, slug = owner_slug
    raw_desc = spec.description or spec.name
    wrapped_desc = textwrap.fill(raw_desc, width=100) if len(raw_desc) > 100 else raw_desc
    lines: list[str] = [wrapped_desc, ""]
    lines.append(f"**Architecture:** {spec.architecture_type}")
    lines.append(f"**Category:** {spec.category}")
    active_keywords: list[str] = []
    if keywords:
        active_keywords = list(keywords)
    elif spec.kaggle_metadata and spec.kaggle_metadata.tags:
        active_keywords = list(spec.kaggle_metadata.tags)
    if active_keywords:
        lines.append(f"**Keywords / Tags:** {', '.join(active_keywords)}")
    if dataset_urls:
        lines.append("")
        lines.append("**Training data:**")
        for url in dataset_urls:
            lines.append(f"- {url}")
    lines.append("")
    lines.append("**Variations:**")
    for variation in VARIATIONS:
        lines.append(f"- `{variation.handle(owner, slug)}` - {variation.label}")
    return lines


def _citation_lines(spec: ModelSpecification, resolved_whitepaper: str) -> list[str]:
    """The "Citations & Technical Documentation" block."""
    lines = ["", "### Citations & Technical Documentation"]
    if resolved_whitepaper:
        lines.append(
            f"- **Architecture Whitepaper:**\n  [Whitepaper Reference]({resolved_whitepaper})"
        )

    ref = spec.academic_reference
    if ref and ref.title:
        citation = f"{ref.authors} ({ref.year}). {ref.title}. {ref.venue}".strip()
        full_ref = f"- **Academic Reference:** {citation} {ref.link}".strip()
        if len(full_ref) > 100:
            wrapped_ref = textwrap.fill(
                full_ref,
                width=100,
                subsequent_indent="  ",
                break_long_words=False,
                break_on_hyphens=False,
            )
            lines.append(wrapped_ref)
        else:
            lines.append(full_ref)
    elif not resolved_whitepaper:
        hub = docs_url()
        lines.append(f"- **Documentation Hub:** [{hub}]({hub})")
    return lines


class KaggleMetadataService:
    """Generates, merges and writes ``model_metadata.yaml`` files."""

    def __init__(self, owner_slug: str | None = None) -> None:
        self._owner_slug = owner_slug
        self.registry = get_model_registry()

    @property
    def owner_slug(self) -> str:
        """Kaggle owner slug, resolved from credentials on first use."""
        if not self._owner_slug:
            user, _key = resolve_kaggle_credentials()
            self._owner_slug = user
        return self._owner_slug

    # ------------------------------------------------------------------ generation
    def generate_metadata(
        self,
        model_key: str,
        spec: ModelSpecification | None = None,
        owner_slug: str | None = None,
    ) -> ModelMetadata:
        """Build the metadata document for a model from registry data."""
        resolved = spec or self.registry.get_model(model_key)
        if resolved is None:
            raise MetadataValidationError(
                model_key, [f"model '{model_key}' is not in the registry"]
            )

        owner = owner_slug or self.owner_slug
        dataset_urls = self._dataset_urls(resolved)
        model = _model_section(model_key, resolved, owner, dataset_urls)
        return ModelMetadata(
            model_key=model_key,
            model=model,
            variations=self._variation_sections(resolved, model, dataset_urls, model_key),
        )

    def _variation_sections(
        self,
        spec: ModelSpecification,
        model: ModelSection,
        dataset_urls: list[str],
        model_key: str,
    ) -> dict[str, VariationSection]:
        """One generated section per supported variation (the base one is fine-tunable)."""
        owner, slug = model.owner, model.slug
        stem = spec.filename or model_key
        variations: dict[str, VariationSection] = {}
        base_handle = f"{owner}/{slug}/pytorch/default"
        is_llm = spec.category == "llm" or getattr(spec, "dataset_type", "") in (
            "text_instruction",
            "llm",
        )
        pool = ALL_KNOWN_VARIATIONS if is_llm else VARIATIONS
        for variation in pool:
            is_base = variation is PYTORCH_DEFAULT
            variations[variation.key] = VariationSection(
                overview=self._variation_overview(spec, variation),
                usage=self.variation_usage(owner, slug, stem, variation),
                licensing=VariationLicensing(
                    license=model.publishing.license,
                    fine_tunable=is_base,
                    training_data=list(dataset_urls),
                ),
                lineage=VariationLineage(
                    model_instance_type="BaseModel" if is_base else "KaggleVariant",
                    base_model_instance="" if is_base else base_handle,
                    external_base_model_url="",
                ),
                version_notes=f"{spec.name} - {variation.label} release",
            )
        return variations

    def merge_hand_edited(self, generated: ModelMetadata, existing: ModelMetadata) -> ModelMetadata:
        """Keep manual edits: each dotted path in existing.hand_edited overrides generation."""
        merged = generated
        kept: list[str] = []
        for dotted in existing.hand_edited:
            try:
                value = existing.get_path(dotted)
                merged = merged.with_path(dotted, value)
            except KeyError:
                logger.warning(
                    "hand_edited path '%s' no longer exists for %s; dropped",
                    dotted,
                    generated.model_key,
                )
                continue
            kept.append(dotted)
        merged.hand_edited = kept
        return merged

    # ------------------------------------------------------------------ persistence
    def metadata_path(self, model_key: str, output_dir: Path | str | None = None) -> Path:
        """Return the model_metadata.yaml path for a model."""
        if output_dir:
            base = Path(output_dir).resolve()
        else:
            base = get_model_hub_dir(model_key, create=False)
        return base / METADATA_FILENAME

    def build(
        self,
        model_key: str,
        output_dir: Path | str | None = None,
        spec: ModelSpecification | None = None,
        owner_slug: str | None = None,
    ) -> ModelMetadata:
        """Generate metadata, merge hand edits from an existing file and validate."""
        generated = self.generate_metadata(model_key, spec=spec, owner_slug=owner_slug)
        path = self.metadata_path(model_key, output_dir)
        merged = generated
        if path.exists():
            merged = self.merge_hand_edited(generated, ModelMetadata.load(path))
        merged.ensure_valid()
        return merged

    def write_metadata(
        self,
        model_key: str,
        output_dir: Path | str | None = None,
        spec: ModelSpecification | None = None,
        owner_slug: str | None = None,
    ) -> Path:
        """Generate, merge, validate and write model_metadata.yaml and model-metadata.json.

        Returns the yaml path.
        """
        metadata = self.build(model_key, output_dir=output_dir, spec=spec, owner_slug=owner_slug)
        yaml_path = self.metadata_path(model_key, output_dir)
        metadata.write(yaml_path)

        # Write canonical model-metadata.json in same folder
        json_path = yaml_path.parent / "model-metadata.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metadata.kaggle_model_payload(), f, indent=2)

        logger.info("Wrote Kaggle model metadata: %s and %s", yaml_path, json_path)
        return yaml_path

    def generate_all(
        self,
        base_dir: Path | str | None = None,
        owner_slug: str | None = None,
    ) -> tuple[dict[str, Path], dict[str, list[str]]]:
        """Write metadata for all registered models; return (written paths, errors per model)."""
        written: dict[str, Path] = {}
        failures: dict[str, list[str]] = {}
        for key, spec in self.registry.get_all_models().items():
            if key.startswith("_"):
                continue
            out_dir = (Path(base_dir).resolve() / key) if base_dir else None
            try:
                written[key] = self.write_metadata(
                    key, output_dir=out_dir, spec=spec, owner_slug=owner_slug
                )
            except MetadataValidationError as exc:
                failures[key] = exc.errors
                logger.error("Metadata generation failed for %s: %s", key, exc)
        logger.info(
            "Metadata generation complete: %d written, %d failed", len(written), len(failures)
        )
        return written, failures

    # ------------------------------------------------------------------ content builders
    @staticmethod
    def _dataset_urls(spec: ModelSpecification) -> list[str]:
        return model_kaggle_dataset_urls(spec.raw_config)

    @staticmethod
    def _variation_overview(spec: ModelSpecification, variation: KaggleVariation) -> str:
        stem = spec.filename or spec.key
        if variation is PYTORCH_DEFAULT:
            return (
                f"Training checkpoints for {spec.name} (best.pth, latest.pth) with the model "
                "README and "
                "training metrics.csv. Includes complete fine-tuning state and architecture "
                "telemetry for evaluation, "
                "resuming training, or transfer learning."
            )
        if variation is PYTORCH_FP32:
            return (
                f"Production PyTorch FP32 standalone TorchScript weight binary ({stem}.pt) for "
                f"{spec.name}. "
                "Optimized for direct CPU and CUDA server inference without external dependencies."
            )
        if variation is ONNX_FP16:
            return (
                f"ONNX half-precision (FP16) computational graph ({stem}.onnx) for {spec.name}. "
                "Engineered for high-throughput, low-latency, and low-VRAM edge inference via ONNX "
                "Runtime with TensorRT or CUDA Execution Providers."
            )
        if variation is ONNX_INT8:
            return (
                f"ONNX 8-bit integer quantized (INT8) computational graph ({stem}_INT8.onnx) for "
                f"{spec.name}. Engineered for compact edge and CPU/GPU inference under 1.6 GB."
            )
        if variation is ONNX_GENAI:
            return (
                f"ONNX Runtime GenAI INT8 KV-cache bundle (model.onnx) for {spec.name}. "
                "Engineered for fast local CPU autoregressive token generation."
            )
        return (
            f"ONNX full-precision (FP32) computational graph ({stem}_FP32.onnx) for {spec.name}. "
            "Engineered for high-precision validation and broad hardware compatibility. "
            "Note: The .onnx graph and its external weights tensor file (.onnx.data) must reside "
            "in the same runtime directory."
        )

    @staticmethod
    def variation_usage(owner: str, slug: str, stem: str, variation: KaggleVariation) -> str:
        """Python usage snippet of one Kaggle model variation (loads its release files)."""
        handle = variation.handle(owner, slug)
        if variation is PYTORCH_DEFAULT:
            return (
                "```python\n"
                "import kagglehub\n"
                "import torch\n\n"
                f'path = kagglehub.model_download("{handle}")\n'
                'checkpoint = torch.load(f"{path}/checkpoints/best.pth", map_location="cpu")\n'
                "```\n"
            )
        if variation is PYTORCH_FP32:
            # Deferred: model_payload imports torch, which metadata sync does not otherwise need.
            payload = importlib.import_module("training.utils.model_payload")

            return (
                "```python\n"
                "import kagglehub\n"
                "import torch\n\n"
                f'path = kagglehub.model_download("{handle}")\n'
                f'model_path = f"{{path}}/{stem}{PT_SUFFIX}"\n'
                + "".join(payload.pt_load_source("model_path", '"cpu"'))
                + "# pt_model: the pickled nn.Module (None for weights-only files); "
                "state: the weights\n"
                "```\n"
            )
        if variation is ONNX_GENAI:
            return (
                "```python\n"
                "import kagglehub\n"
                "import onnxruntime_genai as og\n\n"
                f'path = kagglehub.model_download("{handle}")\n'
                "model = og.Model(path)\n"
                "tokenizer = og.Tokenizer(model)\n"
                "```\n"
            )
        file_name = variation_files(variation, stem)[0]
        return (
            "```python\n"
            "import kagglehub\n"
            "import onnxruntime as ort\n\n"
            f'path = kagglehub.model_download("{handle}")\n'
            "session = ort.InferenceSession(\n"
            f'    f"{{path}}/{file_name}",\n'
            '    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],\n'
            ")\n"
            "```\n"
        )


def load_model_metadata(model_key: str, base_dir: Path | str | None = None) -> ModelMetadata:
    """Load and validate the existing model_metadata.yaml for a model."""
    svc = KaggleMetadataService()
    path = svc.metadata_path(model_key, Path(base_dir) / model_key if base_dir else None)
    metadata = ModelMetadata.load(path)
    metadata.ensure_valid()
    return metadata


def generate_kaggle_metadata(
    model_key: str,
    output_dir: Path | str | None = None,
    owner_slug: str | None = None,
) -> Path:
    """Convenience functional interface for generating model_metadata.yaml."""
    svc = KaggleMetadataService(owner_slug=owner_slug)
    return svc.write_metadata(model_key=model_key, output_dir=output_dir)


__all__ = [
    "KaggleMetadataService",
    "generate_kaggle_metadata",
    "load_model_metadata",
]
