"""BFS checkpoint recovery engine across Kaggle mounts, model hubs, and local scratch dirs."""

import concurrent.futures
import importlib
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Any

from training.cloud.errors import kagglehub_errors
from training.ecosystem import kaggle_owner
from training.platform_paths import colab_paths, kaggle_paths, on_colab, on_kaggle
from training.utils.paths import (
    MODELS_FOLDER,
    get_models_hub_root,
    get_project_root,
    get_workspace_root,
    unique_resolved,
)

logger = logging.getLogger("lemtrain.checkpoint.recovery")


def is_fresh_start() -> bool:
    """Return True when LEM_FRESH_START requests skipping all checkpoint recovery."""
    return os.environ.get("LEM_FRESH_START", "").strip().lower() in {"1", "true", "yes"}


def is_resume_from_best() -> bool:
    """Return True when LEM_RESUME_FROM_BEST requests resuming only from best checkpoint."""
    return os.environ.get("LEM_RESUME_FROM_BEST", "").strip().lower() in {"1", "true", "yes"}


_is_fresh_start = is_fresh_start
_is_resume_from_best = is_resume_from_best


def _apply_resume_filter(discovered: dict[str, Path]) -> dict[str, Path]:
    """Restrict discovered checkpoints to best.pth when LEM_RESUME_FROM_BEST=1."""
    if _is_resume_from_best() and "best" in discovered:
        if os.environ.get("RANK", "0") == "0":
            print(
                "[RECOVERY] LEM_RESUME_FROM_BEST=1 set; resuming strictly from best.pth.",
                flush=True,
            )
        return {"best": discovered["best"]}
    return discovered


def _probe_kagglehub_checkpoints(kh_mod: Any, model_name: str) -> Path | None:
    """Probe KaggleHub (5s timeout) for a published checkpoint directory of ``model_name``."""
    if _is_fresh_start():
        return None
    k_user = kaggle_owner()
    k_slug = model_name.replace("_", "-")
    if "nima-aesthetic" in k_slug:
        k_slug = k_slug.replace("nima-aesthetic", "nima-aesthetics")
    k_handle = f"{k_user}/{k_slug}/pytorch/default"

    model_download_fn = getattr(kh_mod, "model_download", None)
    if not callable(model_download_fn):
        return None
    if os.environ.get("RANK", "0") == "0":
        print(
            f"[RECOVERY] Probing KaggleHub checkpoints for '{k_handle}' (5s timeout)...", flush=True
        )
    probe_tuple = tuple(kagglehub_errors())
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(model_download_fn, k_handle)
            dl_res = future.result(timeout=5.0)
    except concurrent.futures.TimeoutError:
        print(
            "[RECOVERY] KaggleHub checkpoint probe timed out (5s). Skipping remote probe.",
            flush=True,
        )
        return None
    except (RuntimeError, *probe_tuple) as kh_exc:
        logger.debug("KaggleHub checkpoint probe notice for %s: %s", k_handle, kh_exc)
        return None
    dl_path = Path(str(dl_res))
    if not dl_path.exists():
        return None
    logger.info("KaggleHub resolved checkpoint directory: %s", dl_path)
    if os.environ.get("RANK", "0") == "0":
        print(f"[RECOVERY] Discovered KaggleHub checkpoint directory: {dl_path}", flush=True)
    return dl_path


def _norm(name: str) -> str:
    """Lower-case ``name`` without ``_`` and ``-`` (model-name matching)."""
    return name.lower().replace("_", "").replace("-", "")


def _append_kaggle_mounts(roots: list[Path], kaggle_input: Path, model_name: str) -> None:
    """Append ``/kaggle/input/<owner>/<mount>`` dirs naming the model or a checkpoint set."""
    model_norm = _norm(model_name)
    try:
        for owner in kaggle_input.iterdir():
            if not owner.is_dir():
                continue
            for mount in owner.iterdir():
                if not mount.is_dir():
                    continue
                mount_norm = _norm(mount.name)
                if model_norm in mount_norm or "checkpoint" in mount_norm:
                    roots.append(mount)
    except OSError as exc:
        logger.debug("Failed traversing /kaggle/input: %s", exc)


def _skip_subdir(curr_dir: Path, entry: Path, model_norm: str) -> bool:
    """Inside a generic 'checkpoints' root, do not traverse into unrelated model subdirs."""
    dir_norm = _norm(entry.name)
    return (
        curr_dir.name.lower() == "checkpoints"
        and dir_norm != model_norm
        and not dir_norm.startswith(model_norm)
    )


def _index_checkpoint_file(
    entry: Path, model_norm: str, discovered: dict[str, Path], epoch_ckpts: list[tuple[int, Path]]
) -> None:
    """Record ``entry`` as latest/best/progress and by epoch when it belongs to the model."""
    name_lower = entry.name.lower()
    # If file is directly inside checkpoints or mixed folder, ensure it belongs to this model
    parent_norm = _norm(entry.parent.name)
    entry_file_norm = name_lower.replace("_", "").replace("-", "")
    # Skip files whose parent dir and file name both fail to name this model
    if (
        parent_norm not in {model_norm, "checkpoints", "runs"}
        and model_norm not in parent_norm
        and model_norm not in entry_file_norm
    ):
        return

    if ("latest" in name_lower or "last" in name_lower) and "latest" not in discovered:
        discovered["latest"] = entry
    elif "best" in name_lower and "vault_" not in name_lower and "best" not in discovered:
        discovered["best"] = entry
    elif "progress" in name_lower and "progress" not in discovered:
        discovered["progress"] = entry
    elif "vault_" in name_lower:
        vault_key = name_lower.split("vault_")[-1].replace(".pth", "").replace(".pt", "")
        discovered[f"vault_{vault_key}"] = entry

    # Check for epoch patterns (e.g. model_epoch_015.pth)
    match = re.search(r"epoch_?(\d+)", name_lower)
    if match:
        epoch_ckpts.append((int(match.group(1)), entry))


class CheckpointRecoveryEngine:
    """Discovers and synchronizes model checkpoints across cloud and local filesystems."""

    def __init__(
        self,
        workspace_root: Path | None = None,
        project_root: Path | None = None,
        env: str = "local",
    ) -> None:
        self.workspace_root = workspace_root or get_workspace_root()
        self.project_root = project_root or get_project_root()
        self.env = env

    def find_candidate_roots(
        self,
        model_name: str,
        config: dict[str, Any] | None = None,
    ) -> list[Path]:
        """Compute all potential search roots containing checkpoints for the target model."""
        roots = self._local_roots(model_name, config or {})

        # Kaggle input mounts and working directory
        if self.env == "kaggle" or on_kaggle():
            self._add_kaggle_roots(roots, model_name)

        # Colab Google Drive mounted roots and working directory
        if self.env == "colab" or on_colab():
            self._add_colab_roots(roots, model_name)

        return unique_resolved(roots)

    def _local_roots(self, model_name: str, cfg: dict[str, Any]) -> list[Path]:
        """Existing local hub, checkpoint and scratch directories for ``model_name``."""
        roots: list[Path] = []
        hub_root = get_models_hub_root(self.project_root)

        # Local Hub & Checkpoints in LemGendaryModels
        hub_candidates = [
            (self.workspace_root / MODELS_FOLDER / model_name / "checkpoints").resolve(),
            (self.workspace_root / MODELS_FOLDER / model_name).resolve(),
            (hub_root / model_name / "checkpoints").resolve(),
            (hub_root / model_name).resolve(),
        ]
        export_root = cfg.get("paths", {}).get("export_root")
        if export_root:
            hub_candidates.append(
                (self.project_root / export_root / model_name / "checkpoints").resolve()
            )
        hub_candidates.extend(
            [
                (self.project_root / "checkpoints" / model_name).resolve(),
                (self.project_root / "checkpoints").resolve(),
                (self.project_root / "_local_checkpoints" / model_name).resolve(),
            ]
        )

        for hc in hub_candidates:
            if hc.exists() and hc not in roots:
                roots.append(hc)
        return roots

    def _add_colab_roots(self, roots: list[Path], model_name: str) -> None:
        """Add Colab Google Drive mounted directories for ``model_name``."""
        colab = colab_paths()
        colab_working = Path(colab.hub_root) / model_name / "checkpoints"
        if colab_working.exists():
            roots.append(colab_working)

        drive_base = Path("/content/drive/MyDrive/LemGendaryModels") / model_name / "checkpoints"
        if drive_base.exists():
            roots.append(drive_base)

        drive_direct = Path("/content/drive/MyDrive") / model_name
        if drive_direct.exists():
            roots.append(drive_direct)

    def _add_kaggle_roots(self, roots: list[Path], model_name: str) -> None:
        """Add the Kaggle working dir, matching input mounts and a KaggleHub download (first)."""
        kaggle = kaggle_paths()
        kaggle_working = Path(kaggle.hub_root) / model_name / "checkpoints"
        if kaggle_working.exists():
            roots.append(kaggle_working)

        kaggle_input = Path(kaggle.input_dir)
        if kaggle_input.exists():
            _append_kaggle_mounts(roots, kaggle_input, model_name)

        # Attempt kagglehub download probe with non-blocking timeout
        try:
            kh_mod = importlib.import_module("kagglehub")
        except ImportError as kh_imp_err:
            logger.debug(
                "kagglehub not installed; skipping remote checkpoint probe: %s", kh_imp_err
            )
        else:
            dl_path = _probe_kagglehub_checkpoints(kh_mod, model_name)
            if dl_path is not None:
                roots.insert(0, dl_path)

    def discover_checkpoints(
        self,
        candidate_roots: list[Path],
        model_name: str,
    ) -> dict[str, Path]:
        """Index available checkpoints for the target model across candidate roots."""
        if _is_fresh_start():
            logger.info("LEM_FRESH_START=1 set; skipping checkpoint discovery.")
            return {}
        discovered: dict[str, Path] = {}
        epoch_ckpts: list[tuple[int, Path]] = []

        model_norm = _norm(model_name)

        for root in candidate_roots:
            if not root.exists():
                continue

            # BFS search up to depth 4
            queue: list[tuple[Path, int]] = [(root, 0)]
            while queue:
                curr_dir, depth = queue.pop(0)
                if depth > 4:
                    continue
                try:
                    entries = list(curr_dir.iterdir())
                except OSError as list_err:
                    logger.debug(
                        "Skipping unreadable checkpoint search dir %s: %s", curr_dir, list_err
                    )
                    continue

                for entry in entries:
                    if entry.is_dir():
                        if not _skip_subdir(curr_dir, entry, model_norm):
                            queue.append((entry, depth + 1))
                    elif entry.is_file() and entry.suffix in {".pth", ".pt"}:
                        _index_checkpoint_file(entry, model_norm, discovered, epoch_ckpts)

        # Sort epoch checkpoints by descending epoch
        epoch_ckpts.sort(key=lambda x: x[0], reverse=True)
        if epoch_ckpts:
            discovered["latest_epoch"] = epoch_ckpts[0][1]

        return _apply_resume_filter(discovered)

    def sync_to_local_hub(
        self,
        source_root: Path,
        target_dir: Path,
        model_name: str,
    ) -> list[Path]:
        """Synchronize checkpoint files and metrics.csv from source into destination."""
        target_dir.mkdir(parents=True, exist_ok=True)
        synced: list[Path] = []

        if not source_root.exists():
            return synced

        _sync_metrics(source_root, target_dir, model_name, synced)

        # Ensure canonical subdirectories exist
        checkpoints_dir = (
            target_dir if target_dir.name == "checkpoints" else (target_dir / "checkpoints")
        )
        checkpoints_dir.mkdir(parents=True, exist_ok=True)

        dist_dir = target_dir / "dist" / "kaggle"

        _sync_pth_checkpoints(source_root, checkpoints_dir, model_name, synced)
        for state_cand in source_root.glob("**/curriculum_state.json"):
            if state_cand.is_file():
                dst_state = checkpoints_dir / "curriculum_state.json"
                try:
                    shutil.copy2(state_cand, dst_state)
                    synced.append(dst_state)
                except OSError as exc:
                    logger.warning("Failed syncing curriculum_state.json: %s", exc)
                break
        _sync_pt_binaries(source_root, (checkpoints_dir, dist_dir), model_name, synced)
        _sync_onnx_variations(source_root, dist_dir, synced)
        return synced


def _sync_metrics(source_root: Path, target_dir: Path, model_name: str, synced: list[Path]):
    """Copy ``metrics.csv`` (or ``<model>_metrics.csv``) to ``target_dir/metrics.csv``."""
    for candidate_csv in ["metrics.csv", f"{model_name}_metrics.csv"]:
        src_csv = source_root / candidate_csv
        if src_csv.exists():
            dst_csv = target_dir / "metrics.csv"
            try:
                shutil.copy2(src_csv, dst_csv)
                synced.append(dst_csv)
                logger.info("Synced metrics log: %s -> %s", src_csv, dst_csv)
            except OSError as exc:
                logger.warning("Failed syncing metrics.csv: %s", exc)


def _sync_pth_checkpoints(
    source_root: Path, checkpoints_dir: Path, model_name: str, synced: list[Path]
):
    """Copy .pth checkpoints strictly into ``checkpoints_dir`` under canonical names."""
    for pth in source_root.glob("**/*.pth"):
        if pth.is_file():
            # Enforce canonical checkpoint names
            if pth.name in ("best.pth", f"{model_name}_best.pth"):
                dst_pth = checkpoints_dir / "best.pth"
            elif pth.name in ("latest.pth", "last.pth", f"{model_name}_latest.pth"):
                dst_pth = checkpoints_dir / "latest.pth"
            else:
                dst_pth = checkpoints_dir / pth.name

            try:
                shutil.copy2(pth, dst_pth)
                synced.append(dst_pth)
                logger.info("Synced checkpoint: %s -> %s", pth.name, dst_pth)
            except OSError as exc:
                logger.warning("Failed syncing checkpoint %s: %s", pth, exc)


def _sync_pt_binaries(
    source_root: Path, dirs: tuple[Path, Path], model_name: str, synced: list[Path]
):
    """Copy .pt binaries into ``dist/kaggle/pytorch``; YOLO weights also into checkpoints.

    ``dirs`` is ``(checkpoints_dir, dist_dir)``.
    """
    checkpoints_dir, dist_dir = dirs
    for pt in source_root.glob("**/*.pt"):
        if pt.is_file():
            # If YOLO checkpoint, also ensure presence in checkpoints_dir
            if pt.name in ["best.pt", "last.pt", f"{model_name}.pt"]:
                ckpt_pt = checkpoints_dir / pt.name
                try:
                    shutil.copy2(pt, ckpt_pt)
                    synced.append(ckpt_pt)
                except OSError as copy_err:
                    logger.warning("Failed mirroring %s into %s: %s", pt, ckpt_pt, copy_err)
            pytorch_dir = dist_dir / "pytorch"
            pytorch_dir.mkdir(parents=True, exist_ok=True)
            dst_pt = pytorch_dir / pt.name
            try:
                shutil.copy2(pt, dst_pt)
                synced.append(dst_pt)
                logger.info("Synced PyTorch binary: %s -> %s", pt.name, dst_pt)
            except OSError as exc:
                logger.warning("Failed syncing PyTorch binary %s: %s", pt, exc)


def _sync_onnx_variations(source_root: Path, dist_dir: Path, synced: list[Path]):
    """Copy ONNX files into ``dist/kaggle/onnx_fp32`` (``_FP32`` names) or ``onnx_fp16``."""
    for onnx_file in source_root.glob("**/*.onnx*"):
        if onnx_file.is_file():
            if "_FP32" in onnx_file.name:
                var_dir = dist_dir / "onnx_fp32"
            else:
                var_dir = dist_dir / "onnx_fp16"
            var_dir.mkdir(parents=True, exist_ok=True)
            dst_onnx = var_dir / onnx_file.name
            try:
                shutil.copy2(onnx_file, dst_onnx)
                synced.append(dst_onnx)
                logger.info("Synced ONNX variation: %s -> %s", onnx_file.name, dst_onnx)
            except OSError as exc:
                logger.warning("Failed syncing ONNX variation %s: %s", onnx_file, exc)
