"""Atomic checkpoint save, load, and disk headroom auditing."""

import logging
import os
import pickle
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger("lemtrain.checkpoint.manager")

# Failure modes of torch.load / safe_load_checkpoint on a missing, empty, corrupt, truncated or
# incompatible checkpoint (I/O, zip-archive, unpickling, missing classes, non-dict payloads).
CHECKPOINT_LOAD_ERRORS: tuple[type[BaseException], ...] = (
    OSError,
    RuntimeError,
    ValueError,
    EOFError,
    pickle.UnpicklingError,
    AttributeError,
    ImportError,
)
# Failure modes of torch.save (I/O, serialization of unpicklable objects, torch storage errors).
CHECKPOINT_SAVE_ERRORS: tuple[type[BaseException], ...] = (
    OSError,
    RuntimeError,
    pickle.PicklingError,
    TypeError,
    AttributeError,
)


class CheckpointSaveError(RuntimeError):
    """Raised when an atomic checkpoint save cannot be completed."""


class CheckpointPayloadTypeError(TypeError, ValueError):
    """Raised when a checkpoint deserializes to something other than a dict.

    Subclasses ValueError as well so existing handlers of malformed checkpoints keep catching it.
    """


class CheckpointMigrationError(RuntimeError):
    """Raised when an older or incompatible checkpoint cannot be safely migrated."""


CHECKPOINT_FORMAT_VERSION = 2
"""Current authoritative checkpoint payload format version."""


def audit_disk_space(target_dir: Path, min_free_gb: float = 5.0) -> float:
    """Audit available disk space in GB, triggering emergency pruning of .tmp files if critical."""
    try:
        _, _, free_bytes = shutil.disk_usage(str(target_dir))
        free_gb = free_bytes / (1024**3)
    except OSError as exc:
        logger.warning("Failed querying disk usage for %s: %s", target_dir, exc)
        return 999.0

    if free_gb < 1.0:
        logger.warning(
            "Low disk space on %s: %.2f GB available. Pruning stale temporary files...",
            target_dir,
            free_gb,
        )
        try:
            for item in target_dir.iterdir():
                if item.is_file() and (item.suffix == ".tmp" or "_progress.pth" in item.name):
                    try:
                        item.unlink()
                        logger.info("Pruned stale temporary file: %s", item.name)
                    except OSError as unlink_err:
                        logger.debug("Could not remove %s: %s", item, unlink_err)
            _, _, free_bytes = shutil.disk_usage(str(target_dir))
            free_gb = free_bytes / (1024**3)
        except OSError as list_err:
            logger.debug("Could not list %s for pruning: %s", target_dir, list_err)

    if free_gb < 0.2:
        raise CheckpointSaveError(
            f"Disk critically full on {target_dir} ({free_gb:.2f} GB remaining). Save aborted to "
            "preserve filesystem."
        )

    if free_gb < min_free_gb:
        logger.warning(
            "Disk space warning on %s: %.2f GB remaining (< %.1f GB threshold).",
            target_dir,
            free_gb,
            min_free_gb,
        )

    return free_gb


def _resilient_replace(
    src: Path, dst: Path, max_retries: int = 8, initial_delay: float = 0.1
) -> None:
    """Atomically replace dst with src, retrying with exponential backoff.

    Retries cover transient Windows file lock errors (WinError 5 / 32).
    """
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            os.replace(str(src), str(dst))
            return
        except (PermissionError, OSError) as exc:
            last_err = exc
            is_win_lock = sys.platform == "win32" and (
                isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in (5, 32)
            )
            if not is_win_lock or attempt == max_retries - 1:
                raise
            delay = initial_delay * (1.5**attempt)
            time.sleep(delay)
            # If multiple retries failed and destination exists, attempt unlinking dst before final
            # attempts
            if attempt >= 3 and dst.exists():
                try:
                    dst.unlink()
                except OSError as unlink_err:
                    logger.debug(
                        "Could not unlink locked destination %s before retry: %s", dst, unlink_err
                    )
    if last_err:
        raise last_err


def safe_atomic_save(payload: Any, path: Path | str, min_free_gb: float = 5.0) -> bool:
    """Save an object to disk atomically via a temporary file with disk headroom checking."""
    raw_path = Path(path)
    if raw_path.is_symlink():
        raw_path.unlink()
    target_path = raw_path.resolve()
    parent_dir = target_path.parent
    parent_dir.mkdir(parents=True, exist_ok=True)

    try:
        free_gb = audit_disk_space(parent_dir, min_free_gb=min_free_gb)
    except CheckpointSaveError as exc:
        logger.critical("Disk check failed during checkpoint save: %s", exc)
        return False

    if (
        free_gb < min_free_gb
        and target_path.exists()
        and target_path.name in ("latest.pth", "progress.pth")
    ):
        try:
            target_path.unlink()
            logger.info(
                "Unlinked previous %s before save to reclaim disk headroom (%.2f GB free).",
                target_path.name,
                free_gb,
            )
        except OSError as unlink_err:
            logger.debug("Could not unlink %s before low-disk save: %s", target_path, unlink_err)

    tmp_path = target_path.with_name(f"{target_path.name}.tmp")

    if isinstance(payload, dict) and "checkpoint_format_version" not in payload:
        payload["checkpoint_format_version"] = CHECKPOINT_FORMAT_VERSION

    try:
        torch.save(payload, str(tmp_path))
        _resilient_replace(tmp_path, target_path)
        logger.info("Saved atomic checkpoint to %s", target_path)
        return True
    except CHECKPOINT_SAVE_ERRORS as exc:
        logger.error("Failed saving atomic checkpoint to %s: %s", target_path, exc)
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError as unlink_err:
                logger.debug("Failed cleaning up tmp checkpoint %s: %s", tmp_path, unlink_err)
        return False


def safe_load_checkpoint(path: Path | str, map_location: Any = "cpu") -> dict[str, Any]:
    """Safely load a PyTorch checkpoint file."""
    ckpt_path = Path(path).resolve()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint file does not exist: {ckpt_path}")

    if ckpt_path.stat().st_size == 0:
        raise ValueError(f"Checkpoint file is empty (0 bytes): {ckpt_path}")

    try:
        # Load with weights_only=False for complete state recovery
        payload = torch.load(str(ckpt_path), map_location=map_location, weights_only=False)
    except TypeError:
        # Compatibility with older torch versions lacking weights_only kwarg
        payload = torch.load(str(ckpt_path), map_location=map_location)

    if not isinstance(payload, dict):
        raise CheckpointPayloadTypeError(
            f"Expected dict payload from checkpoint {ckpt_path}, got {type(payload).__name__}"
        )

    # Backwards-compatibility and explicit migration handling
    version = payload.get("checkpoint_format_version", 1)
    if not isinstance(version, (int, float)):
        raise CheckpointMigrationError(
            f"Checkpoint {ckpt_path.name} contains invalid format version: {version!r}"
        )
    if version > CHECKPOINT_FORMAT_VERSION:
        raise CheckpointMigrationError(
            f"Checkpoint {ckpt_path.name} requires format version {version}, but this version "
            f"of the suite only supports up to {CHECKPOINT_FORMAT_VERSION}. Please upgrade."
        )

    # Legacy migration: normalize model weights key if only legacy keys are present
    if "model_state_dict" not in payload and "model_state" not in payload:
        if "state_dict" in payload and isinstance(payload["state_dict"], dict):
            payload["model_state_dict"] = payload["state_dict"]
        elif "model" in payload and isinstance(payload["model"], dict):
            payload["model_state_dict"] = payload["model"]

    return payload
