"""Merge a downloaded Kaggle model variation into a local hub folder without losing local work.

A pull never downloads into the hub folder itself: kagglehub refuses a non-empty
``output_dir`` and, with ``force_download``, empties it first. The caller downloads into a
fresh temporary folder and this module merges the files into the hub folder one by one:

* a file missing locally is added;
* with ``force`` the pulled files replace their local copies (only those files; nothing else
  in the folder is touched or deleted);
* otherwise a checkpoint replaces its local copy only when its stored epoch is newer
  (:func:`training.utils.model_payload.checkpoint_epoch`, never the file size), and any other
  pulled file replaces its local copy only when the pulled checkpoints are newer than the
  local ones. A payload without checkpoints (``.pt`` / ONNX exports) keeps existing local
  files unless forced.
"""

from __future__ import annotations

import importlib
import logging
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from training.cloud.sync_manifest import payload_hashes
from training.cloud.variations import CHECKPOINT_SUFFIX
from training.telemetry.csv_merge import merge_epoch_csv_files

_EPOCH_CSV_NAMES = frozenset({"metrics.csv", "history.csv"})

logger = logging.getLogger("lemtrain.cloud.model_pull")

EpochReader = Callable[[Path], "int | None"]
PathFilter = Callable[[Path], bool]


@dataclass
class MergeReport:
    """Relative paths written into the hub folder, local files kept, and checksums."""

    written: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)
    checksums: dict[str, str] = field(default_factory=dict)
    checksum_verified: bool = False


def _read_checkpoint_epoch(path: Path) -> int | None:
    """Epoch stored in ``path``; the torch-backed reader loads only when first needed."""
    payload = importlib.import_module("training.utils.model_payload")
    return payload.checkpoint_epoch(path)


def _accept_all(_relative: Path) -> bool:
    return True


def _relative_files(root: Path, keep: PathFilter) -> list[Path]:
    files = (
        p.relative_to(root)
        for p in root.rglob("*")
        if p.is_file() and ".complete" not in p.relative_to(root).parts
    )
    return sorted(rel for rel in files if keep(rel))


def _place(src: Path, dst: Path) -> None:
    """Move ``src`` onto ``dst`` (copy when they are on different volumes)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(src, dst)
    except OSError as exc:
        logger.debug("Cannot move %s onto %s (%s); copying instead", src, dst, exc)
        shutil.copy2(src, dst)


def _memoized(reader: EpochReader) -> EpochReader:
    """``reader`` that reads each checkpoint's epoch at most once."""
    epochs: dict[Path, int | None] = {}

    def read(path: Path) -> int | None:
        if path not in epochs:
            epochs[path] = reader(path)
        return epochs[path]

    return read


def _newest(epochs: list[int | None]) -> int | None:
    known = [e for e in epochs if e is not None]
    return max(known) if known else None


def _verify_expected_checksums(
    actual_hashes: dict[str, str], expected_checksums: dict[str, str]
) -> None:
    for rel_posix, exp_hash in expected_checksums.items():
        got_hash = actual_hashes.get(rel_posix)
        if got_hash != exp_hash:
            raise ValueError(
                f"Integrity check failed for pulled file '{rel_posix}': "
                f"expected sha256 {exp_hash}, got {got_hash}"
            )


def _is_newer(remote: int | None, local: int | None) -> bool:
    return remote is not None and (local is None or remote > local)


@dataclass(frozen=True)
class _MergePolicy:
    """Epoch comparison and overwrite rules for a payload merge."""

    force: bool
    payload_newer: bool
    max_cap: int | None
    epochs: EpochReader


def _merge_single_file(src: Path, dst: Path, policy: _MergePolicy) -> bool:
    """Merge or place one downloaded file into ``dst``; return ``True`` if written."""
    if src.name in _EPOCH_CSV_NAMES and dst.exists():
        return merge_epoch_csv_files(
            dst,
            src,
            prefer_last=(policy.force or policy.payload_newer),
            max_epoch=policy.max_cap,
        )
    if dst.exists() and not policy.force:
        wins = (
            _is_newer(policy.epochs(src), policy.epochs(dst))
            if src.suffix == CHECKPOINT_SUFFIX
            else policy.payload_newer
        )
        if not wins:
            return False
    _place(src, dst)
    return True


def _csv_max_epoch(remote: int | None, local: int | None, force: bool) -> int | None:
    """Upper epoch cap for CSV merges (+1 for 0-indexed Ultralytics checkpoints)."""
    cap = remote if force else _newest([remote, local])
    return (cap + 1) if cap is not None else None


def merge_downloaded_payload(
    download_dir: Path,
    dest_dir: Path,
    *,
    force: bool,
    keep: PathFilter | None = None,
    **options: Any,
) -> MergeReport:
    """Merge the files of ``download_dir`` that ``keep`` accepts (default all) into ``dest_dir``."""
    epochs = _memoized(options.get("epoch_of", _read_checkpoint_epoch))
    files = _relative_files(download_dir, keep or _accept_all)
    checkpoints = [rel for rel in files if rel.suffix == CHECKPOINT_SUFFIX]
    remote_newest = _newest([epochs(download_dir / rel) for rel in checkpoints])
    local_newest = _newest(
        [epochs(dest_dir / rel) for rel in checkpoints if (dest_dir / rel).is_file()]
    )
    policy = _MergePolicy(
        force=force,
        payload_newer=_is_newer(remote_newest, local_newest),
        max_cap=_csv_max_epoch(remote_newest, local_newest, force),
        epochs=epochs,
    )

    actual_hashes = payload_hashes(download_dir)
    if options.get("expected_checksums"):
        _verify_expected_checksums(actual_hashes, options["expected_checksums"])

    report = MergeReport(checksums=actual_hashes, checksum_verified=True)
    for rel in files:
        wrote = _merge_single_file(download_dir / rel, dest_dir / rel, policy)
        (report.written if wrote else report.kept).append(rel.as_posix())
    logger.info(
        "Merged pull into %s: %d written, %d local kept",
        dest_dir,
        len(report.written),
        len(report.kept),
    )
    return report
