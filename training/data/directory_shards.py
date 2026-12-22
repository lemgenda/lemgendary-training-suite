"""Auto-unpack obfuscated .data directory shards onto fast local NVMe storage."""

from __future__ import annotations

import json
import logging
import tarfile
import time
from pathlib import Path

logger = logging.getLogger("lemtrain.data.directory_shards")

MARKER_FILENAME = "directory_shards_manifest.json"


def _format_bar(current: int, total: int, width: int = 24) -> str:
    safe_total = max(1, total)
    ratio = min(1.0, max(0.0, current / safe_total))
    filled = round(ratio * width)
    return f"[{'#' * filled}{'-' * (width - filled)}] {ratio * 100.0:5.1f}% ({current}/{total})"


def _safe_extract(tar_path: Path, dest_dir: Path) -> int:
    resolved_root = dest_dir.resolve()
    count = 0
    with tarfile.open(tar_path, mode="r") as tar:
        for member in tar.getmembers():
            dest = (dest_dir / member.name).resolve()
            if not dest.is_relative_to(resolved_root):
                raise ValueError(f"Unsafe archive member {member.name} in {tar_path.name}")
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                dest.parent.mkdir(parents=True, exist_ok=True)
                src = tar.extractfile(member)
                if src is not None:
                    dest.write_bytes(src.read())
                    count += 1
    return count


def ensure_unpacked_directory_dataset(
    dataset_dir: Path,
    scratch_root: Path | None = None,
) -> Path:
    """If ``dataset_dir`` is a ``.data`` shard bundle, unpack it to local NVMe and return it."""
    marker = dataset_dir / MARKER_FILENAME
    if not marker.is_file():
        return dataset_dir

    manifest = json.loads(marker.read_text(encoding="utf-8"))
    if manifest.get("directory_shards") is not True:
        return dataset_dir

    target_root = scratch_root or (Path("/kaggle/temp/yolo_unpacked") / dataset_dir.name)
    done_flag = target_root / ".unpacked_ok"
    if done_flag.is_file():
        return target_root

    target_root.mkdir(parents=True, exist_ok=True)
    shards = list(manifest.get("shards") or [])
    expected_files = int(manifest.get("file_count") or 0)
    print(
        f"[EXTRACTING] Unpacking {len(shards)} .data shard(s) "
        f"({expected_files} files) to {target_root}...",
        flush=True,
    )
    t_start = time.monotonic()
    total = 0
    for idx, shard_name in enumerate(shards, start=1):
        shard_path = dataset_dir / shard_name
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing directory shard: {shard_path}")
        total += _safe_extract(shard_path, target_root)
        progress_bar = _format_bar(
            total if expected_files else idx,
            expected_files if expected_files else len(shards),
        )
        print(f"[EXTRACTING] {progress_bar} | {shard_name}", flush=True)

    done_flag.write_text(f"unpacked={total}\n", encoding="utf-8")
    elapsed = time.monotonic() - t_start
    print(
        f"[EXTRACTING] Unpacked {total} files from {len(shards)} .data shard(s) in {elapsed:.1f}s.",
        flush=True,
    )
    logger.info("Unpacked %d files from %d .data shards into %s", total, len(shards), target_root)
    return target_root
