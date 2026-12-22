"""Auto-unpack obfuscated .data directory shards onto fast local NVMe storage."""

from __future__ import annotations

import json
import logging
import tarfile
from pathlib import Path

logger = logging.getLogger("lemtrain.data.directory_shards")

MARKER_FILENAME = "directory_shards_manifest.json"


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
    total = 0
    for shard_name in shards:
        shard_path = dataset_dir / shard_name
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing directory shard: {shard_path}")
        total += _safe_extract(shard_path, target_root)

    done_flag.write_text(f"unpacked={total}\n", encoding="utf-8")
    logger.info("Unpacked %d files from %d .data shards into %s", total, len(shards), target_root)
    return target_root
