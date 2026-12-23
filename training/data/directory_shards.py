"""Auto-unpack obfuscated .data directory shards onto fast local NVMe storage."""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path, PurePosixPath

logger = logging.getLogger("lemtrain.data.directory_shards")

MARKER_FILENAME = "directory_shards_manifest.json"
_COPY_BUFFER_BYTES = 1024 * 1024


def _format_bar(current: int, total: int, width: int = 24) -> str:
    safe_total = max(1, total)
    ratio = min(1.0, max(0.0, current / safe_total))
    filled = round(ratio * width)
    return f"[{'#' * filled}{'-' * (width - filled)}] {ratio * 100.0:5.1f}% ({current}/{total})"


def _validate_member_path(member_name: str, tar_name: str) -> PurePosixPath:
    rel = PurePosixPath(member_name)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Unsafe archive member {member_name} in {tar_name}")
    return rel


def _extract_shard_python(tar_path: Path, dest_dir: Path) -> int:
    """Stream-extract a tar shard in a single sequential pass without random seeks."""
    seen_dirs: set[Path] = {dest_dir}
    count = 0
    with tarfile.open(tar_path, mode="r|*") as tar:
        for member in tar:
            rel = _validate_member_path(member.name, tar_path.name)
            dest = dest_dir.joinpath(*rel.parts)
            if member.isdir():
                if dest not in seen_dirs:
                    dest.mkdir(parents=True, exist_ok=True)
                    seen_dirs.add(dest)
            elif member.isfile():
                parent = dest.parent
                if parent not in seen_dirs:
                    parent.mkdir(parents=True, exist_ok=True)
                    seen_dirs.add(parent)
                src = tar.extractfile(member)
                if src is not None:
                    with src, dest.open("wb") as out:
                        shutil.copyfileobj(src, out, length=_COPY_BUFFER_BYTES)
                    count += 1
    return count


def _extract_shard_native(tar_bin: str, tar_path: Path, dest_dir: Path) -> None:
    """Extract a tar shard using native GNU/BSD tar for maximum sequential throughput."""
    proc = subprocess.run(
        [tar_bin, "-xf", str(tar_path), "-C", str(dest_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Native tar extraction failed for {tar_path.name} "
            f"(exit {proc.returncode}): {proc.stderr.strip()}"
        )


def _safe_extract(tar_path: Path, dest_dir: Path, tar_bin: str | None = None) -> int:
    if tar_bin is not None:
        _extract_shard_native(tar_bin, tar_path, dest_dir)
        return 0
    return _extract_shard_python(tar_path, dest_dir)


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
    tar_bin = shutil.which("tar") if os.name != "nt" else None
    max_workers = min(max(1, len(shards)), max(2, min(4, os.cpu_count() or 2)))
    backend = "native tar" if tar_bin else "streaming python"
    print(
        f"[EXTRACTING] Unpacking {len(shards)} .data shard(s) "
        f"({expected_files} files) to {target_root} "
        f"({backend}, {max_workers} worker(s))...",
        flush=True,
    )
    t_start = time.monotonic()

    shard_paths: list[tuple[str, Path]] = []
    for shard_name in shards:
        shard_path = dataset_dir / shard_name
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing directory shard: {shard_path}")
        shard_paths.append((shard_name, shard_path))

    total_files = 0
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_to_name = {
            pool.submit(_safe_extract, shard_path, target_root, tar_bin): shard_name
            for shard_name, shard_path in shard_paths
        }
        for future in concurrent.futures.as_completed(future_to_name):
            shard_name = future_to_name[future]
            total_files += future.result()
            completed += 1
            progress_bar = _format_bar(completed, len(shards))
            print(f"[EXTRACTING] {progress_bar} | {shard_name}", flush=True)

    reported_files = total_files if total_files > 0 else expected_files
    done_flag.write_text(f"unpacked={reported_files}\n", encoding="utf-8")
    elapsed = time.monotonic() - t_start
    print(
        f"[EXTRACTING] Unpacked {reported_files} files from {len(shards)} .data shard(s) "
        f"in {elapsed:.1f}s.",
        flush=True,
    )
    logger.info(
        "Unpacked %d files from %d .data shards into %s in %.1fs",
        reported_files,
        len(shards),
        target_root,
        elapsed,
    )
    return target_root
