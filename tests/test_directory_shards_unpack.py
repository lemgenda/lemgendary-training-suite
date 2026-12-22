"""Unit tests for training-side .data directory shard auto-unpacking."""

from __future__ import annotations

import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from training.data.directory_shards import (
    MARKER_FILENAME,
    ensure_unpacked_directory_dataset,
)


class TestDirectoryShardAutoUnpack(unittest.TestCase):
    """Verify pass-through for loose directories and idempotent NVMe extraction."""

    def test_passthrough_when_no_manifest(self) -> None:
        """Standard loose directory datasets are returned unchanged."""
        with tempfile.TemporaryDirectory() as tmp:
            loose = Path(tmp) / "LemGendizedYoloV8n"
            loose.mkdir()
            self.assertEqual(ensure_unpacked_directory_dataset(loose), loose)

    def test_unpacks_shards_once_and_caches(self) -> None:
        """Packed .data shards unpack to scratch_root and reuse cached extraction."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = root / "bundle"
            bundle.mkdir()
            src_file = root / "sample.txt"
            src_file.write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
            with tarfile.open(bundle / "shard_0000.data", "w") as tar:
                tar.add(src_file, arcname="labels/train/sample.txt")
            (bundle / MARKER_FILENAME).write_text(
                json.dumps({"directory_shards": True, "shards": ["shard_0000.data"]}),
                encoding="utf-8",
            )
            scratch = root / "nvme_cache"
            resolved = ensure_unpacked_directory_dataset(bundle, scratch_root=scratch)
            self.assertEqual(resolved, scratch)
            self.assertEqual(
                (scratch / "labels" / "train" / "sample.txt").read_text(encoding="utf-8"),
                "0 0.5 0.5 0.1 0.1\n",
            )
            # Second call hits .unpacked_ok cache
            self.assertEqual(
                ensure_unpacked_directory_dataset(bundle, scratch_root=scratch), scratch
            )


if __name__ == "__main__":
    unittest.main()
