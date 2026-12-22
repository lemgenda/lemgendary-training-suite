"""Tests for intra-epoch YOLO progress.pth checkpointing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from training.governance.yolo_callbacks import make_progress_checkpoint_hook


class TestYoloProgressCheckpoint(unittest.TestCase):
    """Verify rank-0 atomic intra-epoch progress.pth saving and DDP rank skipping."""

    def test_saves_progress_on_rank_zero_and_skips_nonzero_rank(self) -> None:
        """Rank 0 writes progress.pth after interval; rank 1 is a no-op."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub_dir = root / "hub_ckpts"
            last_pt = root / "last.pt"

            def _save_model() -> None:
                last_pt.write_bytes(b"yolo-progress-weights")

            hook = make_progress_checkpoint_hook(hub_dir, interval_sec=0.0)

            rank1_trainer = SimpleNamespace(
                rank=1, epoch=2, last=last_pt, save_model=_save_model
            )
            hook(rank1_trainer)
            self.assertFalse((hub_dir / "progress.pth").exists())

            rank0_trainer = SimpleNamespace(
                rank=0, epoch=2, last=last_pt, save_model=_save_model
            )
            hook(rank0_trainer)
            dst = hub_dir / "progress.pth"
            self.assertTrue(dst.is_file())
            self.assertEqual(dst.read_bytes(), b"yolo-progress-weights")
            self.assertFalse((hub_dir / "progress.pth.tmp").exists())


if __name__ == "__main__":
    unittest.main()
