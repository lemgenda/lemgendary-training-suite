"""Unit, BC overfit, GRU masking, and ONNX parity tests for ShooterAgentGRU."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

try:
    import onnxruntime as ort
except ImportError:
    ort = None

from models.shooter_agent import ShooterAgentConfig, ShooterAgentGRU, ShooterAgentOnnxWrapper


class TestShooterAgentGRU(unittest.TestCase):
    """Verify ShooterAgentGRU shapes, episode masking, BC learning, and ONNX parity."""

    def setUp(self) -> None:
        torch.manual_seed(42)
        self.cfg = ShooterAgentConfig()
        self.model = ShooterAgentGRU(self.cfg)

    def test_forward_shapes_and_finite(self) -> None:
        """All policy, value, and hidden-state tensors have expected shapes and finite values."""
        ego = torch.randn(2, 8, self.cfg.ego_dim)
        entities = torch.randn(2, 8, self.cfg.max_entities, self.cfg.entity_dim)
        out = self.model(ego, entities)
        self.assertEqual(tuple(out["move_logits"].shape), (2, 8, self.cfg.num_move_actions))
        self.assertEqual(tuple(out["aim_xy"].shape), (2, 8, 2))
        self.assertEqual(tuple(out["fire_logit"].shape), (2, 8))
        self.assertEqual(tuple(out["dash_logit"].shape), (2, 8))
        self.assertEqual(tuple(out["value"].shape), (2, 8))
        self.assertEqual(tuple(out["h_out"].shape), (1, 2, self.cfg.hidden_dim))
        for tensor in out.values():
            self.assertTrue(torch.isfinite(tensor).all())

    def test_gru_episode_boundary_masking(self) -> None:
        """Setting done=1 at step t must zero h_in so prior history cannot leak."""
        ego = torch.randn(1, 2, self.cfg.ego_dim)
        entities = torch.randn(1, 2, self.cfg.max_entities, self.cfg.entity_dim)
        done = torch.tensor([[0.0, 1.0]])
        h_nonzero = torch.ones(1, 1, self.cfg.hidden_dim) * 5.0
        h_zero = torch.zeros(1, 1, self.cfg.hidden_dim)

        out_masked = self.model(ego, entities, h_in=h_nonzero, done=done)
        out_fresh = self.model(ego[:, 1:2, :], entities[:, 1:2, :, :], h_in=h_zero)
        self.assertTrue(
            torch.allclose(
                out_masked["move_logits"][:, 1, :],
                out_fresh["move_logits"][:, 0, :],
                atol=1e-5,
            )
        )

    def test_bc_micro_batch_overfit(self) -> None:
        """Model should overfit a small BC batch quickly (loss < 0.1)."""
        ego = torch.randn(4, 6, self.cfg.ego_dim)
        entities = torch.randn(4, 6, self.cfg.max_entities, self.cfg.entity_dim)
        target_move = torch.randint(0, self.cfg.num_move_actions, (4, 6))
        target_aim = F.normalize(torch.randn(4, 6, 2), dim=-1)
        opt = torch.optim.AdamW(self.model.parameters(), lr=3e-3)

        loss_val = 99.0
        for _ in range(40):
            opt.zero_grad()
            out = self.model(ego, entities)
            loss = F.cross_entropy(
                out["move_logits"].reshape(-1, self.cfg.num_move_actions),
                target_move.reshape(-1),
            ) + F.mse_loss(out["aim_xy"], target_aim)
            loss.backward()
            opt.step()
            loss_val = float(loss.item())
        self.assertLess(loss_val, 0.1)

    def test_onnx_export_and_parity(self) -> None:
        """Exported single-step ONNX model matches PyTorch outputs within 1e-4."""
        self.model.eval()
        wrapper = ShooterAgentOnnxWrapper(self.model).eval()
        ego = torch.randn(1, self.cfg.ego_dim)
        entities = torch.randn(1, self.cfg.max_entities, self.cfg.entity_dim)
        h_in = torch.zeros(1, 1, self.cfg.hidden_dim)

        with torch.no_grad():
            pt_outs = wrapper(ego, entities, h_in)

        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = Path(tmpdir) / "shooter_agent_gru.onnx"
            torch.onnx.export(
                wrapper,
                (ego, entities, h_in),
                str(onnx_path),
                input_names=["ego", "entities", "h_in"],
                output_names=[
                    "move_logits",
                    "aim_xy",
                    "fire_logit",
                    "dash_logit",
                    "value",
                    "h_out",
                ],
                opset_version=18,
            )
            self.assertTrue(onnx_path.is_file())
            if ort is None:
                return
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            start_ts = time.perf_counter()
            ort_outs = sess.run(
                None,
                {"ego": ego.numpy(), "entities": entities.numpy(), "h_in": h_in.numpy()},
            )
            self.assertLess((time.perf_counter() - start_ts) * 1000.0, 50.0)
            for pt_t, ort_a in zip(pt_outs, ort_outs, strict=True):
                self.assertLess(float((pt_t - torch.from_numpy(ort_a)).abs().max().item()), 1e-4)


if __name__ == "__main__":
    unittest.main()
