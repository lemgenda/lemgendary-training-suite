"""Unit, BC overfit, GRU masking, action-masking, and ONNX parity tests for ShooterAgentGRU."""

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

from models.shooter_agent import (
    ShooterAgentConfig,
    ShooterAgentGRU,
    ShooterAgentOnnxWrapper,
    compute_action_masks,
)


class TestShooterAgentGRU(unittest.TestCase):
    """Verify ShooterAgentGRU shapes, episode masking, action masks, and ONNX parity."""

    def setUp(self) -> None:
        torch.manual_seed(42)
        self.cfg = ShooterAgentConfig()
        self.model = ShooterAgentGRU(self.cfg)

    def test_forward_shapes_and_finite(self) -> None:
        """All policy, value, and hidden-state tensors have expected shapes and finite values."""
        ego = torch.randn(2, 8, self.cfg.ego_dim)
        entities = torch.randn(2, 8, self.cfg.max_entities, self.cfg.entity_dim)
        status = torch.rand(2, 8, self.cfg.status_dim)
        role_id = torch.zeros(2, 8, dtype=torch.long)
        out = self.model(ego, entities, status=status, role_id=role_id)
        self.assertEqual(tuple(out["move_logits"].shape), (2, 8, self.cfg.num_move_actions))
        self.assertEqual(tuple(out["aim_xy"].shape), (2, 8, 2))
        self.assertEqual(tuple(out["fire_logit"].shape), (2, 8))
        self.assertEqual(tuple(out["dash_logit"].shape), (2, 8))
        self.assertEqual(tuple(out["ion_logit"].shape), (2, 8))
        self.assertEqual(tuple(out["beam_logit"].shape), (2, 8))
        self.assertEqual(tuple(out["value"].shape), (2, 8))
        self.assertEqual(tuple(out["h_out"].shape), (1, 2, self.cfg.hidden_dim))
        for tensor in out.values():
            self.assertTrue(torch.isfinite(tensor).all())

    def test_action_masks(self) -> None:
        """Availability masks reflect gun/ammo/cooldown, shieldReady, ionReady, beamReady."""
        ego = torch.zeros(1, 16)
        status = torch.zeros(1, 21)
        m0 = compute_action_masks(ego, status)
        self.assertFalse(bool(m0["fire"].item()))
        self.assertFalse(bool(m0["dash"].item()))
        self.assertFalse(bool(m0["ion"].item()))
        self.assertFalse(bool(m0["beam"].item()))

        ego[0, 11] = 0.5  # ammo
        status[0, 6] = 1.0  # gun
        status[0, 0] = 1.0  # shieldReady
        status[0, 2] = 1.0  # ionReady
        status[0, 7] = 1.0  # beamReady
        m1 = compute_action_masks(ego, status)
        self.assertTrue(bool(m1["fire"].item()))
        self.assertTrue(bool(m1["dash"].item()))
        self.assertTrue(bool(m1["ion"].item()))
        self.assertTrue(bool(m1["beam"].item()))

    def test_gru_episode_boundary_masking(self) -> None:
        """Setting done=1 at step t must zero h_in so prior history cannot leak."""
        ego = torch.randn(1, 2, self.cfg.ego_dim)
        entities = torch.randn(1, 2, self.cfg.max_entities, self.cfg.entity_dim)
        status = torch.rand(1, 2, self.cfg.status_dim)
        done = torch.tensor([[0.0, 1.0]])
        h_nonzero = torch.ones(1, 1, self.cfg.hidden_dim) * 5.0
        h_zero = torch.zeros(1, 1, self.cfg.hidden_dim)

        out_masked = self.model(ego, entities, h_in=h_nonzero, status=status, done=done)
        out_fresh = self.model(
            ego[:, 1:2, :], entities[:, 1:2, :, :], h_in=h_zero, status=status[:, 1:2, :]
        )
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
        status = torch.rand(4, 6, self.cfg.status_dim)
        target_move = torch.randint(0, self.cfg.num_move_actions, (4, 6))
        target_aim = F.normalize(torch.randn(4, 6, 2), dim=-1)
        opt = torch.optim.AdamW(self.model.parameters(), lr=3e-3)

        loss_val = 99.0
        for _ in range(40):
            opt.zero_grad()
            out = self.model(ego, entities, status=status)
            loss = F.cross_entropy(
                out["move_logits"].reshape(-1, self.cfg.num_move_actions),
                target_move.reshape(-1),
            ) + F.mse_loss(out["aim_xy"], target_aim)
            loss.backward()
            opt.step()
            loss_val = float(loss.item())
        self.assertLess(loss_val, 0.1)

    def test_onnx_export_and_multi_step_parity(self) -> None:
        """Exported v2 ONNX model matches PyTorch within 1e-4 across 16 recurrent steps."""
        self.model.eval()
        wrapper = ShooterAgentOnnxWrapper(self.model).eval()
        c = self.cfg
        dummy = (
            torch.randn(1, c.ego_dim),
            torch.randn(1, c.max_entities, c.entity_dim),
            torch.rand(1, c.status_dim),
            torch.tensor([1], dtype=torch.int64),
            torch.zeros(1, 1, c.hidden_dim),
        )
        dummy[1][:, 10:, :] = 0.0

        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = Path(tmpdir) / "shooter_agent_gru_v2.onnx"
            torch.onnx.export(
                wrapper,
                dummy,
                str(onnx_path),
                input_names=["ego", "entities", "status", "role_id", "h_in"],
                output_names=[
                    "move_logits",
                    "aim_xy",
                    "fire_logit",
                    "dash_logit",
                    "ion_logit",
                    "beam_logit",
                    "value",
                    "h_out",
                ],
                opset_version=18,
                external_data=False,
            )
            self.assertTrue(onnx_path.is_file())
            if ort is None:
                return
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            pt_h = dummy[4].clone()
            ort_h = dummy[4].numpy()
            for _ in range(16):
                inp = (
                    torch.randn(1, c.ego_dim),
                    torch.randn(1, c.max_entities, c.entity_dim),
                    torch.rand(1, c.status_dim),
                )
                inp[1][:, 12:, :] = 0.0
                with torch.no_grad():
                    pt_outs = wrapper(inp[0], inp[1], inp[2], dummy[3], pt_h)
                pt_h = pt_outs[-1]
                start_ts = time.perf_counter()
                ort_outs = sess.run(
                    None,
                    {
                        "ego": inp[0].numpy(),
                        "entities": inp[1].numpy(),
                        "status": inp[2].numpy(),
                        "role_id": dummy[3].numpy(),
                        "h_in": ort_h,
                    },
                )
                self.assertLess((time.perf_counter() - start_ts) * 1000.0, 50.0)
                ort_h = ort_outs[-1]
                for pt_t, ort_a in zip(pt_outs, ort_outs, strict=True):
                    self.assertLess(
                        float((pt_t - torch.from_numpy(ort_a)).abs().max().item()), 1e-4
                    )


if __name__ == "__main__":
    unittest.main()
