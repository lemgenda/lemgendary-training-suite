"""Unit tests for LemNet Admiral env parsing, Buyer/Commander models, PPO, and ONNX export."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from models.admiral_agent import (
    AdmiralBuyerConfig,
    AdmiralBuyerGRU,
    AdmiralCommanderConfig,
    AdmiralCommanderGRU,
    masked_logits,
)
from training.envs.admiral_gym_env import (
    BUYER_BASKET_DIM,
    BUYER_BUY_CHOICES,
    BUYER_STATE_DIM,
    COMMANDER_STATE_DIM,
    NUM_ATTACKS,
    NUM_STRATEGIES,
    TRACK_COLS,
    TRACK_ROWS,
    UNIT_COLS,
    UNIT_ROWS,
    format_commander_action,
    parse_admiral_response,
)
from training.rl.admiral_ppo import (
    AdmiralPPOConfig,
    compute_scalar_gae,
    export_admiral_onnx,
    ppo_update_buyer,
    ppo_update_commander,
)


class TestLemNetAdmiral(unittest.TestCase):
    """Contract, masking, PPO update, and ONNX export checks for LemNet Admiral."""

    def test_parse_buyer_and_commander_responses(self) -> None:
        """Verify strict parsing of buyer strategy/buy turns and commander turns."""
        b_resp = {
            "turn": "buyer",
            "buyer": {
                "state": [0.0] * BUYER_STATE_DIM,
                "basket": [0.0] * BUYER_BASKET_DIM,
                "track": [[0.0] * TRACK_COLS for _ in range(TRACK_ROWS)],
                "mask": [1] * NUM_STRATEGIES,
            },
            "rewards": {"buyer": 1.25, "commander": 0.0},
            "terminated": False,
            "truncated": False,
            "info": {"round": 1},
        }
        parsed_b = parse_admiral_response(b_resp)
        self.assertEqual(parsed_b["turn"], "buyer")
        buyer_obs = parsed_b["buyer"]
        assert isinstance(buyer_obs, dict)
        self.assertEqual(buyer_obs["is_strategy"].tolist(), [1.0])
        self.assertEqual(buyer_obs["mask"].shape, (NUM_STRATEGIES,))

        c_resp = {
            "turn": "commander",
            "commander": {
                "state": [0.0] * COMMANDER_STATE_DIM,
                "track": [[0.0] * TRACK_COLS for _ in range(TRACK_ROWS)],
                "units": [[0.0] * UNIT_COLS for _ in range(UNIT_ROWS)],
                "unit_mask": [1] + [0] * (UNIT_ROWS - 1),
                "attack_mask": [[1] + [0] * (NUM_ATTACKS - 1) for _ in range(UNIT_ROWS)],
            },
            "rewards": {"buyer": 0.0, "commander": 0.5},
            "terminated": False,
            "truncated": False,
            "info": {"round": 1},
        }
        parsed_c = parse_admiral_response(c_resp)
        cmd_obs = parsed_c["commander"]
        assert isinstance(cmd_obs, dict)
        self.assertEqual(cmd_obs["units"].shape, (UNIT_ROWS, UNIT_COLS))
        with self.assertRaises(ValueError):
            parse_admiral_response({"error": "bad choice"})

    def test_models_shapes_and_masks(self) -> None:
        """Verify Buyer/Commander forward shapes, finiteness, and attack masking."""
        torch.manual_seed(0)
        buyer = AdmiralBuyerGRU(AdmiralBuyerConfig())
        bo = buyer(
            torch.randn(2, 3, BUYER_STATE_DIM),
            torch.zeros(2, 3, BUYER_BASKET_DIM),
            torch.randn(2, 3, TRACK_ROWS, TRACK_COLS),
        )
        self.assertEqual(bo["strategy_logits"].shape, (2, 3, NUM_STRATEGIES))
        self.assertEqual(bo["buy_logits"].shape, (2, 3, BUYER_BUY_CHOICES))
        self.assertEqual(bo["value"].shape, (2, 3))
        self.assertEqual(bo["h_out"].shape, (1, 2, buyer.cfg.hidden_dim))

        cmd = AdmiralCommanderGRU(AdmiralCommanderConfig())
        um = torch.zeros(2, 3, UNIT_ROWS)
        um[:, :, 0] = 1.0
        co = cmd(
            torch.randn(2, 3, COMMANDER_STATE_DIM),
            torch.randn(2, 3, UNIT_ROWS, UNIT_COLS),
            um,
            torch.randn(2, 3, TRACK_ROWS, TRACK_COLS),
        )
        self.assertEqual(co["go_logit"].shape, (2, 3, UNIT_ROWS))
        self.assertEqual(co["xy"].shape, (2, 3, UNIT_ROWS, 2))
        self.assertEqual(co["hold_logit"].shape, (2, 3, UNIT_ROWS))
        self.assertEqual(co["attack_logits"].shape, (2, 3, UNIT_ROWS, NUM_ATTACKS))
        self.assertEqual(co["reserve_logit"].shape, (2, 3))
        self.assertTrue(torch.all(co["xy"].abs() <= 1.0))

        # Forbidden attacks get -1e9
        am = torch.zeros(NUM_ATTACKS)
        am[0] = 1.0
        ml = masked_logits(co["attack_logits"][0, 0, 0], am)
        self.assertLess(float(ml[1].item()), -1e8)

        formatted = format_commander_action(
            np.zeros(UNIT_ROWS),
            np.full((UNIT_ROWS, 2), 2.0),
            np.zeros(UNIT_ROWS),
            np.zeros(UNIT_ROWS),
            1,
        )
        self.assertEqual(len(formatted["units"]), UNIT_ROWS)
        self.assertEqual(formatted["units"][0]["x"], 1.0)
        self.assertEqual(formatted["reserve"], 1)

    def test_buyer_and_commander_ppo_smoke(self) -> None:
        """Verify PPO updates execute cleanly for both Buyer and Commander."""
        torch.manual_seed(1)
        cfg = AdmiralPPOConfig(ppo_epochs=1)
        adv, ret = compute_scalar_gae([0.0, 2.0], [0.5, 0.5], [False, True])
        buyer = AdmiralBuyerGRU()
        b_opt = torch.optim.Adam(buyer.parameters(), lr=1e-3)
        b_traj = {
            "state": [np.zeros(BUYER_STATE_DIM, dtype=np.float32)] * 2,
            "basket": [np.zeros(BUYER_BASKET_DIM, dtype=np.float32)] * 2,
            "track": [np.zeros((TRACK_ROWS, TRACK_COLS), dtype=np.float32)] * 2,
            "is_strategy": [np.array([1.0], dtype=np.float32), np.array([0.0], dtype=np.float32)],
            "mask": [
                np.ones(NUM_STRATEGIES, dtype=np.float32),
                np.ones(BUYER_BUY_CHOICES, dtype=np.float32),
            ],
            "action": [0, 0],
            "logp": [-1.9, -3.6],
            "adv": adv,
            "ret": ret,
        }
        b_stats = ppo_update_buyer(buyer, b_opt, [b_traj], cfg, torch.device("cpu"))
        self.assertTrue(np.isfinite(b_stats["kl"]))

        cmd = AdmiralCommanderGRU()
        c_opt = torch.optim.Adam(cmd.parameters(), lr=1e-3)
        am = np.zeros((UNIT_ROWS, NUM_ATTACKS), dtype=np.float32)
        am[:, 0] = 1.0
        um = np.zeros(UNIT_ROWS, dtype=np.float32)
        um[0] = 1.0
        c_traj = {
            "state": [np.zeros(COMMANDER_STATE_DIM, dtype=np.float32)] * 2,
            "units": [np.zeros((UNIT_ROWS, UNIT_COLS), dtype=np.float32)] * 2,
            "unit_mask": [um] * 2,
            "track": [np.zeros((TRACK_ROWS, TRACK_COLS), dtype=np.float32)] * 2,
            "attack_mask": [am] * 2,
            "go": [np.zeros(UNIT_ROWS, dtype=np.float32)] * 2,
            "xy": [np.zeros((UNIT_ROWS, 2), dtype=np.float32)] * 2,
            "hold": [np.zeros(UNIT_ROWS, dtype=np.float32)] * 2,
            "attack": [np.zeros(UNIT_ROWS, dtype=np.float32)] * 2,
            "reserve": [np.array(0.0, dtype=np.float32)] * 2,
            "logp": [-2.0, -2.0],
            "adv": adv,
            "ret": ret,
        }
        c_stats = ppo_update_commander(cmd, c_opt, [c_traj], cfg, torch.device("cpu"))
        self.assertTrue(np.isfinite(c_stats["kl"]))

    def test_onnx_export(self) -> None:
        """Verify separate Buyer and Commander ONNX graphs export cleanly."""
        buyer = AdmiralBuyerGRU().eval()
        cmd = AdmiralCommanderGRU().eval()
        with tempfile.TemporaryDirectory() as tmp:
            b_path, c_path = export_admiral_onnx(buyer, cmd, Path(tmp))
            self.assertTrue(b_path.is_file() and b_path.stat().st_size > 1000)
            self.assertTrue(c_path.is_file() and c_path.stat().st_size > 1000)


if __name__ == "__main__":
    unittest.main()
