"""Unit tests for wingmen roles (7..9), 7->10 checkpoint loading, masks, and BC."""

from __future__ import annotations

import unittest

import torch

from models.shooter_agent import (
    ROLE_TO_ID,
    SHOOTER_ROLES,
    ShooterAgentConfig,
    ShooterAgentGRU,
    compute_action_masks,
    compute_aim_active_mask,
    load_shooter_checkpoint,
)
from training.envs.shooter_gym_env import ShooterGymEnv
from training.rl.wingmen_pipeline import is_reserved_seed, train_wingmen_bc


class TestWingmenRoles(unittest.TestCase):
    """Verify 10-role schema, 7->10 checkpoint parity, wingmen masks, and BC stage."""

    def test_role_table_and_ids(self) -> None:
        """Verify 10-role table length and canonical IDs for campaign, admiral, and wingmen."""
        self.assertEqual(len(SHOOTER_ROLES), 10)
        self.assertEqual(ROLE_TO_ID["campaign"], 0)
        self.assertEqual(ROLE_TO_ID["admiral"], 6)
        self.assertEqual(ROLE_TO_ID["berserker"], 7)
        self.assertEqual(ROLE_TO_ID["sentinel"], 8)
        self.assertEqual(ROLE_TO_ID["pirate"], 9)

    def test_load_7_role_checkpoint_preserves_roles_0_to_6(self) -> None:
        """Loading a 7-role checkpoint into a 10-role model gives identical outputs for 0..6."""
        torch.manual_seed(42)
        old_model = ShooterAgentGRU(ShooterAgentConfig(num_roles=7)).eval()
        new_model = ShooterAgentGRU(ShooterAgentConfig(num_roles=10)).eval()
        load_shooter_checkpoint(new_model, old_model.state_dict())

        # New rows 7..9 equal mean of old rows 0..6
        old_mean = old_model.role_emb.weight.mean(dim=0)
        for idx in (7, 8, 9):
            self.assertTrue(torch.allclose(new_model.role_emb.weight[idx], old_mean, atol=1e-6))

        ego = torch.randn(2, 4, 16)
        ent = torch.randn(2, 4, 32, 8)
        sta = torch.rand(2, 4, 21)
        for r_id in range(7):
            rid = torch.full((2, 4), r_id, dtype=torch.long)
            with torch.no_grad():
                o_old = old_model(ego, ent, status=sta, role_id=rid)
                o_new = new_model(ego, ent, status=sta, role_id=rid)
            for key in o_old:
                self.assertTrue(torch.allclose(o_old[key], o_new[key], atol=1e-6))

    def test_wingmen_action_and_aim_masks(self) -> None:
        """Dash masked for all wingmen; ion/beam masked for sentinel/pirate; aim always active."""
        ego = torch.zeros(4, 16)
        ego[:, 11] = 1.0  # ammo
        sta = torch.zeros(4, 21)
        sta[:, 0] = 1.0  # shieldReady
        sta[:, 2] = 1.0  # ionReady
        sta[:, 6] = 1.0  # gun
        sta[:, 7] = 1.0  # beamReady
        rids = torch.tensor([0, 7, 8, 9], dtype=torch.long)

        m = compute_action_masks(ego, sta, role_id=rids)
        self.assertEqual(m["dash"].tolist(), [True, False, False, False])
        self.assertEqual(m["ion"].tolist(), [True, True, False, False])
        self.assertEqual(m["beam"].tolist(), [True, True, False, False])

        # Moving (move_dir=3) with fire=0: aim active for wingmen (7,8,9), inactive for campaign (0)
        aim_m = compute_aim_active_mask(
            torch.tensor([3, 3, 3, 3]), torch.tensor([0.0, 0.0, 0.0, 0.0]), role_id=rids
        )
        self.assertEqual(aim_m.tolist(), [0.0, 1.0, 1.0, 1.0])

        # Berserker recharging (ego[9] == 1): fire, ion, beam masked to False; aim still active
        ego_rech = ego.clone()
        ego_rech[1, 9] = 1.0
        m_rech = compute_action_masks(ego_rech, sta, role_id=rids)
        self.assertEqual(m_rech["fire"].tolist(), [True, False, True, True])
        self.assertEqual(m_rech["ion"].tolist(), [True, False, False, False])
        self.assertEqual(m_rech["beam"].tolist(), [True, False, False, False])

    def test_env_wingman_mode_and_level_validation(self) -> None:
        """Verify wingman roles reject campaign mode and levels below 76."""
        env = ShooterGymEnv()
        with self.assertRaises(ValueError):
            env.reset(role="berserker", mode="campaign")
        with self.assertRaises(ValueError):
            env.reset(role="pirate", level=15)
        obs, _ = env.reset(role="sentinel", level=76, pilot="rules", ship=5)
        self.assertEqual(obs["ego"].shape, (16,))
        self.assertTrue(is_reserved_seed(30050))
        self.assertFalse(is_reserved_seed(50001))

    def test_wingmen_bc_smoke(self) -> None:
        """Verify behavioural cloning runs cleanly on synthetic wingman transitions."""
        torch.manual_seed(7)
        model = ShooterAgentGRU(ShooterAgentConfig(num_roles=10))
        rec = {
            "role": "berserker",
            "obs": {
                "ego": [0.0] * 16,
                "entities": [[0.0] * 8 for _ in range(32)],
                "entity_mask": [0.0] * 32,
                "status": [0.0] * 21,
            },
            "action": {"move_dir": 2, "aim_x": 0.5, "aim_y": -0.5, "fire": 1, "ion": 0, "beam": 0},
        }
        loss = train_wingmen_bc(model, [rec] * 8, epochs=2, batch_size=4)
        self.assertGreater(loss, 0.0)


if __name__ == "__main__":
    unittest.main()
