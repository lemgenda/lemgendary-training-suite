"""Determinism, status observation, and bridge mode tests for ShooterGymEnv."""

from __future__ import annotations

import unittest

import numpy as np

from training.envs.shooter_gym_env import (
    STATUS_NAMES,
    ShooterGymEnv,
    bridge_command_for_mode,
)


class TestShooterGymEnv(unittest.TestCase):
    """Verify fixed-seed determinism, status shape, and bridge command selection."""

    def test_bridge_command_switch(self) -> None:
        """Both real and legacy bridge modes resolve to the expected Node.js scripts."""
        self.assertEqual(bridge_command_for_mode("real"), ["node", "scripts/training-bridge.ts"])
        self.assertEqual(bridge_command_for_mode("legacy"), ["node", "scripts/headless_bridge.mjs"])
        with self.assertRaises(ValueError):
            bridge_command_for_mode("invalid")

    def test_fixed_seed_determinism(self) -> None:
        """Two runs with identical seed and actions must produce identical trajectories."""
        actions = [{"move_dir": i % 9, "fire": int(i % 3 == 0)} for i in range(25)]
        env_a = ShooterGymEnv()
        env_b = ShooterGymEnv()
        obs_a, _ = env_a.reset(seed=1234)
        obs_b, _ = env_b.reset(seed=1234)
        self.assertEqual(obs_a["status"].shape, (len(STATUS_NAMES),))
        for key in ("ego", "entities", "entity_mask", "status"):
            self.assertTrue(np.array_equal(obs_a[key], obs_b[key]))

        for act in actions:
            step_a = env_a.step(act)
            step_b = env_b.step(act)
            self.assertEqual(step_a[1:4], step_b[1:4])
            for key in ("ego", "entities", "entity_mask", "status"):
                self.assertTrue(np.array_equal(step_a[0][key], step_b[0][key]))


if __name__ == "__main__":
    unittest.main()
