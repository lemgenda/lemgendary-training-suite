"""End-to-end Recurrent PPO rollout, GAE, and update tests for ShooterAgentGRU."""

from __future__ import annotations

import math
import unittest

import torch

from models.shooter_agent import ShooterAgentGRU
from training.envs.shooter_gym_env import ShooterGymEnv
from training.rl.shooter_ppo import ShooterPPOConfig, collect_rollout, ppo_update


class TestShooterPPO(unittest.TestCase):
    """Verify Recurrent PPO rollout collection and gradient updates."""

    def test_rollout_and_ppo_update(self) -> None:
        """PPO update should complete with finite loss and positive policy entropy."""
        torch.manual_seed(7)
        env = ShooterGymEnv()
        agent = ShooterAgentGRU()
        cfg = ShooterPPOConfig(rollout_steps=32, ppo_epochs=2)
        opt = torch.optim.AdamW(agent.parameters(), lr=cfg.lr)

        batch = collect_rollout(
            env, agent, steps=cfg.rollout_steps, device=torch.device("cpu"), seed=7
        )
        metrics = ppo_update(agent, opt, batch, cfg)

        self.assertTrue(math.isfinite(metrics["ppo_loss"]))
        self.assertGreater(metrics["policy_entropy"], 0.0)
        env.close()


if __name__ == "__main__":
    unittest.main()
