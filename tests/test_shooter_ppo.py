"""End-to-end Recurrent PPO rollout, GAE truncation, and update tests for ShooterAgentGRU."""

from __future__ import annotations

import math
import unittest

import torch

from models.shooter_agent import ShooterAgentGRU
from training.envs.shooter_gym_env import ShooterEnvConfig, ShooterGymEnv
from training.rl.shooter_ppo import (
    ShooterPPOConfig,
    collect_batched_rollout,
    collect_rollout,
    compute_gae,
    episode_seed_for,
    init_rollout_state,
    ppo_update,
)
from training.rl.train_shooter import validate_policy_batched


class TestShooterPPO(unittest.TestCase):
    """Verify Recurrent PPO rollout collection, truncation bootstrapping, and updates."""

    def test_gae_separates_terminated_and_truncated(self) -> None:
        """Terminated zeroes bootstrap value; truncated bootstraps from trunc_bootstrap."""
        rewards = torch.tensor([[1.0], [1.0]])
        values = torch.tensor([[0.5], [0.5]])
        last_val = torch.tensor([0.0])
        trunc_boot = torch.tensor([[0.0], [10.0]])

        adv_term, _ = compute_gae(
            rewards,
            values,
            terminated=torch.tensor([[0.0], [1.0]]),
            truncated=torch.tensor([[0.0], [0.0]]),
            last_value=last_val,
            gamma=0.99,
            gae_lambda=0.95,
            trunc_bootstrap=trunc_boot,
        )
        adv_trunc, _ = compute_gae(
            rewards,
            values,
            terminated=torch.tensor([[0.0], [0.0]]),
            truncated=torch.tensor([[0.0], [1.0]]),
            last_value=last_val,
            gamma=0.99,
            gae_lambda=0.95,
            trunc_bootstrap=trunc_boot,
        )
        # Step 1: terminated delta = 1 - 0.5 = 0.5; truncated delta = 1 + 0.99*10 - 0.5 = 10.4
        self.assertAlmostEqual(float(adv_term[1, 0].item()), 0.5, places=4)
        self.assertAlmostEqual(float(adv_trunc[1, 0].item()), 10.4, places=4)

    def test_rollout_and_ppo_update(self) -> None:
        """PPO update should complete with finite loss, KL, EV, and positive policy entropy."""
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
        self.assertTrue(math.isfinite(metrics["kl"]))
        self.assertTrue(math.isfinite(metrics["explained_variance"]))
        self.assertGreater(metrics["policy_entropy"], 0.0)
        env.close()

    def test_batched_rollout_preserves_env_dimension(self) -> None:
        """Batched rollout keeps [T, N, ...] layout without interleaving environments."""
        envs = [ShooterGymEnv(), ShooterGymEnv()]
        agent = ShooterAgentGRU()
        batch = collect_batched_rollout(
            envs, agent, steps_per_env=16, device=torch.device("cpu"), seed=11
        )
        self.assertEqual(tuple(batch["ego"].shape), (16, 2, 16))
        self.assertEqual(tuple(batch["status"].shape), (16, 2, 21))
        self.assertEqual(tuple(batch["last_value"].shape), (2,))
        for env in envs:
            env.close()

    def test_consecutive_episode_seeds_and_obs(self) -> None:
        """Consecutive episodes on same level get distinct seeds/obs; deterministic per seed."""
        s_a = [episode_seed_for(43, 0, ep) for ep in range(5)]
        s_b = [episode_seed_for(43, 0, ep) for ep in range(5)]
        self.assertEqual(s_a, s_b)
        self.assertEqual(len(set(s_a)), 5)
        for s in s_a:
            self.assertFalse(10001 <= s <= 10020)
            self.assertFalse(20001 <= s <= 20005)

        env = ShooterGymEnv(cfg=ShooterEnvConfig(max_steps=5))
        agent = ShooterAgentGRU()
        state = init_rollout_state([env], agent.cfg.hidden_dim, torch.device("cpu"), seed=43)
        first_obs_ep0 = state.obs_list[0]["entities"].copy()
        buf = collect_batched_rollout(
            [env], agent, steps_per_env=12, device=torch.device("cpu"), max_steps=5, state=state
        )
        eps = buf["episodes"]
        self.assertGreaterEqual(len(eps), 2)
        self.assertNotEqual(eps[0]["seed"], eps[1]["seed"])
        # Verify the second episode's seed produces a different initial observation
        obs_ep1, _ = env.reset(seed=eps[1]["seed"])
        self.assertFalse(
            torch.equal(torch.from_numpy(first_obs_ep0), torch.from_numpy(obs_ep1["entities"]))
        )
        env.close()

    def test_batched_validation_matches_sequential(self) -> None:
        """Batched validation (4 workers) must match 1-by-1 validation and preserve RNG state."""
        torch.manual_seed(99)
        agent = ShooterAgentGRU().eval()
        seeds = (20001, 20002)
        levels = [1, 2]
        r_before = torch.rand(1).item()
        torch.manual_seed(123)
        res_seq = validate_policy_batched(
            agent,
            None,
            None,
            "real",
            "campaign",
            levels,
            seeds,
            10,
            torch.device("cpu"),
            n_workers=1,
        )
        r_after_seq = torch.rand(1).item()
        torch.manual_seed(123)
        res_bat = validate_policy_batched(
            agent,
            None,
            None,
            "real",
            "campaign",
            levels,
            seeds,
            10,
            torch.device("cpu"),
            n_workers=4,
        )
        r_after_bat = torch.rand(1).item()
        self.assertEqual(res_seq, res_bat)
        self.assertEqual(r_after_seq, r_after_bat)
        self.assertIsInstance(r_before, float)


if __name__ == "__main__":
    unittest.main()
