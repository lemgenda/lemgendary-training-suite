"""Recurrent PPO trainer (GAE + clipped surrogate + entropy guard) for ShooterAgentGRU."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.distributions import Bernoulli, Categorical, Normal

from models.shooter_agent import ROLE_TO_ID, ShooterAgentGRU, ShooterAgentOnnxWrapper
from training.envs.shooter_gym_env import ShooterGymEnv


class RunningMeanStd:
    """Online Welford running mean/variance normalizer for RL observations."""

    def __init__(self, shape: tuple[int, ...], eps: float = 1e-4) -> None:
        self.mean = torch.zeros(shape, dtype=torch.float32)
        self.var = torch.ones(shape, dtype=torch.float32)
        self.count = eps

    def update(self, batch: torch.Tensor) -> None:
        """Update running statistics from a batch tensor of shape ``(N, *shape)``."""
        x = batch.detach().cpu().float()
        if x.ndim == len(self.mean.shape):
            x = x.unsqueeze(0)
        b_count = x.shape[0]
        if b_count == 0:
            return
        b_mean = x.mean(dim=0)
        b_var = x.var(dim=0, unbiased=False)
        delta = b_mean - self.mean
        tot = self.count + b_count
        self.mean = self.mean + delta * (b_count / tot)
        m_a = self.var * self.count
        m_b = b_var * b_count
        m2 = m_a + m_b + delta.pow(2) * (self.count * b_count / tot)
        self.var = m2 / tot
        self.count = tot

    def normalize(self, x: torch.Tensor, clip: float = 10.0) -> torch.Tensor:
        """Normalize ``x`` using current running mean/std and clamp to ``[-clip, clip]``."""
        mean = self.mean.to(device=x.device, dtype=x.dtype)
        std = self.var.to(device=x.device, dtype=x.dtype).add(1e-8).sqrt()
        return ((x - mean) / std).clamp(-clip, clip)


@dataclass(frozen=True)
class ShooterPPOConfig:
    """Hyperparameters for Recurrent PPO updates (37 Implementation Details)."""

    rollout_steps: int = 512
    tbptt_len: int = 32
    ppo_epochs: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    min_entropy_floor: float = 0.15
    target_kl: float = 0.03
    max_grad_norm: float = 0.5
    lr: float = 3e-4
    aim_std: float = 0.25
    move_ent_scale: float = 1.0
    fire_ent_scale: float = 1.0
    dash_ent_scale: float = 1.0
    aim_norm_reg: float = 0.0


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_value: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation (GAE) and returns."""
    steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(last_value)
    next_val = last_value
    for t in reversed(range(steps)):
        non_term = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_val * non_term - values[t]
        gae = delta + gamma * gae_lambda * non_term * gae
        advantages[t] = gae
        next_val = values[t]
    return advantages, advantages + values


def collect_rollout(
    env: ShooterGymEnv,
    agent: ShooterAgentGRU,
    steps: int,
    device: torch.device,
    seed: int | None = None,
    role: str = "campaign",
    aim_std: float = 0.25,
) -> dict[str, torch.Tensor]:
    """Collect a role-conditioned rollout storing per-step GRU hidden states."""
    obs, _ = env.reset(seed=seed, role=role)
    h = torch.zeros(1, 1, agent.cfg.hidden_dim, device=device)
    role_val = ROLE_TO_ID.get(role, 0)
    role_t = torch.tensor([[role_val]], dtype=torch.long, device=device)

    egos, ents, masks, h_starts = [], [], [], []
    moves, fires, dashes, aims, logps, vals, rews, dones = [], [], [], [], [], [], [], []

    agent.eval()
    with torch.no_grad():
        for _ in range(steps):
            h_starts.append(h.squeeze(0).squeeze(0))
            ego_t = torch.from_numpy(obs["ego"]).to(device).view(1, 1, -1)
            ent_t = torch.from_numpy(obs["entities"]).to(device).unsqueeze(0).unsqueeze(0)
            msk_t = torch.from_numpy(obs["entity_mask"]).to(device).view(1, 1, -1)
            out = agent(ego_t, ent_t, h_in=h, entity_mask=msk_t, role_id=role_t)
            h = out["h_out"]

            move_dist = Categorical(logits=out["move_logits"].squeeze(1))
            fire_dist = Bernoulli(logits=out["fire_logit"].squeeze(1))
            dash_dist = Bernoulli(logits=out["dash_logit"].squeeze(1))
            aim_dist = Normal(out["aim_xy"].squeeze(1), aim_std)
            move_a = move_dist.sample()
            fire_a = fire_dist.sample()
            dash_a = dash_dist.sample()
            aim_a = aim_dist.sample().clamp(-1.0, 1.0)
            logp = (
                move_dist.log_prob(move_a)
                + fire_dist.log_prob(fire_a)
                + dash_dist.log_prob(dash_a)
                + aim_dist.log_prob(aim_a).sum(dim=-1)
            )

            next_obs, rew, term, trunc, _ = env.step(
                {
                    "move": int(move_a.item()),
                    "move_dir": int(move_a.item()),
                    "aim_x": float(aim_a[0, 0].item()),
                    "aim_y": float(aim_a[0, 1].item()),
                    "fire": fire_a.item() > 0.5,
                    "dash": dash_a.item() > 0.5,
                }
            )
            done = term or trunc
            egos.append(ego_t.squeeze(0).squeeze(0))
            ents.append(ent_t.squeeze(0).squeeze(0))
            masks.append(msk_t.squeeze(0).squeeze(0))
            moves.append(move_a.squeeze(0))
            fires.append(fire_a.squeeze(0))
            dashes.append(dash_a.squeeze(0))
            aims.append(aim_a.squeeze(0))
            logps.append(logp.squeeze(0))
            vals.append(out["value"].squeeze(0).squeeze(0))
            rews.append(torch.tensor(rew, device=device, dtype=torch.float32))
            dones.append(torch.tensor(float(done), device=device, dtype=torch.float32))

            if done:
                obs, _ = env.reset(role=role)
                h = torch.zeros_like(h)
            else:
                obs = next_obs

        last_ego = torch.from_numpy(obs["ego"]).to(device).view(1, 1, -1)
        last_ent = torch.from_numpy(obs["entities"]).to(device).unsqueeze(0).unsqueeze(0)
        last_msk = torch.from_numpy(obs["entity_mask"]).to(device).view(1, 1, -1)
        last_val = agent(
            last_ego, last_ent, h_in=h, entity_mask=last_msk, role_id=role_t
        )["value"].view(())

    return {
        "ego": torch.stack(egos),
        "entities": torch.stack(ents),
        "entity_mask": torch.stack(masks),
        "h_start": torch.stack(h_starts),
        "role_id": torch.full((steps,), role_val, dtype=torch.long, device=device),
        "move": torch.stack(moves),
        "fire": torch.stack(fires),
        "dash": torch.stack(dashes),
        "aim": torch.stack(aims),
        "old_logp": torch.stack(logps),
        "value": torch.stack(vals),
        "reward": torch.stack(rews),
        "done": torch.stack(dones),
        "last_value": last_val,
    }


def collect_batched_rollout(
    envs: list[ShooterGymEnv],
    agent: ShooterAgentGRU,
    steps_per_env: int,
    device: torch.device,
    seed: int | None = None,
    role: str = "campaign",
    obs_rms: RunningMeanStd | None = None,
    opponent: ShooterAgentGRU | None = None,
    aim_std: float = 0.25,
) -> dict[str, torch.Tensor]:
    """Collect a vectorized batched rollout across ``len(envs)`` parallel environments."""
    n_envs = len(envs)
    if n_envs == 0:
        raise ValueError("collect_batched_rollout requires at least one environment")

    obs_list = [
        env.reset(seed=None if seed is None else seed + idx, role=role)[0]
        for idx, env in enumerate(envs)
    ]
    h = torch.zeros(1, n_envs, agent.cfg.hidden_dim, device=device)
    opp_h = (
        torch.zeros(1, n_envs, opponent.cfg.hidden_dim, device=device)
        if opponent is not None
        else None
    )
    role_val = ROLE_TO_ID.get(role, 0)
    role_t = torch.full((n_envs, 1), role_val, dtype=torch.long, device=device)

    egos, ents, masks, h_starts = [], [], [], []
    moves, fires, dashes, aims, logps, vals, rews, dones = [], [], [], [], [], [], [], []

    agent.eval()
    if opponent is not None:
        opponent.eval()
    with torch.no_grad():
        for _ in range(steps_per_env):
            h_starts.append(h.squeeze(0).clone())
            raw_ego = torch.stack([torch.from_numpy(o["ego"]) for o in obs_list]).to(device)
            if obs_rms is not None:
                obs_rms.update(raw_ego)
                raw_ego = obs_rms.normalize(raw_ego)
            ego_t = raw_ego.unsqueeze(1)
            ent_t = torch.stack(
                [torch.from_numpy(o["entities"]) for o in obs_list]
            ).to(device).unsqueeze(1)
            msk_t = torch.stack(
                [torch.from_numpy(o["entity_mask"]) for o in obs_list]
            ).to(device).unsqueeze(1)

            out = agent(ego_t, ent_t, h_in=h, entity_mask=msk_t, role_id=role_t)
            h = out["h_out"]

            opp_moves: list[int | None] = [None] * n_envs
            if opponent is not None and opp_h is not None:
                opp_out = opponent(ego_t, ent_t, h_in=opp_h, entity_mask=msk_t, role_id=role_t)
                opp_h = opp_out["h_out"]
                opp_a = Categorical(logits=opp_out["move_logits"].squeeze(1)).sample()
                opp_moves = [int(opp_a[i].item()) for i in range(n_envs)]

            move_dist = Categorical(logits=out["move_logits"].squeeze(1))
            fire_dist = Bernoulli(logits=out["fire_logit"].squeeze(1))
            dash_dist = Bernoulli(logits=out["dash_logit"].squeeze(1))
            aim_dist = Normal(out["aim_xy"].squeeze(1), aim_std)
            move_a = move_dist.sample()
            fire_a = fire_dist.sample()
            dash_a = dash_dist.sample()
            aim_a = aim_dist.sample().clamp(-1.0, 1.0)
            logp = (
                move_dist.log_prob(move_a)
                + fire_dist.log_prob(fire_a)
                + dash_dist.log_prob(dash_a)
                + aim_dist.log_prob(aim_a).sum(dim=-1)
            )

            step_rews: list[float] = []
            step_dones: list[float] = []
            next_obs_list: list[dict[str, Any]] = []
            for idx, env in enumerate(envs):
                act: dict[str, Any] = {
                    "move": int(move_a[idx].item()),
                    "move_dir": int(move_a[idx].item()),
                    "aim_x": float(aim_a[idx, 0].item()),
                    "aim_y": float(aim_a[idx, 1].item()),
                    "fire": fire_a[idx].item() > 0.5,
                    "dash": dash_a[idx].item() > 0.5,
                }
                if opp_moves[idx] is not None:
                    act["opponent_move"] = opp_moves[idx]
                n_obs, rew, term, trunc, _ = env.step(act)
                done = term or trunc
                step_rews.append(rew)
                step_dones.append(float(done))
                if done:
                    n_obs, _ = env.reset(role=role)
                    h[:, idx, :] = 0.0
                    if opp_h is not None:
                        opp_h[:, idx, :] = 0.0
                next_obs_list.append(n_obs)

            egos.append(ego_t.squeeze(1))
            ents.append(ent_t.squeeze(1))
            masks.append(msk_t.squeeze(1))
            moves.append(move_a)
            fires.append(fire_a)
            dashes.append(dash_a)
            aims.append(aim_a)
            logps.append(logp)
            vals.append(out["value"].squeeze(1))
            rews.append(torch.tensor(step_rews, device=device, dtype=torch.float32))
            dones.append(torch.tensor(step_dones, device=device, dtype=torch.float32))
            obs_list = next_obs_list

        last_ego = torch.stack(
            [torch.from_numpy(o["ego"]) for o in obs_list]
        ).to(device).unsqueeze(1)
        last_ent = torch.stack(
            [torch.from_numpy(o["entities"]) for o in obs_list]
        ).to(device).unsqueeze(1)
        last_msk = torch.stack(
            [torch.from_numpy(o["entity_mask"]) for o in obs_list]
        ).to(device).unsqueeze(1)
        last_val = agent(
            last_ego, last_ent, h_in=h, entity_mask=last_msk, role_id=role_t
        )["value"].squeeze(1).mean()

    total_steps = steps_per_env * n_envs
    return {
        "ego": torch.stack(egos).reshape(total_steps, -1),
        "entities": torch.stack(ents).reshape(total_steps, agent.cfg.max_entities, -1),
        "entity_mask": torch.stack(masks).reshape(total_steps, -1),
        "h_start": torch.stack(h_starts).reshape(total_steps, -1),
        "role_id": torch.full((total_steps,), role_val, dtype=torch.long, device=device),
        "move": torch.stack(moves).reshape(total_steps),
        "fire": torch.stack(fires).reshape(total_steps),
        "dash": torch.stack(dashes).reshape(total_steps),
        "aim": torch.stack(aims).reshape(total_steps, 2),
        "old_logp": torch.stack(logps).reshape(total_steps),
        "value": torch.stack(vals).reshape(total_steps),
        "reward": torch.stack(rews).reshape(total_steps),
        "done": torch.stack(dones).reshape(total_steps),
        "last_value": last_val,
    }


def ppo_update(
    agent: ShooterAgentGRU,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    cfg: ShooterPPOConfig,
) -> dict[str, float]:
    """Run clipped Recurrent PPO update epochs over a collected rollout."""
    adv, ret = compute_gae(
        batch["reward"],
        batch["value"],
        batch["done"],
        batch["last_value"],
        cfg.gamma,
        cfg.gae_lambda,
    )
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    agent.train()
    last_loss = 0.0
    last_ent = 0.0
    head_diag = {
        "move_entropy": 0.0,
        "move_top1": 0.0,
        "aim_norm": 0.0,
        "fire_rate": 0.0,
        "dash_rate": 0.0,
        "value_loss": 0.0,
    }
    steps = batch["reward"].shape[0]
    chunk = max(1, min(cfg.tbptt_len, steps))
    starts = list(range(0, steps, chunk))
    for _ in range(cfg.ppo_epochs):
        random.shuffle(starts)
        kl_sum = 0.0
        for s in starts:
            e = min(steps, s + chunk)
            h_init = (
                batch["h_start"][s].view(1, 1, -1)
                if "h_start" in batch
                else None
            )
            r_id = batch["role_id"][s:e].unsqueeze(0) if "role_id" in batch else None
            out = agent(
                batch["ego"][s:e].unsqueeze(0),
                batch["entities"][s:e].unsqueeze(0),
                h_in=h_init,
                entity_mask=batch["entity_mask"][s:e].unsqueeze(0),
                done=batch["done"][s:e].unsqueeze(0),
                role_id=r_id,
            )
            move_dist = Categorical(logits=out["move_logits"].squeeze(0))
            fire_dist = Bernoulli(logits=out["fire_logit"].squeeze(0))
            new_logp = move_dist.log_prob(batch["move"][s:e]) + fire_dist.log_prob(
                batch["fire"][s:e]
            )
            ent_sum = (
                cfg.move_ent_scale * move_dist.entropy()
                + cfg.fire_ent_scale * fire_dist.entropy()
            )
            if "dash" in batch:
                dash_dist = Bernoulli(logits=out["dash_logit"].squeeze(0))
                new_logp = new_logp + dash_dist.log_prob(batch["dash"][s:e])
                ent_sum = ent_sum + cfg.dash_ent_scale * dash_dist.entropy()
            aim_reg = torch.tensor(0.0, device=batch["ego"].device)
            if "aim" in batch:
                aim_xy = out["aim_xy"].squeeze(0)
                aim_dist = Normal(aim_xy, cfg.aim_std)
                new_logp = new_logp + aim_dist.log_prob(batch["aim"][s:e]).sum(dim=-1)
                ent_sum = ent_sum + aim_dist.entropy().sum(dim=-1)
                if cfg.aim_norm_reg > 0.0:
                    aim_reg = cfg.aim_norm_reg * ((aim_xy.norm(dim=-1) - 1.0) ** 2).mean()
            entropy = ent_sum.mean()

            log_ratio = new_logp - batch["old_logp"][s:e]
            ratio = log_ratio.exp()
            kl_sum += float(((ratio - 1.0) - log_ratio).mean().item())
            adv_c = adv[s:e]
            policy_loss = -torch.min(
                ratio * adv_c, ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_c
            ).mean()

            v_pred = out["value"].squeeze(0)
            old_v = batch["value"][s:e]
            v_clipped = old_v + (v_pred - old_v).clamp(-cfg.clip_eps, cfg.clip_eps)
            value_loss = 0.5 * torch.max(
                F.smooth_l1_loss(v_pred, ret[s:e]), F.smooth_l1_loss(v_clipped, ret[s:e])
            )

            ent_mult = 2.0 if float(entropy.item()) < cfg.min_entropy_floor else 1.0
            loss = (
                policy_loss
                + cfg.value_coef * value_loss
                - cfg.entropy_coef * ent_mult * entropy
                + aim_reg
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
            optimizer.step()
            last_loss = float(loss.item())
            last_ent = float(entropy.item())
            head_diag["move_entropy"] = float(move_dist.entropy().mean().item())
            head_diag["move_top1"] = float(move_dist.probs.max(dim=-1).values.mean().item())
            head_diag["aim_norm"] = float(out["aim_xy"].squeeze(0).norm(dim=-1).mean().item())
            head_diag["fire_rate"] = float(fire_dist.probs.mean().item())
            head_diag["dash_rate"] = float(
                torch.sigmoid(out["dash_logit"].squeeze(0)).mean().item()
            )
            head_diag["value_loss"] = float(value_loss.item())
        if kl_sum / max(1, len(starts)) > cfg.target_kl:
            break

    return {
        "ppo_loss": last_loss,
        "policy_entropy": last_ent,
        "mean_reward": float(batch["reward"].sum().item()),
        **head_diag,
    }


class _NormalizedShooterOnnxWrapper(torch.nn.Module):
    """Wraps ShooterAgentOnnxWrapper with baked ego RunningMeanStd normalization."""

    def __init__(
        self,
        inner: ShooterAgentOnnxWrapper,
        mean: torch.Tensor,
        std: torch.Tensor,
    ) -> None:
        super().__init__()
        self.inner = inner
        self.register_buffer("ego_mean", mean)
        self.register_buffer("ego_std", std)

    def forward(
        self, ego: torch.Tensor, entities: torch.Tensor, h_in: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        norm_ego = ((ego - self.ego_mean) / self.ego_std).clamp(-10.0, 10.0)
        return self.inner(norm_ego, entities, h_in)


def export_shooter_onnx(
    agent: ShooterAgentGRU,
    out_path: Path,
    dtype: torch.dtype = torch.float32,
    obs_rms: RunningMeanStd | None = None,
) -> Path:
    """Export single-step stateless ONNX graph (FP32 or FP16) for onnxruntime."""
    export_agent = ShooterAgentGRU(agent.cfg).to(dtype=dtype).eval()
    export_agent.load_state_dict(
        {k: v.detach().cpu().to(dtype=dtype) for k, v in agent.state_dict().items()}
    )
    inner = ShooterAgentOnnxWrapper(export_agent).eval()
    wrapper: torch.nn.Module = inner
    if obs_rms is not None:
        mean = obs_rms.mean.detach().cpu().to(dtype=dtype)
        std = obs_rms.var.detach().cpu().add(1e-8).sqrt().to(dtype=dtype)
        wrapper = _NormalizedShooterOnnxWrapper(inner, mean, std).eval()
    c = agent.cfg
    ego = torch.zeros(1, c.ego_dim, dtype=dtype)
    entities = torch.zeros(1, c.max_entities, c.entity_dim, dtype=dtype)
    h_in = torch.zeros(1, 1, c.hidden_dim, dtype=dtype)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (ego, entities, h_in),
        str(out_path),
        input_names=["ego", "entities", "h_in"],
        output_names=["move_logits", "aim_xy", "fire_logit", "dash_logit", "value", "h_out"],
        opset_version=18,
        external_data=False,
    )
    return out_path
