"""Recurrent PPO trainer (GAE + clipped surrogate + entropy guard) for ShooterAgentGRU."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.distributions import Bernoulli, Categorical

from models.shooter_agent import ROLE_TO_ID, ShooterAgentGRU, ShooterAgentOnnxWrapper
from training.envs.shooter_gym_env import ShooterGymEnv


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
) -> dict[str, torch.Tensor]:
    """Collect a role-conditioned rollout storing per-step GRU hidden states."""
    obs, _ = env.reset(seed=seed, role=role)
    h = torch.zeros(1, 1, agent.cfg.hidden_dim, device=device)
    role_val = ROLE_TO_ID.get(role, 0)
    role_t = torch.tensor([[role_val]], dtype=torch.long, device=device)

    egos, ents, masks, h_starts = [], [], [], []
    moves, fires, logps, vals, rews, dones = [], [], [], [], [], []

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
            move_a = move_dist.sample()
            fire_a = fire_dist.sample()
            logp = move_dist.log_prob(move_a) + fire_dist.log_prob(fire_a)

            next_obs, rew, term, trunc, _ = env.step(
                {"move": int(move_a.item()), "fire": bool(fire_a.item() > 0.5)}
            )
            done = term or trunc
            egos.append(ego_t.squeeze(0).squeeze(0))
            ents.append(ent_t.squeeze(0).squeeze(0))
            masks.append(msk_t.squeeze(0).squeeze(0))
            moves.append(move_a.squeeze(0))
            fires.append(fire_a.squeeze(0))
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
        "old_logp": torch.stack(logps),
        "value": torch.stack(vals),
        "reward": torch.stack(rews),
        "done": torch.stack(dones),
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
    steps = batch["reward"].shape[0]
    chunk = max(1, min(cfg.tbptt_len, steps))
    starts = list(range(0, steps, chunk))
    for _ in range(cfg.ppo_epochs):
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
            entropy = (move_dist.entropy() + fire_dist.entropy()).mean()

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
                F.mse_loss(v_pred, ret[s:e]), F.mse_loss(v_clipped, ret[s:e])
            )

            ent_mult = 2.0 if float(entropy.item()) < cfg.min_entropy_floor else 1.0
            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * ent_mult * entropy

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
            optimizer.step()
            last_loss = float(loss.item())
            last_ent = float(entropy.item())
        if kl_sum / max(1, len(starts)) > cfg.target_kl:
            break

    return {
        "ppo_loss": last_loss,
        "policy_entropy": last_ent,
        "mean_reward": float(batch["reward"].sum().item()),
    }


def export_shooter_onnx(
    agent: ShooterAgentGRU,
    out_path: Path,
    dtype: torch.dtype = torch.float32,
) -> Path:
    """Export single-step stateless ONNX graph (FP32 or FP16) for onnxruntime."""
    export_agent = ShooterAgentGRU(agent.cfg).to(dtype=dtype).eval()
    export_agent.load_state_dict(
        {k: v.detach().cpu().to(dtype=dtype) for k, v in agent.state_dict().items()}
    )
    wrapper = ShooterAgentOnnxWrapper(export_agent).eval()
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
