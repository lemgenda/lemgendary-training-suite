"""Recurrent PPO trainer (GAE + clipped surrogate + action masking) for ShooterAgentGRU."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.distributions import Bernoulli, Categorical, Normal

from models.shooter_agent import (
    ROLE_TO_ID,
    ShooterAgentGRU,
    ShooterAgentOnnxWrapper,
    compute_action_masks,
    compute_aim_active_mask,
)
from training.envs.shooter_gym_env import ShooterGymEnv


class RunningMeanStd:
    """Online Welford running mean/variance normalizer (retained for legacy compatibility)."""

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
    """Hyperparameters for Recurrent PPO updates."""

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
    ion_ent_scale: float = 1.0
    beam_ent_scale: float = 1.0
    aim_norm_reg: float = 0.0
    use_action_masking: bool = True


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    last_value: torch.Tensor,
    gamma: float,
    gae_lambda: float,
    trunc_bootstrap: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation (GAE) over ``[T, N]`` (or ``[T]``) tensors.

    ``terminated`` zeroes bootstrap value and resets GAE.
    ``truncated`` bootstraps from ``trunc_bootstrap[t]`` (when provided) and resets GAE
    so time-limit cutoffs are not treated as terminal zero-value states.
    """
    steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(last_value)
    next_val = last_value
    for t in reversed(range(steps)):
        term_t = terminated[t]
        trunc_t = truncated[t]
        done_t = torch.clamp(term_t + trunc_t, 0.0, 1.0)
        non_term = 1.0 - term_t
        non_done = 1.0 - done_t
        if trunc_bootstrap is not None:
            boot_val = torch.where(trunc_t > 0.5, trunc_bootstrap[t], next_val)
        else:
            boot_val = next_val
        delta = rewards[t] + gamma * boot_val * non_term - values[t]
        gae = delta + gamma * gae_lambda * non_done * gae
        advantages[t] = gae
        next_val = values[t]
    return advantages, advantages + values


def _compute_explained_variance(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    var_y = torch.var(y_true)
    if float(var_y.item()) < 1e-8:
        return 0.0
    return float((1.0 - torch.var(y_true - y_pred) / var_y).item())


RESERVED_EVAL_RANGES: tuple[tuple[int, int], ...] = ((10001, 10020), (20001, 20005))


def episode_seed_for(
    train_seed: int,
    worker_idx: int,
    episode_num: int,
    fixed_reset_seed: int | None = None,
) -> int:
    """Return a deterministic episode seed avoiding reserved eval/val seed ranges."""
    if fixed_reset_seed is not None:
        return fixed_reset_seed
    s = (train_seed * 1_000_003 + worker_idx * 10_007 + episode_num * 97 + 1) & (0x7FFFFFFF)
    if s == 0:
        s = 1
    while any(lo <= s <= hi for lo, hi in RESERVED_EVAL_RANGES):
        s += 1000
    return s


@dataclass
class RolloutState:
    """Persistent per-worker rollout state carried across PPO epochs."""

    obs_list: list[dict[str, Any]]
    h: torch.Tensor
    prev_done: list[bool]
    ep_rew: list[float]
    ep_len: list[int]
    ep_wall_steps: list[int]
    ep_start_lvl: list[int]
    prev_stars: list[int]
    prev_lives: list[int]
    prev_level: list[int]
    ep_lives_lost: list[int]
    ep_levels_cleared: list[int]
    train_seed: int
    ep_num: list[int]
    ep_seed: list[int]
    fixed_reset_seed: int | None = None


def init_rollout_state(
    envs: list[ShooterGymEnv],
    hidden_dim: int,
    device: torch.device,
    seed: int | None = None,
    role: str = "campaign",
    mode: str | None = None,
    levels: list[int | None] | None = None,
    max_steps: int | None = None,
    fixed_reset_seed: int | None = None,
) -> RolloutState:
    """Reset all workers once and create a persistent :class:`RolloutState`."""
    n_envs = len(envs)
    base_seed = 42 if seed is None else seed
    obs_list: list[dict[str, Any]] = []
    start_lvls: list[int] = []
    ep_seeds: list[int] = []
    for idx, env in enumerate(envs):
        env_seed = episode_seed_for(base_seed, idx, 0, fixed_reset_seed=fixed_reset_seed)
        lvl = levels[idx] if (levels is not None and idx < len(levels)) else None
        obs_i, _ = env.reset(seed=env_seed, role=role, mode=mode, level=lvl, max_steps=max_steps)
        obs_list.append(obs_i)
        start_lvls.append(lvl if lvl is not None else (1 if role == "campaign" else 76))
        ep_seeds.append(env_seed)
    return RolloutState(
        obs_list=obs_list,
        h=torch.zeros(1, n_envs, hidden_dim, device=device),
        prev_done=[False] * n_envs,
        ep_rew=[0.0] * n_envs,
        ep_len=[0] * n_envs,
        ep_wall_steps=[0] * n_envs,
        ep_start_lvl=start_lvls,
        prev_stars=[0] * n_envs,
        prev_lives=[3] * n_envs,
        prev_level=list(start_lvls),
        ep_lives_lost=[0] * n_envs,
        ep_levels_cleared=[0] * n_envs,
        train_seed=base_seed,
        ep_num=[0] * n_envs,
        ep_seed=ep_seeds,
        fixed_reset_seed=fixed_reset_seed,
    )


def collect_batched_rollout(
    envs: list[ShooterGymEnv],
    agent: ShooterAgentGRU,
    steps_per_env: int,
    device: torch.device,
    seed: int | None = None,
    role: str = "campaign",
    mode: str | None = None,
    level: int | None = None,
    max_steps: int | None = None,
    aim_std: float = 0.25,
    use_action_masking: bool = True,
    state: RolloutState | None = None,
    level_range: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Collect a vectorized ``[T, N, ...]`` rollout across ``len(envs)`` parallel workers."""
    n_envs = len(envs)
    if n_envs == 0:
        raise ValueError("collect_batched_rollout requires at least one environment")

    if state is None:
        init_lvls: list[int | None] | None = None
        if level_range is not None:
            lo, hi = level_range
            span = max(1, hi - lo + 1)
            init_lvls = [lo + (i % span) for i in range(n_envs)]
        elif level is not None:
            init_lvls = [level] * n_envs
        state = init_rollout_state(
            envs,
            agent.cfg.hidden_dim,
            device,
            seed=seed,
            role=role,
            mode=mode,
            levels=init_lvls,
            max_steps=max_steps,
        )

    obs_list = state.obs_list
    h = state.h
    role_val = ROLE_TO_ID.get(role, 0)
    role_t = torch.full((n_envs, 1), role_val, dtype=torch.long, device=device)

    egos, ents, masks, statuses, h_starts = [], [], [], [], []
    moves, fires, dashes, ions, beams, aims = [], [], [], [], [], []
    logps, vals, rews, terms, truncs, ep_starts, trunc_boots = [], [], [], [], [], [], []

    ep_rew = state.ep_rew
    ep_len = state.ep_len
    ep_wall_steps = state.ep_wall_steps
    ep_start_lvl = state.ep_start_lvl
    prev_done = state.prev_done
    completed_episodes: list[dict[str, Any]] = []

    unavail_counts = {"fire": 0.0, "dash": 0.0, "ion": 0.0, "beam": 0.0}
    total_env_steps = steps_per_env * n_envs
    wall_steps = 0
    prev_stars = state.prev_stars
    prev_lives = state.prev_lives
    prev_level = state.prev_level
    ep_lives_lost = state.ep_lives_lost
    ep_levels_cleared = state.ep_levels_cleared
    delta_stars = 0
    delta_lives_lost = 0
    delta_levels_cleared = 0
    delta_extra_life_pen = 0.0
    inference_sec = 0.0
    bridge_wait_sec = 0.0

    agent.eval()
    with torch.no_grad():
        for _ in range(steps_per_env):
            t_inf0 = time.perf_counter()
            h_starts.append(h.squeeze(0).clone())
            ep_starts.append(
                torch.tensor([float(d) for d in prev_done], device=device, dtype=torch.float32)
            )
            ego_t = (
                torch.stack([torch.from_numpy(o["ego"]) for o in obs_list]).to(device).unsqueeze(1)
            )
            ent_t = (
                torch.stack([torch.from_numpy(o["entities"]) for o in obs_list])
                .to(device)
                .unsqueeze(1)
            )
            msk_t = (
                torch.stack([torch.from_numpy(o["entity_mask"]) for o in obs_list])
                .to(device)
                .unsqueeze(1)
            )
            sta_t = (
                torch.stack([torch.from_numpy(o["status"]) for o in obs_list])
                .to(device)
                .unsqueeze(1)
            )

            out = agent(ego_t, ent_t, h_in=h, status=sta_t, entity_mask=msk_t, role_id=role_t)
            h = out["h_out"]

            move_dist = Categorical(logits=out["move_logits"].squeeze(1))
            fire_logits = out["fire_logit"].squeeze(1)
            dash_logits = out["dash_logit"].squeeze(1)
            ion_logits = out["ion_logit"].squeeze(1)
            beam_logits = out["beam_logit"].squeeze(1)
            aim_dist = Normal(out["aim_xy"].squeeze(1), aim_std)

            fire_dist = Bernoulli(logits=fire_logits)
            dash_dist = Bernoulli(logits=dash_logits)
            ion_dist = Bernoulli(logits=ion_logits)
            beam_dist = Bernoulli(logits=beam_logits)

            move_a = move_dist.sample()
            fire_a = fire_dist.sample()
            dash_a = dash_dist.sample()
            ion_a = ion_dist.sample()
            beam_a = beam_dist.sample()
            aim_a = aim_dist.sample().clamp(-1.0, 1.0)

            avail = compute_action_masks(
                ego_t.squeeze(1), sta_t.squeeze(1), role_id=role_t.squeeze(1)
            )
            unavail_counts["fire"] += float(((fire_logits > 0) & ~avail["fire"]).sum().item())
            unavail_counts["dash"] += float(((dash_logits > 0) & ~avail["dash"]).sum().item())
            unavail_counts["ion"] += float(((ion_logits > 0) & ~avail["ion"]).sum().item())
            unavail_counts["beam"] += float(((beam_logits > 0) & ~avail["beam"]).sum().item())

            if use_action_masking:
                fire_a = fire_a * avail["fire"].float()
                dash_a = dash_a * avail["dash"].float()
                ion_a = ion_a * avail["ion"].float()
                beam_a = beam_a * avail["beam"].float()
                fire_lp = fire_dist.log_prob(fire_a) * avail["fire"].float()
                dash_lp = dash_dist.log_prob(dash_a) * avail["dash"].float()
                ion_lp = ion_dist.log_prob(ion_a) * avail["ion"].float()
                beam_lp = beam_dist.log_prob(beam_a) * avail["beam"].float()
            else:
                fire_lp = fire_dist.log_prob(fire_a)
                dash_lp = dash_dist.log_prob(dash_a)
                ion_lp = ion_dist.log_prob(ion_a)
                beam_lp = beam_dist.log_prob(beam_a)

            aim_active = compute_aim_active_mask(move_a, fire_a, role_id=role_t.squeeze(1))
            aim_lp = aim_dist.log_prob(aim_a).sum(dim=-1) * aim_active
            logp = move_dist.log_prob(move_a) + fire_lp + dash_lp + ion_lp + beam_lp + aim_lp
            inference_sec += time.perf_counter() - t_inf0

            step_rews: list[float] = []
            step_terms: list[float] = []
            step_truncs: list[float] = []
            step_boot = torch.zeros(n_envs, device=device, dtype=torch.float32)
            next_obs_list: list[dict[str, Any]] = []

            t_br0 = time.perf_counter()
            # Pipeline: send all N actions first, then read all N responses.
            for idx, env in enumerate(envs):
                act: dict[str, Any] = {
                    "move_dir": int(move_a[idx].item()),
                    "aim_x": float(aim_a[idx, 0].item()),
                    "aim_y": float(aim_a[idx, 1].item()),
                    "fire": int(fire_a[idx].item() > 0.5),
                    "dash": int(dash_a[idx].item() > 0.5),
                    "ion": int(ion_a[idx].item() > 0.5),
                    "beam": int(beam_a[idx].item() > 0.5),
                }
                env.send_step(act)

            raw_results = [env.recv_step() for env in envs]
            bridge_wait_sec += time.perf_counter() - t_br0

            for idx, (n_obs, rew, term, trunc, info) in enumerate(raw_results):
                env = envs[idx]
                ep_rew[idx] += rew
                ep_len[idx] += 1
                delta_extra_life_pen += float(info.get("extra_life_penalty", 0.0))
                if abs(float(n_obs["ego"][0])) > 0.85 or abs(float(n_obs["ego"][1])) > 0.85:
                    wall_steps += 1
                    ep_wall_steps[idx] += 1
                cur_stars = int(info.get("stars", prev_stars[idx]))
                cur_lives = int(info.get("lives", prev_lives[idx]))
                cur_lvl = int(info.get("level", prev_level[idx]))
                if cur_stars > prev_stars[idx]:
                    delta_stars += cur_stars - prev_stars[idx]
                if cur_lives < prev_lives[idx]:
                    lost = prev_lives[idx] - cur_lives
                    delta_lives_lost += lost
                    ep_lives_lost[idx] += lost
                if cur_lvl > prev_level[idx]:
                    cleared_now = cur_lvl - prev_level[idx]
                    delta_levels_cleared += cleared_now
                    ep_levels_cleared[idx] += cleared_now
                prev_stars[idx] = cur_stars
                prev_lives[idx] = cur_lives
                prev_level[idx] = cur_lvl
                step_rews.append(rew)
                step_terms.append(float(term))
                step_truncs.append(float(trunc))

                if trunc and not term:
                    # Bootstrap value from the post-step observation before resetting.
                    b_ego = torch.from_numpy(n_obs["ego"]).to(device).view(1, 1, -1)
                    b_ent = torch.from_numpy(n_obs["entities"]).to(device).unsqueeze(0).unsqueeze(0)
                    b_msk = torch.from_numpy(n_obs["entity_mask"]).to(device).view(1, 1, -1)
                    b_sta = torch.from_numpy(n_obs["status"]).to(device).view(1, 1, -1)
                    b_val = agent(
                        b_ego,
                        b_ent,
                        h_in=h[:, idx : idx + 1, :],
                        status=b_sta,
                        entity_mask=b_msk,
                        role_id=role_t[idx : idx + 1],
                    )["value"].view(())
                    step_boot[idx] = b_val

                done = term or trunc
                prev_done[idx] = done
                if done:
                    ended_by = (
                        "victory" if info.get("victory") else "terminated" if term else "truncated"
                    )
                    ep_surv = 0.002 * ep_len[idx]
                    ep_wall_r = -0.08 * ep_wall_steps[idx]
                    ep_items_r = 0.6 * cur_stars
                    ep_lives_r = -0.6 * ep_lives_lost[idx]
                    ep_clear_r = 3.0 * ep_levels_cleared[idx]
                    ep_other_r = ep_rew[idx] - (
                        ep_surv + ep_wall_r + ep_items_r + ep_lives_r + ep_clear_r
                    )
                    completed_episodes.append(
                        {
                            "role": role,
                            "mode": info.get(
                                "mode", mode or ("campaign" if role == "campaign" else "endless")
                            ),
                            "seed": state.ep_seed[idx],
                            "start_level": ep_start_lvl[idx],
                            "end_level": int(
                                info.get("level", info.get("wave", ep_start_lvl[idx]))
                            ),
                            "length": ep_len[idx],
                            "ended_by": ended_by,
                            "reward": round(ep_rew[idx], 4),
                            "survive": round(ep_surv, 4),
                            "wall": round(ep_wall_r, 4),
                            "items_rew": round(ep_items_r, 4),
                            "lives_rew": round(ep_lives_r, 4),
                            "clear_rew": round(ep_clear_r, 4),
                            "approach_other": round(ep_other_r, 4),
                            "wall_pct": round(100.0 * ep_wall_steps[idx] / max(1, ep_len[idx]), 2),
                            "score": int(info.get("score", 0)),
                            "kills": int(info.get("kills", 0)),
                            "stars": cur_stars,
                            "bosses": int(info.get("bosses", 0)),
                            "lives": cur_lives,
                            "lives_lost": ep_lives_lost[idx],
                            "victory": bool(info.get("victory", False)),
                        }
                    )
                    ep_rew[idx] = 0.0
                    ep_len[idx] = 0
                    ep_wall_steps[idx] = 0
                    ep_lives_lost[idx] = 0
                    ep_levels_cleared[idx] = 0
                    prev_stars[idx] = 0
                    prev_lives[idx] = 3
                    next_lvl = level
                    if level_range is not None:
                        lo, hi = level_range
                        span = max(1, hi - lo + 1)
                        next_lvl = lo + ((ep_start_lvl[idx] - lo + 1) % span)
                    ep_start_lvl[idx] = (
                        next_lvl if next_lvl is not None else (1 if role == "campaign" else 76)
                    )
                    prev_level[idx] = ep_start_lvl[idx]
                    state.ep_num[idx] += 1
                    next_seed = episode_seed_for(
                        state.train_seed,
                        idx,
                        state.ep_num[idx],
                        fixed_reset_seed=state.fixed_reset_seed,
                    )
                    state.ep_seed[idx] = next_seed
                    n_obs, _ = env.reset(
                        seed=next_seed, role=role, mode=mode, level=next_lvl, max_steps=max_steps
                    )
                    h[:, idx, :] = 0.0
                next_obs_list.append(n_obs)

            egos.append(ego_t.squeeze(1))
            ents.append(ent_t.squeeze(1))
            masks.append(msk_t.squeeze(1))
            statuses.append(sta_t.squeeze(1))
            moves.append(move_a)
            fires.append(fire_a)
            dashes.append(dash_a)
            ions.append(ion_a)
            beams.append(beam_a)
            aims.append(aim_a)
            logps.append(logp)
            vals.append(out["value"].squeeze(1))
            rews.append(torch.tensor(step_rews, device=device, dtype=torch.float32))
            terms.append(torch.tensor(step_terms, device=device, dtype=torch.float32))
            truncs.append(torch.tensor(step_truncs, device=device, dtype=torch.float32))
            trunc_boots.append(step_boot)
            obs_list = next_obs_list

        last_ego = (
            torch.stack([torch.from_numpy(o["ego"]) for o in obs_list]).to(device).unsqueeze(1)
        )
        last_ent = (
            torch.stack([torch.from_numpy(o["entities"]) for o in obs_list]).to(device).unsqueeze(1)
        )
        last_msk = (
            torch.stack([torch.from_numpy(o["entity_mask"]) for o in obs_list])
            .to(device)
            .unsqueeze(1)
        )
        last_sta = (
            torch.stack([torch.from_numpy(o["status"]) for o in obs_list]).to(device).unsqueeze(1)
        )
        last_val = agent(
            last_ego, last_ent, h_in=h, status=last_sta, entity_mask=last_msk, role_id=role_t
        )["value"].squeeze(1)

    state.obs_list = obs_list
    state.h = h.detach()

    return {
        "ego": torch.stack(egos),  # [T, N, 16]
        "entities": torch.stack(ents),  # [T, N, 32, 8]
        "entity_mask": torch.stack(masks),  # [T, N, 32]
        "status": torch.stack(statuses),  # [T, N, 21]
        "h_start": torch.stack(h_starts),  # [T, N, H]
        "role_id": torch.full((steps_per_env, n_envs), role_val, dtype=torch.long, device=device),
        "move": torch.stack(moves),
        "fire": torch.stack(fires),
        "dash": torch.stack(dashes),
        "ion": torch.stack(ions),
        "beam": torch.stack(beams),
        "aim": torch.stack(aims),
        "old_logp": torch.stack(logps),
        "value": torch.stack(vals),
        "reward": torch.stack(rews),
        "terminated": torch.stack(terms),
        "truncated": torch.stack(truncs),
        "episode_start": torch.stack(ep_starts),
        "trunc_bootstrap": torch.stack(trunc_boots),
        "last_value": last_val,  # [N]
        "episodes": completed_episodes,
        "unavail_rates": {k: v / max(1, total_env_steps) for k, v in unavail_counts.items()},
        "timing": {
            "inference_sec": inference_sec,
            "bridge_wait_sec": bridge_wait_sec,
        },
        "reward_parts": {
            "total": float(torch.stack(rews).sum().item()),
            "survive": 0.002 * total_env_steps,
            "wall": -0.08 * wall_steps,
            "items": 0.6 * delta_stars,
            "lives_lost": -0.6 * delta_lives_lost,
            "extra_life_pen": delta_extra_life_pen,
            "level_cleared": 3.0 * delta_levels_cleared,
            "wall_pct": 100.0 * wall_steps / max(1, total_env_steps),
            "stars_collected": delta_stars,
        },
    }


def collect_rollout(
    env: ShooterGymEnv,
    agent: ShooterAgentGRU,
    steps: int,
    device: torch.device,
    seed: int | None = None,
    role: str = "campaign",
    mode: str | None = None,
    level: int | None = None,
    max_steps: int | None = None,
    aim_std: float = 0.25,
    use_action_masking: bool = True,
) -> dict[str, Any]:
    """Collect a single-environment rollout (delegates to ``collect_batched_rollout``)."""
    return collect_batched_rollout(
        [env],
        agent,
        steps_per_env=steps,
        device=device,
        seed=seed,
        role=role,
        mode=mode,
        level=level,
        max_steps=max_steps,
        aim_std=aim_std,
        use_action_masking=use_action_masking,
    )


def ppo_update(
    agent: ShooterAgentGRU,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, Any],
    cfg: ShooterPPOConfig,
) -> dict[str, float]:
    """Run clipped Recurrent PPO updates over ``[T, N, ...]`` rollouts with TBPTT."""
    adv, ret = compute_gae(
        batch["reward"],
        batch["value"],
        batch["terminated"],
        batch["truncated"],
        batch["last_value"],
        cfg.gamma,
        cfg.gae_lambda,
        trunc_bootstrap=batch.get("trunc_bootstrap"),
    )
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    agent.train()
    steps = batch["reward"].shape[0]
    chunk = max(1, min(cfg.tbptt_len, steps))
    starts = list(range(0, steps, chunk))

    last_loss = 0.0
    last_policy_loss = 0.0
    last_ent = 0.0
    last_clipfrac = 0.0
    last_grad_norm = 0.0
    kl_values: list[float] = []
    grad_norms: list[float] = []
    kl_exceeded = False
    head_diag = {
        "move_entropy": 0.0,
        "move_top1": 0.0,
        "aim_norm": 0.0,
        "fire_rate": 0.0,
        "dash_rate": 0.0,
        "ion_rate": 0.0,
        "beam_rate": 0.0,
        "value_loss": 0.0,
    }

    for _ in range(cfg.ppo_epochs):
        if kl_exceeded:
            break
        random.shuffle(starts)
        for s in starts:
            e = min(steps, s + chunk)
            # Transpose [chunk, N, ...] -> [N, chunk, ...] so batch=N, seq=chunk.
            ego_c = batch["ego"][s:e].transpose(0, 1)
            ent_c = batch["entities"][s:e].transpose(0, 1)
            msk_c = batch["entity_mask"][s:e].transpose(0, 1)
            sta_c = batch["status"][s:e].transpose(0, 1)
            done_c = batch["episode_start"][s:e].transpose(0, 1)
            role_c = batch["role_id"][s:e].transpose(0, 1)
            h_init = batch["h_start"][s].unsqueeze(0)  # [1, N, H]

            out = agent(
                ego_c,
                ent_c,
                h_in=h_init,
                status=sta_c,
                entity_mask=msk_c,
                done=done_c,
                role_id=role_c,
            )

            move_t = batch["move"][s:e].transpose(0, 1)
            fire_t = batch["fire"][s:e].transpose(0, 1)
            dash_t = batch["dash"][s:e].transpose(0, 1)
            ion_t = batch["ion"][s:e].transpose(0, 1)
            beam_t = batch["beam"][s:e].transpose(0, 1)
            aim_t = batch["aim"][s:e].transpose(0, 1)
            old_lp_c = batch["old_logp"][s:e].transpose(0, 1)
            old_v_c = batch["value"][s:e].transpose(0, 1)
            adv_c = adv[s:e].transpose(0, 1)
            ret_c = ret[s:e].transpose(0, 1)

            move_dist = Categorical(logits=out["move_logits"])
            fire_dist = Bernoulli(logits=out["fire_logit"])
            dash_dist = Bernoulli(logits=out["dash_logit"])
            ion_dist = Bernoulli(logits=out["ion_logit"])
            beam_dist = Bernoulli(logits=out["beam_logit"])
            aim_xy = out["aim_xy"]
            aim_dist = Normal(aim_xy, cfg.aim_std)

            if cfg.use_action_masking:
                avail = compute_action_masks(ego_c, sta_c, role_id=role_c)
                f_m = avail["fire"].float()
                d_m = avail["dash"].float()
                i_m = avail["ion"].float()
                b_m = avail["beam"].float()
            else:
                ones = torch.ones_like(fire_t)
                f_m = d_m = i_m = b_m = ones

            aim_active = compute_aim_active_mask(move_t, fire_t, role_id=role_c)

            new_logp = (
                move_dist.log_prob(move_t)
                + fire_dist.log_prob(fire_t) * f_m
                + dash_dist.log_prob(dash_t) * d_m
                + ion_dist.log_prob(ion_t) * i_m
                + beam_dist.log_prob(beam_t) * b_m
                + aim_dist.log_prob(aim_t).sum(dim=-1) * aim_active
            )

            ent_sum = (
                cfg.move_ent_scale * move_dist.entropy()
                + cfg.fire_ent_scale * fire_dist.entropy() * f_m
                + cfg.dash_ent_scale * dash_dist.entropy() * d_m
                + cfg.ion_ent_scale * ion_dist.entropy() * i_m
                + cfg.beam_ent_scale * beam_dist.entropy() * b_m
                + aim_dist.entropy().sum(dim=-1) * aim_active
            )
            entropy = ent_sum.mean()

            aim_reg = torch.tensor(0.0, device=ego_c.device)
            if cfg.aim_norm_reg > 0.0 and float(aim_active.sum().item()) > 0.0:
                aim_reg = (
                    cfg.aim_norm_reg
                    * (((aim_xy.norm(dim=-1) - 1.0) ** 2) * aim_active).sum()
                    / aim_active.sum().clamp(min=1.0)
                )

            log_ratio = new_logp - old_lp_c
            ratio = log_ratio.exp()
            kl_val = float(((ratio - 1.0) - log_ratio).mean().item())
            kl_values.append(kl_val)
            if kl_val > cfg.target_kl:
                kl_exceeded = True
                break
            last_clipfrac = float(((ratio - 1.0).abs() > cfg.clip_eps).float().mean().item())

            policy_loss = -torch.min(
                ratio * adv_c,
                ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_c,
            ).mean()

            v_pred = out["value"]
            v_clipped = old_v_c + (v_pred - old_v_c).clamp(-cfg.clip_eps, cfg.clip_eps)
            value_loss = 0.5 * torch.max(
                F.smooth_l1_loss(v_pred, ret_c), F.smooth_l1_loss(v_clipped, ret_c)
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
            grad_norm = torch.nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
            optimizer.step()

            last_loss = float(loss.item())
            last_policy_loss = float(policy_loss.item())
            last_ent = float(entropy.item())
            last_grad_norm = float(grad_norm.item())
            grad_norms.append(last_grad_norm)
            head_diag["move_entropy"] = float(move_dist.entropy().mean().item())
            head_diag["move_top1"] = float(move_dist.probs.max(dim=-1).values.mean().item())
            head_diag["aim_norm"] = float(aim_xy.norm(dim=-1).mean().item())
            head_diag["fire_rate"] = float(fire_dist.probs.mean().item())
            head_diag["dash_rate"] = float(dash_dist.probs.mean().item())
            head_diag["ion_rate"] = float(ion_dist.probs.mean().item())
            head_diag["beam_rate"] = float(beam_dist.probs.mean().item())
            head_diag["value_loss"] = float(value_loss.item())

    ev = _compute_explained_variance(batch["value"].reshape(-1), ret.reshape(-1))
    unavail = batch.get("unavail_rates", {})
    mean_kl = sum(kl_values) / max(1, len(kl_values))
    max_kl = max(kl_values) if kl_values else 0.0
    mean_gn = sum(grad_norms) / max(1, len(grad_norms))
    return {
        "ppo_loss": last_loss,
        "policy_loss": last_policy_loss,
        "policy_entropy": last_ent,
        "kl": mean_kl,
        "kl_max": max_kl,
        "kl_early_stopped": 1.0 if kl_exceeded else 0.0,
        "minibatches_used": float(len(kl_values)),
        "clip_fraction": last_clipfrac,
        "explained_variance": ev,
        "grad_norm": mean_gn,
        "mean_reward": float(batch["reward"].sum().item()),
        "fire_unavail_rate": float(unavail.get("fire", 0.0)),
        "dash_unavail_rate": float(unavail.get("dash", 0.0)),
        "ion_unavail_rate": float(unavail.get("ion", 0.0)),
        "beam_unavail_rate": float(unavail.get("beam", 0.0)),
        **head_diag,
    }


def export_shooter_onnx(
    agent: ShooterAgentGRU,
    out_path: Path,
    dtype: torch.dtype = torch.float32,
) -> Path:
    """Export single-step stateless ONNX graph (v2 contract with status, role_id, ion, beam)."""
    export_agent = ShooterAgentGRU(agent.cfg).to(dtype=dtype).eval()
    export_agent.load_state_dict(
        {k: v.detach().cpu().to(dtype=dtype) for k, v in agent.state_dict().items()}
    )
    wrapper = ShooterAgentOnnxWrapper(export_agent).eval()
    c = agent.cfg
    ego = torch.zeros(1, c.ego_dim, dtype=dtype)
    entities = torch.zeros(1, c.max_entities, c.entity_dim, dtype=dtype)
    status = torch.zeros(1, c.status_dim, dtype=dtype)
    role_id = torch.zeros(1, dtype=torch.int64)
    h_in = torch.zeros(1, 1, c.hidden_dim, dtype=dtype)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (ego, entities, status, role_id, h_in),
        str(out_path),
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
    return out_path
