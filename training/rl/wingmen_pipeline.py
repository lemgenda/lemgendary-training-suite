"""Wingmen (berserker, sentinel, pirate) BC collector, BC trainer, and held-out evaluator."""

from __future__ import annotations

import json
import random
import statistics
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from models.shooter_agent import (
    ROLE_TO_ID,
    WINGMAN_ROLES,
    ShooterAgentGRU,
    compute_action_masks,
    compute_aim_active_mask,
)
from training.envs.shooter_gym_env import ShooterGymEnv
from training.rl.eval_shooter import MOVE_TEMPERATURE, pick_move_t05

WINGMAN_EVAL_LEVELS: tuple[int, ...] = (76, 91, 106, 121, 151)
WINGMAN_HELDOUT_SEEDS: tuple[int, ...] = tuple(range(30001, 30101))  # 100 calls/role
CAMPAIGN_FORGETTING_CI_FLOOR: float = -0.05
WINGMAN_DESTROYED_MARGIN_PP: float = 10.0
CAMPAIGN_BC_MIX_SHARE: float = 0.25
RESERVED_SEED_RANGES: tuple[tuple[int, int], ...] = (
    (10001, 10020),
    (20001, 20005),
    (30001, 30100),
)


def is_reserved_seed(seed: int) -> bool:
    """Return True if ``seed`` falls in any held-out or validation seed range."""
    return any(lo <= seed <= hi for lo, hi in RESERVED_SEED_RANGES)


def collect_rules_demonstrations(
    env: ShooterGymEnv,
    roles: tuple[str, ...] = WINGMAN_ROLES,
    levels: tuple[int, ...] = WINGMAN_EVAL_LEVELS,
    episodes_per_role: int = 10,
    base_seed: int = 50001,
    out_jsonl: Path | None = None,
) -> list[dict[str, Any]]:
    """Collect ``(obs_before, info.action)`` teacher labels using ``pilot='rules'``."""
    records: list[dict[str, Any]] = []
    seed_cursor = base_seed
    noop = {"move_dir": 0, "aim_x": 1.0, "aim_y": 0.0, "fire": 0, "dash": 0, "ion": 0, "beam": 0}

    for role in roles:
        for ep_i in range(episodes_per_role):
            while is_reserved_seed(seed_cursor):
                seed_cursor += 1
            seed = seed_cursor
            seed_cursor += 1
            lvl = levels[ep_i % len(levels)]
            obs, _ = env.reset(seed=seed, role=role, mode="endless", level=lvl, pilot="rules")
            while True:
                next_obs, rew, term, trunc, info = env.step(noop)
                label = info.get("action")
                if isinstance(label, dict):
                    records.append(
                        {
                            "role": role,
                            "level": lvl,
                            "seed": seed,
                            "obs": {
                                "ego": obs["ego"].tolist(),
                                "entities": obs["entities"].tolist(),
                                "entity_mask": obs["entity_mask"].tolist(),
                                "status": obs["status"].tolist(),
                            },
                            "action": label,
                            "reward": float(rew),
                            "done": term or trunc,
                        }
                    )
                obs = next_obs
                if term or trunc:
                    break

    if out_jsonl is not None:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        out_jsonl.write_text(
            "\n".join(json.dumps(r, separators=(",", ":")) for r in records) + "\n",
            encoding="utf-8",
        )
    return records


def collect_campaign_self_demonstrations(
    env: ShooterGymEnv,
    teacher_model: ShooterAgentGRU,
    levels: tuple[int, ...] = tuple(range(1, 16)),
    episodes: int = 30,
    base_seed: int = 60001,
    device: torch.device | None = None,
) -> list[dict[str, Any]]:
    """Collect campaign self-distillation steps from the Part 2 checkpoint (for 25% BC mix)."""
    dev = device or torch.device("cpu")
    teacher_model.to(dev).eval()
    role_t = torch.tensor([[ROLE_TO_ID["campaign"]]], dtype=torch.long, device=dev)
    records: list[dict[str, Any]] = []
    seed_cursor = base_seed

    for ep_i in range(episodes):
        while is_reserved_seed(seed_cursor):
            seed_cursor += 1
        sd = seed_cursor
        seed_cursor += 1
        lvl = levels[ep_i % len(levels)]
        rng = random.Random(sd * 997 + 13)
        obs, _ = env.reset(seed=sd, role="campaign", mode="campaign", level=lvl)
        h = torch.zeros(1, 1, teacher_model.cfg.hidden_dim, device=dev)
        while True:
            ego_t = torch.from_numpy(obs["ego"]).to(dev).view(1, 1, -1)
            ent_t = torch.from_numpy(obs["entities"]).to(dev).unsqueeze(0).unsqueeze(0)
            sta_t = torch.from_numpy(obs["status"]).to(dev).view(1, 1, -1)
            with torch.no_grad():
                out = teacher_model(ego_t, ent_t, h_in=h, status=sta_t, role_id=role_t)
                h = out["h_out"]
                avail = compute_action_masks(
                    ego_t.squeeze(1), sta_t.squeeze(1), role_id=role_t.squeeze(1)
                )
            logits = out["move_logits"].squeeze(0).squeeze(0).cpu().numpy()
            aim_xy = out["aim_xy"].squeeze(0).squeeze(0).cpu().numpy()
            act = {
                "move_dir": pick_move_t05(logits, rng, MOVE_TEMPERATURE),
                "aim_x": float(aim_xy[0]),
                "aim_y": float(aim_xy[1]),
                "fire": int(float(out["fire_logit"].item()) > 0.0 and bool(avail["fire"].item())),
                "dash": int(float(out["dash_logit"].item()) > 0.0 and bool(avail["dash"].item())),
                "ion": int(float(out["ion_logit"].item()) > 0.0 and bool(avail["ion"].item())),
                "beam": int(float(out["beam_logit"].item()) > 0.0 and bool(avail["beam"].item())),
            }
            next_obs, rew, term, trunc, _ = env.step(act)
            records.append(
                {
                    "role": "campaign",
                    "level": lvl,
                    "seed": sd,
                    "obs": {
                        "ego": obs["ego"].tolist(),
                        "entities": obs["entities"].tolist(),
                        "entity_mask": obs["entity_mask"].tolist(),
                        "status": obs["status"].tolist(),
                    },
                    "action": act,
                    "reward": float(rew),
                    "done": term or trunc,
                }
            )
            obs = next_obs
            if term or trunc:
                break
    return records


def train_wingmen_bc(
    model: ShooterAgentGRU,
    records: list[dict[str, Any]],
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 3e-4,
    device: torch.device | None = None,
) -> float:
    """Behavioural cloning warm-start on ``pilot='rules'`` wingman demonstrations."""
    if not records:
        return 0.0
    dev = device or torch.device("cpu")
    model.to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-5)

    ego = torch.tensor([r["obs"]["ego"] for r in records], dtype=torch.float32, device=dev)
    ent = torch.tensor([r["obs"]["entities"] for r in records], dtype=torch.float32, device=dev)
    msk = torch.tensor([r["obs"]["entity_mask"] for r in records], dtype=torch.float32, device=dev)
    sta = torch.tensor([r["obs"]["status"] for r in records], dtype=torch.float32, device=dev)
    rid = torch.tensor(
        [ROLE_TO_ID.get(str(r["role"]), 7) for r in records], dtype=torch.long, device=dev
    )
    move_t = torch.tensor(
        [int(r["action"].get("move_dir", 0)) for r in records], dtype=torch.long, device=dev
    )
    aim_t = torch.tensor(
        [
            [float(r["action"].get("aim_x", 0.0)), float(r["action"].get("aim_y", 0.0))]
            for r in records
        ],
        dtype=torch.float32,
        device=dev,
    )
    fire_t = torch.tensor(
        [float(r["action"].get("fire", 0)) for r in records], dtype=torch.float32, device=dev
    )
    ion_t = torch.tensor(
        [float(r["action"].get("ion", 0)) for r in records], dtype=torch.float32, device=dev
    )
    beam_t = torch.tensor(
        [float(r["action"].get("beam", 0)) for r in records], dtype=torch.float32, device=dev
    )

    n = len(records)
    last_loss = 0.0
    for _ in range(epochs):
        perm = torch.randperm(n, device=dev)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            out = model(
                ego[idx].unsqueeze(1),
                ent[idx].unsqueeze(1),
                status=sta[idx].unsqueeze(1),
                entity_mask=msk[idx].unsqueeze(1),
                role_id=rid[idx].unsqueeze(1),
            )
            avail = compute_action_masks(ego[idx], sta[idx], role_id=rid[idx])
            loss_move = F.cross_entropy(out["move_logits"].squeeze(1), move_t[idx])
            aim_m = compute_aim_active_mask(move_t[idx], fire_t[idx], role_id=rid[idx])
            aim_sq = ((out["aim_xy"].squeeze(1) - aim_t[idx]) ** 2).mean(dim=-1)
            loss_aim = (aim_sq * aim_m).sum() / aim_m.sum().clamp(min=1.0)
            loss_fire = F.binary_cross_entropy_with_logits(
                out["fire_logit"].squeeze(1), fire_t[idx]
            )
            ion_m = avail["ion"].float()
            beam_m = avail["beam"].float()
            loss_ion = (
                F.binary_cross_entropy_with_logits(
                    out["ion_logit"].squeeze(1), ion_t[idx], reduction="none"
                )
                * ion_m
            ).sum() / ion_m.sum().clamp(min=1.0)
            loss_beam = (
                F.binary_cross_entropy_with_logits(
                    out["beam_logit"].squeeze(1), beam_t[idx], reduction="none"
                )
                * beam_m
            ).sum() / beam_m.sum().clamp(min=1.0)
            loss = loss_move + loss_aim + loss_fire + loss_ion + loss_beam
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last_loss = float(loss.item())
    return last_loss


def eval_wingmen(
    env: ShooterGymEnv,
    model: ShooterAgentGRU | None,
    roles: tuple[str, ...] = WINGMAN_ROLES,
    levels: tuple[int, ...] = WINGMAN_EVAL_LEVELS,
    seeds: tuple[int, ...] = WINGMAN_HELDOUT_SEEDS,
    device: torch.device | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate a wingman model (or ``pilot='rules'`` when ``model is None``) on held-out calls."""
    dev = device or torch.device("cpu")
    if model is not None:
        model.to(dev).eval()
    noop = {"move_dir": 0, "aim_x": 1.0, "aim_y": 0.0, "fire": 0, "dash": 0, "ion": 0, "beam": 0}
    summary: dict[str, dict[str, float]] = {}

    for role in roles:
        rews, destroyed_l, dmg_l, kills_l, blk_l, hull_l, col_l = [], [], [], [], [], [], []
        role_t = torch.tensor([[ROLE_TO_ID[role]]], dtype=torch.long, device=dev)
        for idx, sd in enumerate(seeds):
            lvl = levels[idx % len(levels)]
            rng = random.Random(sd * 997 + 13)
            pilot_arg = "rules" if model is None else None
            obs, _ = env.reset(seed=sd, role=role, mode="endless", level=lvl, pilot=pilot_arg)
            h = torch.zeros(1, 1, model.cfg.hidden_dim, device=dev) if model is not None else None
            ep_rew = 0.0
            last_info: dict[str, Any] = {}
            while True:
                if model is None:
                    act = noop
                else:
                    ego_t = torch.from_numpy(obs["ego"]).to(dev).view(1, 1, -1)
                    ent_t = torch.from_numpy(obs["entities"]).to(dev).unsqueeze(0).unsqueeze(0)
                    sta_t = torch.from_numpy(obs["status"]).to(dev).view(1, 1, -1)
                    with torch.no_grad():
                        out = model(ego_t, ent_t, h_in=h, status=sta_t, role_id=role_t)
                        h = out["h_out"]
                        avail = compute_action_masks(
                            ego_t.squeeze(1), sta_t.squeeze(1), role_id=role_t.squeeze(1)
                        )
                    logits = out["move_logits"].squeeze(0).squeeze(0).cpu().numpy()
                    aim_xy = out["aim_xy"].squeeze(0).squeeze(0).cpu().numpy()
                    act = {
                        "move_dir": pick_move_t05(logits, rng, MOVE_TEMPERATURE),
                        "aim_x": float(aim_xy[0]),
                        "aim_y": float(aim_xy[1]),
                        "fire": int(
                            float(out["fire_logit"].item()) > 0.0 and bool(avail["fire"].item())
                        ),
                        "dash": 0,
                        "ion": int(
                            float(out["ion_logit"].item()) > 0.0 and bool(avail["ion"].item())
                        ),
                        "beam": int(
                            float(out["beam_logit"].item()) > 0.0 and bool(avail["beam"].item())
                        ),
                    }
                obs, rew, term, trunc, info = env.step(act)
                ep_rew += rew
                last_info = info
                if term or trunc:
                    break
            rews.append(ep_rew)
            destroyed_l.append(1.0 if last_info.get("destroyed") else 0.0)
            dmg_l.append(float(last_info.get("damage", 0.0)))
            kills_l.append(float(last_info.get("kills", 0.0)))
            blk_l.append(float(last_info.get("blocked", 0.0)))
            hull_l.append(float(last_info.get("playerHull", 0.0)))
            col_l.append(float(last_info.get("collected", 0.0)))

        row: dict[str, float] = {
            "n_calls": float(len(seeds)),
            "med_reward": round(float(statistics.median(rews)), 4),
            "mean_reward": round(float(statistics.mean(rews)), 4),
            "destroyed_pct": round(100.0 * float(statistics.mean(destroyed_l)), 2),
        }
        if role == "berserker":
            row["mean_damage"] = round(float(statistics.mean(dmg_l)), 2)
            row["mean_kills"] = round(float(statistics.mean(kills_l)), 2)
        elif role == "sentinel":
            row["mean_blocked"] = round(float(statistics.mean(blk_l)), 2)
            row["mean_player_hull"] = round(float(statistics.mean(hull_l)), 3)
        elif role == "pirate":
            row["mean_collected"] = round(float(statistics.mean(col_l)), 2)
        summary[role] = row
    return summary
