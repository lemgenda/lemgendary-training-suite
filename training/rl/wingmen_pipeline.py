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


def _split_bc_episodes(records: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group sequential BC records into contiguous episodes using done/metadata boundaries."""
    episodes: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    prev_key: tuple[Any, Any, Any] | None = None
    for rec in records:
        key = (rec.get("role"), rec.get("level"), rec.get("seed"))
        if current and key != prev_key:
            episodes.append(current)
            current = []
        current.append(rec)
        prev_key = key
        if rec.get("done"):
            episodes.append(current)
            current = []
            prev_key = None
    if current:
        episodes.append(current)
    return episodes


def _compute_bc_fire_mask(
    ego: torch.Tensor,
    status: torch.Tensor,
    role_id: torch.Tensor,
) -> torch.Tensor:
    """Return fire mask for BC that keeps held-fire steps during gun cooldown.

    Unlike PPO (which masks ticks with ``ego[8] > 0`` because a shot cannot
    trigger on cooldown), ``pilot='rules'`` holds ``fire=1`` continuously across
    cooldown ticks. Masking on ``ego[8] <= 1e-6`` drops 87-99% of positive
    teacher labels.
    """
    is_berserker_recharging = (role_id == 7) & (ego[..., 9] > 0.5)
    return (status[..., 6] > 0.5) & (ego[..., 11] > 1e-6) & ~is_berserker_recharging


def _compute_role_pos_weights(
    records: list[dict[str, Any]],
    num_roles: int,
    max_weight: float = 4.0,
) -> dict[str, torch.Tensor]:
    """Compute bounded per-role BCE ``pos_weight`` tensors for fire, ion, and beam heads."""
    pos = {k: torch.zeros(num_roles, dtype=torch.float32) for k in ("fire", "ion", "beam")}
    neg = {k: torch.zeros(num_roles, dtype=torch.float32) for k in ("fire", "ion", "beam")}
    for rec in records:
        rid = ROLE_TO_ID.get(str(rec["role"]), 7)
        if not 0 <= rid < num_roles:
            continue
        ego = torch.tensor(rec["obs"]["ego"], dtype=torch.float32)
        sta = torch.tensor(rec["obs"]["status"], dtype=torch.float32)
        rid_t = torch.tensor(rid, dtype=torch.long)
        avail = compute_action_masks(ego, sta, role_id=rid_t)
        avail["fire"] = _compute_bc_fire_mask(ego, sta, rid_t)
        act = rec["action"]
        for head in ("fire", "ion", "beam"):
            if not bool(avail[head].item()):
                continue
            if float(act.get(head, 0)) > 0.5:
                pos[head][rid] += 1.0
            else:
                neg[head][rid] += 1.0
    weights: dict[str, torch.Tensor] = {}
    for head in ("fire", "ion", "beam"):
        w = torch.ones(num_roles, dtype=torch.float32)
        for rid in range(num_roles):
            p = float(pos[head][rid].item())
            ng = float(neg[head][rid].item())
            if p > 0.0 and ng > 0.0:
                w[rid] = max(1.0, min(max_weight, ng / p))
        weights[head] = w
    return weights


def _pack_episode_chunk(
    chunk_eps: list[list[dict[str, Any]]],
    start: int,
    seq_len: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Pack a batch of episode slices ``[start : start + seq_len]`` with a valid mask."""
    batch_size = len(chunk_eps)
    width = max(1, min(seq_len, max(len(ep) - start for ep in chunk_eps)))
    ego = torch.zeros(batch_size, width, 16, dtype=torch.float32, device=device)
    ent = torch.zeros(batch_size, width, 32, 8, dtype=torch.float32, device=device)
    msk = torch.zeros(batch_size, width, 32, dtype=torch.float32, device=device)
    sta = torch.zeros(batch_size, width, 21, dtype=torch.float32, device=device)
    rid = torch.zeros(batch_size, width, dtype=torch.long, device=device)
    move = torch.zeros(batch_size, width, dtype=torch.long, device=device)
    aim = torch.zeros(batch_size, width, 2, dtype=torch.float32, device=device)
    fire = torch.zeros(batch_size, width, dtype=torch.float32, device=device)
    ion = torch.zeros(batch_size, width, dtype=torch.float32, device=device)
    beam = torch.zeros(batch_size, width, dtype=torch.float32, device=device)
    valid = torch.zeros(batch_size, width, dtype=torch.float32, device=device)

    for b_i, ep in enumerate(chunk_eps):
        sl = ep[start : start + width]
        if not sl:
            continue
        length = len(sl)
        ego[b_i, :length] = torch.tensor([r["obs"]["ego"] for r in sl], dtype=torch.float32)
        ent[b_i, :length] = torch.tensor([r["obs"]["entities"] for r in sl], dtype=torch.float32)
        msk[b_i, :length] = torch.tensor(
            [r["obs"]["entity_mask"] for r in sl], dtype=torch.float32
        )
        sta[b_i, :length] = torch.tensor([r["obs"]["status"] for r in sl], dtype=torch.float32)
        rid[b_i, :length] = torch.tensor(
            [ROLE_TO_ID.get(str(r["role"]), 7) for r in sl], dtype=torch.long
        )
        move[b_i, :length] = torch.tensor(
            [int(r["action"].get("move_dir", 0)) for r in sl], dtype=torch.long
        )
        aim[b_i, :length] = torch.tensor(
            [
                [float(r["action"].get("aim_x", 0.0)), float(r["action"].get("aim_y", 0.0))]
                for r in sl
            ],
            dtype=torch.float32,
        )
        fire[b_i, :length] = torch.tensor(
            [float(r["action"].get("fire", 0)) for r in sl], dtype=torch.float32
        )
        ion[b_i, :length] = torch.tensor(
            [float(r["action"].get("ion", 0)) for r in sl], dtype=torch.float32
        )
        beam[b_i, :length] = torch.tensor(
            [float(r["action"].get("beam", 0)) for r in sl], dtype=torch.float32
        )
        valid[b_i, :length] = 1.0

    batch = {
        "ego": ego,
        "ent": ent,
        "msk": msk,
        "sta": sta,
        "rid": rid,
        "move": move,
        "aim": aim,
        "fire": fire,
        "ion": ion,
        "beam": beam,
    }
    return batch, valid


def _masked_bce_weighted(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    role_ids: torch.Tensor,
    role_pos_weights: torch.Tensor,
) -> torch.Tensor:
    """Compute masked BCE loss with per-role positive class weighting."""
    raw = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pw = role_pos_weights[role_ids]
    w = torch.where(targets > 0.5, pw, torch.ones_like(pw))
    return (raw * w * mask).sum() / mask.sum().clamp(min=1.0)


def train_wingmen_bc(
    model: ShooterAgentGRU,
    records: list[dict[str, Any]],
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 3e-4,
    device: torch.device | None = None,
    seq_len: int = 64,
    max_pos_weight: float = 4.0,
) -> float:
    """Sequence-unrolled GRU behavioural cloning with masked, weighted weapon losses.

    Groups records into contiguous episodes, unrolls the GRU across ``seq_len``
    truncated-BPTT chunks while carrying ``h_out.detach()`` forward within each
    episode, masks ``fire`` / ``ion`` / ``beam`` losses by availability, and
    applies bounded per-role ``pos_weight`` to avoid latching rare weapons off.
    """
    if not records:
        return 0.0
    dev = device or torch.device("cpu")
    model.to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-5)

    episodes = _split_bc_episodes(records)
    pos_w_cpu = _compute_role_pos_weights(
        records, num_roles=model.cfg.num_roles, max_weight=max_pos_weight
    )
    pos_w = {k: v.to(dev) for k, v in pos_w_cpu.items()}
    batch_eps = max(1, min(len(episodes), max(1, batch_size // max(1, seq_len) * 8)))

    last_loss = 0.0
    ep_order = list(range(len(episodes)))
    rng = random.Random(42)
    for _ in range(epochs):
        rng.shuffle(ep_order)
        for ep_start in range(0, len(ep_order), batch_eps):
            grp_eps = [episodes[i] for i in ep_order[ep_start : ep_start + batch_eps]]
            max_len = max(len(ep) for ep in grp_eps)
            h_state = torch.zeros(1, len(grp_eps), model.cfg.hidden_dim, device=dev)
            for t0 in range(0, max_len, seq_len):
                batch, valid = _pack_episode_chunk(grp_eps, t0, seq_len, dev)
                out = model(
                    batch["ego"],
                    batch["ent"],
                    h_in=h_state,
                    status=batch["sta"],
                    entity_mask=batch["msk"],
                    role_id=batch["rid"],
                )
                h_state = out["h_out"].detach()
                avail = compute_action_masks(batch["ego"], batch["sta"], role_id=batch["rid"])
                fire_mask = _compute_bc_fire_mask(batch["ego"], batch["sta"], batch["rid"])
                move_ce = F.cross_entropy(
                    out["move_logits"].reshape(-1, out["move_logits"].shape[-1]),
                    batch["move"].reshape(-1),
                    reduction="none",
                ).reshape_as(valid)
                loss_move = (move_ce * valid).sum() / valid.sum().clamp(min=1.0)
                aim_m = (
                    compute_aim_active_mask(batch["move"], batch["fire"], role_id=batch["rid"])
                    * valid
                )
                aim_sq = ((out["aim_xy"] - batch["aim"]) ** 2).mean(dim=-1)
                loss_aim = (aim_sq * aim_m).sum() / aim_m.sum().clamp(min=1.0)
                loss_fire = _masked_bce_weighted(
                    out["fire_logit"],
                    batch["fire"],
                    fire_mask.float() * valid,
                    batch["rid"],
                    pos_w["fire"],
                )
                loss_ion = _masked_bce_weighted(
                    out["ion_logit"],
                    batch["ion"],
                    avail["ion"].float() * valid,
                    batch["rid"],
                    pos_w["ion"],
                )
                loss_beam = _masked_bce_weighted(
                    out["beam_logit"],
                    batch["beam"],
                    avail["beam"].float() * valid,
                    batch["rid"],
                    pos_w["beam"],
                )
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
