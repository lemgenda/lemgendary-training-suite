"""Resumable Part 2 orchestrator for StarEaterRetro campaign L1-L15 (S2 fixed profile)."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from models.shooter_agent import (
    ROLE_TO_ID,
    ShooterAgentConfig,
    ShooterAgentGRU,
    compute_action_masks,
)
from training.envs.shooter_gym_env import (
    ShooterEnvConfig,
    ShooterGymEnv,
    bridge_command_for_mode,
)
from training.rl.eval_shooter import MOVE_TEMPERATURE, pick_move_t05

STAR_LEVELS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 13, 14)
MINI_BOSS_LEVELS: tuple[int, ...] = (7, 11)
BIG_BOSS_LEVELS: tuple[int, ...] = (15,)
ALL_LEVELS: tuple[int, ...] = tuple(range(1, 16))
HELDOUT_SEEDS: tuple[int, ...] = tuple(range(10001, 10021))
VAL_SEEDS_STR = "20001,20002,20003,20004,20005"

RECIPES: tuple[tuple[str, float, float], ...] = (
    ("A", 0.99, 0.0),
    ("B", 0.997, 0.0),
    ("C", 0.99, -1.65),
)


def git_head(bridge_cwd: str) -> str:
    """Return current git HEAD commit hash of the game repository."""
    res = subprocess.run(
        ["git", "-C", bridge_cwd, "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def _classify_cause(obs: dict[str, np.ndarray]) -> str:
    entities = obs["entities"]
    mask = obs["entity_mask"]
    best_d = 999.0
    best_c = "unknown"
    for i in range(len(mask)):
        if mask[i] < 0.5:
            continue
        dx, dy, _, _, t0, t1, a, b = entities[i]
        d = math.hypot(float(dx), float(dy))
        if t0 > 0.5 and abs(t1) < 0.5:
            c = "boss" if a > 1.0 else "contact"
        elif abs(t0) < 0.5 and t1 > 0.5:
            c = "beam_or_hazard" if b <= 0.0 else "projectile"
        else:
            continue
        if d < best_d:
            best_d = d
            best_c = c
    return best_c


def _boss_hp_sum(obs: dict[str, np.ndarray]) -> float | None:
    """Sum remaining boss health shares (col6 - 1.0) across visible boss rows."""
    entities = obs["entities"]
    mask = obs["entity_mask"]
    total = 0.0
    found = False
    for i in range(len(mask)):
        if mask[i] < 0.5:
            continue
        if entities[i, 4] > 0.5 and abs(entities[i, 5]) < 0.5 and entities[i, 6] > 1.0:
            total += max(0.0, float(entities[i, 6]) - 1.0)
            found = True
    return total if found else None


def paired_bootstrap_ci(
    vals_x: list[float], vals_y: list[float], n_boot: int = 10000, seed: int = 42
) -> tuple[float, float, float]:
    """Return ``(mean_diff, ci_lo_95, ci_hi_95)`` for paired ``(X - Y)``."""
    diffs = np.asarray(vals_x, dtype=np.float64) - np.asarray(vals_y, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diffs.mean()), float(lo), float(hi)


def eval_checkpoint_l15(
    name: str,
    ckpt_path: Path,
    bridge_cwd: str,
    levels: tuple[int, ...] = ALL_LEVELS,
    seeds: tuple[int, ...] = HELDOUT_SEEDS,
    max_steps: int = 10800,
    n_workers: int = 12,
) -> dict[str, Any]:
    """Run batched held-out evaluation across ``levels x seeds`` with boss metrics."""
    commit_start = git_head(bridge_cwd)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ShooterAgentGRU(ShooterAgentConfig()).to(device).eval()
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

    tasks = [(lvl, sd) for lvl in levels for sd in seeds]
    k = max(1, min(n_workers, len(tasks)))
    envs = [
        ShooterGymEnv(
            cfg=ShooterEnvConfig(bridge_mode="real", max_steps=max_steps),
            bridge_cmd=bridge_command_for_mode("real"),
            bridge_cwd=bridge_cwd,
        )
        for _ in range(k)
    ]
    role_val = ROLE_TO_ID["campaign"]
    runs_by_key: dict[tuple[int, int], dict[str, Any]] = {}

    try:
        next_idx = 0
        active: list[int] = []
        slot_task: list[tuple[int, int] | None] = [None] * k
        slot_obs: list[dict[str, Any] | None] = [None] * k
        slot_rng: list[random.Random | None] = [None] * k
        slot_len = [0] * k
        slot_lives = [3] * k
        slot_causes: list[list[str]] = [[] for _ in range(k)]
        slot_boss_init: list[float | None] = [None] * k
        slot_boss_min: list[float | None] = [None] * k
        h_all = torch.zeros(1, k, model.cfg.hidden_dim, device=device)

        for slot in range(k):
            lvl, sd = tasks[next_idx]
            next_idx += 1
            obs_i, _ = envs[slot].reset(
                seed=sd, role="campaign", mode="campaign", level=lvl, max_steps=max_steps
            )
            slot_task[slot] = (lvl, sd)
            slot_obs[slot] = obs_i
            slot_rng[slot] = random.Random(sd * 997 + 13)
            active.append(slot)

        with torch.no_grad():
            while active:
                active_obs = [slot_obs[s] for s in active if slot_obs[s] is not None]
                bsz = len(active)
                ego_b = (
                    torch.stack([torch.from_numpy(o["ego"]) for o in active_obs])
                    .to(device)
                    .unsqueeze(1)
                )
                ent_b = (
                    torch.stack([torch.from_numpy(o["entities"]) for o in active_obs])
                    .to(device)
                    .unsqueeze(1)
                )
                sta_b = (
                    torch.stack([torch.from_numpy(o["status"]) for o in active_obs])
                    .to(device)
                    .unsqueeze(1)
                )
                role_b = torch.full((bsz, 1), role_val, dtype=torch.long, device=device)
                out = model(ego_b, ent_b, h_in=h_all[:, active, :], status=sta_b, role_id=role_b)
                h_out = out["h_out"]
                avail = compute_action_masks(ego_b.squeeze(1), sta_b.squeeze(1))
                logits_np = out["move_logits"].squeeze(1).cpu().numpy()
                aim_np = out["aim_xy"].squeeze(1).cpu().numpy()
                fire_np = (out["fire_logit"].squeeze(1) > 0.0) & avail["fire"]
                dash_np = (out["dash_logit"].squeeze(1) > 0.0) & avail["dash"]
                ion_np = (out["ion_logit"].squeeze(1) > 0.0) & avail["ion"]
                beam_np = (out["beam_logit"].squeeze(1) > 0.0) & avail["beam"]

                for j, s in enumerate(active):
                    h_all[:, s, :] = h_out[:, j, :]
                    rng_s = slot_rng[s]
                    if rng_s is None:
                        raise RuntimeError("Missing RNG")
                    envs[s].send_step(
                        {
                            "move_dir": pick_move_t05(logits_np[j], rng_s, MOVE_TEMPERATURE),
                            "aim_x": float(aim_np[j, 0]),
                            "aim_y": float(aim_np[j, 1]),
                            "fire": int(bool(fire_np[j].item())),
                            "dash": int(bool(dash_np[j].item())),
                            "ion": int(bool(ion_np[j].item())),
                            "beam": int(bool(beam_np[j].item())),
                        }
                    )

                still_active: list[int] = []
                for s in active:
                    prev_o = slot_obs[s]
                    n_obs, _, term, trunc, info = envs[s].recv_step()
                    slot_len[s] += 1
                    cur_lives = int(info.get("lives", slot_lives[s]))
                    if cur_lives < slot_lives[s] and prev_o is not None:
                        slot_causes[s].extend(
                            [_classify_cause(prev_o)] * (slot_lives[s] - cur_lives)
                        )
                    slot_lives[s] = cur_lives
                    bhp = _boss_hp_sum(n_obs)
                    if bhp is not None:
                        if slot_boss_init[s] is None or bhp > slot_boss_init[s]:
                            slot_boss_init[s] = bhp
                        if slot_boss_min[s] is None or bhp < slot_boss_min[s]:
                            slot_boss_min[s] = bhp
                    if term or trunc:
                        t_info = slot_task[s]
                        if t_info is None:
                            raise RuntimeError("Missing task")
                        lvl_s, sd_s = t_info
                        end_lvl = int(info.get("level", lvl_s))
                        bosses_beaten = int(info.get("bosses", 0))
                        cleared = max(0, end_lvl - lvl_s)
                        if lvl_s in (7, 11, 15) and cleared == 0 and bool(info.get("victory")):
                            cleared = 1
                        req_bosses = 2 if lvl_s == 11 else (1 if lvl_s in (7, 15) else 0)
                        boss_beaten = int(
                            (cleared >= 1) or (req_bosses > 0 and bosses_beaten >= req_bosses)
                        )
                        if boss_beaten:
                            hp_removed = 1.0
                        elif (
                            slot_boss_init[s]
                            and slot_boss_init[s] > 0.0
                            and slot_boss_min[s] is not None
                        ):
                            hp_removed = max(
                                0.0, min(1.0, 1.0 - slot_boss_min[s] / slot_boss_init[s])
                            )
                        else:
                            hp_removed = 0.0
                        runs_by_key[(lvl_s, sd_s)] = {
                            "level": lvl_s,
                            "seed": sd_s,
                            "cleared": cleared,
                            "items": int(info.get("stars", 0)),
                            "boss_beaten": boss_beaten,
                            "boss_hp_removed": round(hp_removed, 4),
                            "surv_sec": round(slot_len[s] / 60.0, 2),
                            "causes": list(slot_causes[s]),
                        }
                        if next_idx < len(tasks):
                            lvl_n, sd_n = tasks[next_idx]
                            next_idx += 1
                            obs_n, _ = envs[s].reset(
                                seed=sd_n,
                                role="campaign",
                                mode="campaign",
                                level=lvl_n,
                                max_steps=max_steps,
                            )
                            slot_task[s] = (lvl_n, sd_n)
                            slot_obs[s] = obs_n
                            slot_rng[s] = random.Random(sd_n * 997 + 13)
                            slot_len[s] = 0
                            slot_lives[s] = 3
                            slot_causes[s] = []
                            slot_boss_init[s] = None
                            slot_boss_min[s] = None
                            h_all[:, s, :] = 0.0
                            still_active.append(s)
                        else:
                            slot_task[s] = None
                            slot_obs[s] = None
                    else:
                        slot_obs[s] = n_obs
                        still_active.append(s)
                active = still_active
    finally:
        for e in envs:
            e.close()

    commit_end = git_head(bridge_cwd)
    ordered = [runs_by_key[(lvl, sd)] for lvl in levels for sd in seeds]
    return {
        "name": name,
        "ckpt": str(ckpt_path),
        "commit_start": commit_start,
        "commit_end": commit_end,
        "valid": commit_start == commit_end,
        "runs": ordered,
    }


def summarize_groups(eval_data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Aggregate metrics into star_levels, mini_bosses, and big_boss groups."""
    groups = {
        "star_levels": set(STAR_LEVELS),
        "mini_bosses": set(MINI_BOSS_LEVELS),
        "big_boss": set(BIG_BOSS_LEVELS),
    }
    summary: dict[str, dict[str, Any]] = {}
    for gname, lvls in groups.items():
        rows = [r for r in eval_data["runs"] if r["level"] in lvls]
        if not rows:
            continue
        all_c = [c for r in rows for c in r["causes"]]
        nc = max(1, len(all_c))
        summary[gname] = {
            "n_runs": len(rows),
            "mean_cleared": round(statistics.mean(r["cleared"] for r in rows), 4),
            "med_items": round(statistics.median(r["items"] for r in rows), 2),
            "mean_items": round(statistics.mean(r["items"] for r in rows), 2),
            "boss_beaten_pct": round(100.0 * statistics.mean(r["boss_beaten"] for r in rows), 1),
            "mean_hp_removed": round(statistics.mean(r["boss_hp_removed"] for r in rows), 3),
            "med_surv_sec": round(statistics.median(r["surv_sec"] for r in rows), 1),
            "causes": {
                k: round(100.0 * all_c.count(k) / nc, 1)
                for k in ("contact", "projectile", "beam_or_hazard", "boss")
            },
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable Part 2 L1-L15 orchestrator.")
    parser.add_argument("--bridge-cwd", type=str, required=True)
    parser.add_argument("--init-ckpt", type=str, required=True)
    parser.add_argument("--out-root", type=str, required=True)
    parser.add_argument("--steps", type=int, default=750000)
    parser.add_argument("--seeds", type=str, default="43,44")
    parser.add_argument("--n-workers", type=int, default=12)
    parser.add_argument("--smoke-boss-only", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    state_path = out_root / "part2_state.json"
    state: dict[str, Any] = (
        json.loads(state_path.read_text(encoding="utf-8"))
        if state_path.is_file()
        else {"completed": [], "evals": {}}
    )

    if args.smoke_boss_only:
        ev = eval_checkpoint_l15(
            "SMOKE_BOSS",
            Path(args.init_ckpt),
            args.bridge_cwd,
            levels=(7, 11, 15),
            seeds=(10001,),
            max_steps=300,
            n_workers=min(2, args.n_workers),
        )
        print("SMOKE_GROUPS:", json.dumps(summarize_groups(ev), indent=2))
        return

    if "START_eval" not in state["completed"]:
        ev_s = eval_checkpoint_l15(
            "START", Path(args.init_ckpt), args.bridge_cwd, n_workers=args.n_workers
        )
        (out_root / "eval_START.json").write_text(json.dumps(ev_s, indent=2), encoding="utf-8")
        state["evals"]["START"] = summarize_groups(ev_s)
        state["completed"].append("START_eval")
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    train_seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    train_script = Path(__file__).resolve().parent / "train_shooter.py"
    for t_seed in train_seeds:
        for r_name, gamma, pen in RECIPES:
            run_id = f"{r_name}_s{t_seed}"
            run_dir = out_root / f"run_{run_id}"
            if f"train_{run_id}" not in state["completed"]:
                cmd = [
                    sys.executable,
                    str(train_script),
                    "--bridge-mode",
                    "real",
                    "--bridge-cwd",
                    args.bridge_cwd,
                    "--n-envs",
                    str(args.n_workers),
                    "--rollout-steps",
                    str(args.n_workers * 128),
                    "--epochs",
                    "5000",
                    "--role",
                    "campaign",
                    "--mode",
                    "campaign",
                    "--level-min",
                    "1",
                    "--level-max",
                    "15",
                    "--max-steps",
                    "3600",
                    "--max-total-steps",
                    str(args.steps),
                    "--seed",
                    str(t_seed),
                    "--gamma",
                    str(gamma),
                    "--extra-life-penalty",
                    str(pen),
                    "--fixed-hparams",
                    "--lr",
                    "0.0001",
                    "--lr-schedule",
                    "linear",
                    "--entropy-coef",
                    "0.01",
                    "--aim-std",
                    "0.25",
                    "--ppo-epochs",
                    "4",
                    "--val-every-steps",
                    "50000",
                    "--val-seeds",
                    VAL_SEEDS_STR,
                    "--init-ckpt",
                    args.init_ckpt,
                    "--skip-onnx-export",
                    "--out-dir",
                    str(run_dir),
                ]
                subprocess.run(cmd, check=True)
                state["completed"].append(f"train_{run_id}")
                state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

            for ck_kind in ("best", "latest"):
                ev_key = f"{run_id}_{ck_kind}"
                if f"eval_{ev_key}" not in state["completed"]:
                    ev = eval_checkpoint_l15(
                        ev_key,
                        run_dir / "checkpoints" / f"{ck_kind}.pth",
                        args.bridge_cwd,
                        n_workers=args.n_workers,
                    )
                    (out_root / f"eval_{ev_key}.json").write_text(
                        json.dumps(ev, indent=2), encoding="utf-8"
                    )
                    state["evals"][ev_key] = summarize_groups(ev)
                    state["completed"].append(f"eval_{ev_key}")
                    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    print("[PART 2] All runs and evaluations complete. State saved to:", state_path)


if __name__ == "__main__":
    main()
