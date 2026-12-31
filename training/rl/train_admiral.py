"""Governed Recurrent PPO trainer for LemNet Admiral (Buyer + Commander)."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from models.admiral_agent import AdmiralBuyerGRU, AdmiralCommanderGRU
from training.envs.admiral_gym_env import (
    ADMIRAL_VAL_SEEDS,
    AdmiralEnvConfig,
    AdmiralGymEnv,
)
from training.rl.admiral_governor import (
    DEFAULT_ADMIRAL_BUYER_LR,
    DEFAULT_ADMIRAL_CMD_LR,
    AdmiralRLGovernor,
)
from training.rl.admiral_ppo import (
    AdmiralPPOConfig,
    buyer_step_action,
    commander_step_action,
    compute_scalar_gae,
    eval_admiral,
    export_admiral_onnx,
    ppo_update_buyer,
    ppo_update_commander,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_DIR = REPO_ROOT / "LemGendaryModels" / "lemnet_admiral"


def _collect_admiral_episodes(
    env: AdmiralGymEnv,
    buyer: AdmiralBuyerGRU,
    commander: AdmiralCommanderGRU,
    *,
    episodes: int,
    base_seed: int,
    buyer_mode: str,
    commander_mode: str,
    opponent: str,
    start_round: int,
    rounds: int,
    ship_level: int,
    xy_std: float,
    device: torch.device,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, float]]:
    """Roll out ``episodes`` games and collect separate Buyer and Commander trajectories."""
    buyer.eval()
    commander.eval()
    b_trajs: list[dict[str, Any]] = []
    c_trajs: list[dict[str, Any]] = []
    wins: list[float] = []
    b_rews: list[float] = []
    c_rews: list[float] = []
    damages: list[float] = []
    saved_pcts: list[float] = []
    end_rounds: list[float] = []

    for ep_i in range(episodes):
        sd = base_seed + ep_i * 97 + 1
        while 70001 <= sd <= 70050 or 71001 <= sd <= 71020:
            sd += 1000
        resp = env.reset(
            seed=sd,
            buyer=buyer_mode,
            commander=commander_mode,
            opponent=opponent,
            start_round=start_round,
            rounds=rounds,
            ship=ship_level,
        )
        hb = torch.zeros(1, 1, buyer.cfg.hidden_dim, device=device)
        hc = torch.zeros(1, 1, commander.cfg.hidden_dim, device=device)

        b_buf: dict[str, list[Any]] = {
            "state": [], "basket": [], "track": [], "is_strategy": [], "mask": [],
            "action": [], "logp": [], "val": [], "rew": [], "done": [],
        }
        c_buf: dict[str, list[Any]] = {
            "state": [], "units": [], "unit_mask": [], "track": [], "attack_mask": [],
            "go": [], "xy": [], "hold": [], "attack": [], "reserve": [],
            "logp": [], "val": [], "rew": [], "done": [],
        }
        ep_b = resp["rewards"]["buyer"]
        ep_c = resp["rewards"]["commander"]
        last_info = resp["info"]

        while resp["turn"] != "over":
            turn = resp["turn"]
            if turn == "buyer" and resp["buyer"] is not None:
                obs_b = resp["buyer"]
                ch, lp, vl, hb = buyer_step_action(buyer, obs_b, hb, device)
                resp = env.step({"choice": ch})
                b_buf["state"].append(obs_b["state"])
                b_buf["basket"].append(obs_b["basket"])
                b_buf["track"].append(obs_b["track"])
                b_buf["is_strategy"].append(obs_b["is_strategy"])
                b_buf["mask"].append(obs_b["mask"])
                b_buf["action"].append(ch)
                b_buf["logp"].append(lp)
                b_buf["val"].append(vl)
                b_buf["rew"].append(resp["rewards"]["buyer"])
                b_buf["done"].append(resp["turn"] == "over")
            elif turn == "commander" and resp["commander"] is not None:
                obs_c = resp["commander"]
                j_act, arr, lp, vl, hc = commander_step_action(
                    commander, obs_c, hc, device, xy_std=xy_std
                )
                resp = env.step(j_act)
                c_buf["state"].append(obs_c["state"])
                c_buf["units"].append(obs_c["units"])
                c_buf["unit_mask"].append(obs_c["unit_mask"])
                c_buf["track"].append(obs_c["track"])
                c_buf["attack_mask"].append(obs_c["attack_mask"])
                c_buf["go"].append(arr["go"])
                c_buf["xy"].append(arr["xy"])
                c_buf["hold"].append(arr["hold"])
                c_buf["attack"].append(arr["attack"])
                c_buf["reserve"].append(arr["reserve"])
                c_buf["logp"].append(lp)
                c_buf["val"].append(vl)
                c_buf["rew"].append(resp["rewards"]["commander"])
                c_buf["done"].append(resp["turn"] == "over")
            else:
                break

            r_b = resp["rewards"]["buyer"]
            r_c = resp["rewards"]["commander"]
            ep_b += r_b
            ep_c += r_c
            last_info = resp["info"]
            if r_b > 0.0:
                budget = max(1e-6, float(last_info.get("budget", 1.0)))
                spent = float(last_info.get("spent", budget))
                saved_pcts.append(100.0 * max(0.0, 1.0 - spent / budget))
                damages.append(float(last_info.get("damage", 0.0)))

        if b_buf["rew"]:
            b_buf["rew"][-1] += resp["rewards"]["buyer"] if not b_buf["done"][-1] else 0.0
            b_buf["done"][-1] = True
            adv, ret = compute_scalar_gae(b_buf["rew"], b_buf["val"], b_buf["done"])
            b_buf["adv"] = adv
            b_buf["ret"] = ret
            b_trajs.append(b_buf)
        if c_buf["rew"]:
            c_buf["rew"][-1] += resp["rewards"]["commander"] if not c_buf["done"][-1] else 0.0
            c_buf["done"][-1] = True
            adv, ret = compute_scalar_gae(c_buf["rew"], c_buf["val"], c_buf["done"])
            c_buf["adv"] = adv
            c_buf["ret"] = ret
            c_trajs.append(c_buf)

        wins.append(1.0 if last_info.get("playerLost") else 0.0)
        b_rews.append(ep_b)
        c_rews.append(ep_c)
        end_rounds.append(float(last_info.get("round", start_round)))

    metrics = {
        "win_rate": float(statistics.mean(wins)) if wins else 0.0,
        "buyer_reward": float(statistics.mean(b_rews)) if b_rews else 0.0,
        "commander_reward": float(statistics.mean(c_rews)) if c_rews else 0.0,
        "damage_per_round": float(statistics.mean(damages)) if damages else 0.0,
        "budget_saved_pct": float(statistics.mean(saved_pcts)) if saved_pcts else 0.0,
        "mean_end_round": float(statistics.mean(end_rounds)) if end_rounds else float(start_round),
    }
    return b_trajs, c_trajs, metrics


def _save_bundle(
    path: Path,
    buyer: AdmiralBuyerGRU,
    commander: AdmiralCommanderGRU,
    epoch: int,
    best_win_rate: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "best_win_rate": best_win_rate,
            "buyer_state_dict": buyer.state_dict(),
            "commander_state_dict": commander.state_dict(),
        },
        path,
    )


def _load_bundle(
    path: Path, buyer: AdmiralBuyerGRU, commander: AdmiralCommanderGRU
) -> tuple[int, float]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    buyer.load_state_dict(payload["buyer_state_dict"])
    commander.load_state_dict(payload["commander_state_dict"])
    return int(payload.get("epoch", 0)), float(payload.get("best_win_rate", 0.0))


def train_admiral(
    args: argparse.Namespace,
    *,
    on_epoch_end: Callable[[int, dict[str, float]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[tuple[Path, Path] | None, int, bool]:
    """Run governed Recurrent PPO training for LemNet Admiral."""
    seed = int(getattr(args, "seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    use_cpu = bool(getattr(args, "cpu", False)) or not torch.cuda.is_available()
    device = torch.device("cpu" if use_cpu else "cuda")

    out_dir = Path(getattr(args, "out_dir", None) or DEFAULT_OUT_DIR)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    buyer = AdmiralBuyerGRU().to(device)
    commander = AdmiralCommanderGRU().to(device)

    start_epoch = 1
    best_wr = 0.0
    latest_path = ckpt_dir / "latest.pth"
    best_path = ckpt_dir / "best.pth"
    if getattr(args, "resume", True) and latest_path.is_file():
        ep_done, best_wr = _load_bundle(latest_path, buyer, commander)
        start_epoch = ep_done + 1

    b_lr = float(getattr(args, "buyer_lr", DEFAULT_ADMIRAL_BUYER_LR))
    c_lr = float(getattr(args, "commander_lr", DEFAULT_ADMIRAL_CMD_LR))
    b_opt = torch.optim.Adam(buyer.parameters(), lr=b_lr, eps=1e-5)
    c_opt = torch.optim.Adam(commander.parameters(), lr=c_lr, eps=1e-5)
    governor = AdmiralRLGovernor(base_buyer_lr=b_lr, base_commander_lr=c_lr)
    fixed = bool(getattr(args, "fixed_hparams", False))
    rounds = int(getattr(args, "rounds", 10))
    eps_per_epoch = int(getattr(args, "episodes_per_epoch", 4))
    val_every = int(getattr(args, "val_every", 10))

    env = AdmiralGymEnv(
        AdmiralEnvConfig(rounds=rounds),
        bridge_cwd=getattr(args, "bridge_cwd", None),
    )
    metrics_path = out_dir / "metrics.csv"
    head_path = out_dir / "head_metrics.csv"
    last_epoch = start_epoch - 1
    dod_met = False

    try:
        write_hdr = not metrics_path.is_file() or start_epoch == 1
        with (
            metrics_path.open("w" if write_hdr else "a", newline="", encoding="utf-8") as mf,
            head_path.open("w" if write_hdr else "a", newline="", encoding="utf-8") as hf,
        ):
            mw = csv.writer(mf)
            hw = csv.writer(hf)
            if write_hdr:
                mw.writerow([
                    "Epoch", "Stage", "Role", "MeanEpisodeReward", "WinRate",
                    "PolicyEntropy", "BuyerReward", "CommanderReward",
                    "DamagePerRound", "BudgetSavedPct", "EndRound", "LR", "KL", "ValLoss",
                ])
                hw.writerow([
                    "Epoch", "Stage", "BuyerEntropy", "BuyerKL", "CommanderEntropy",
                    "CommanderKL", "ValueLoss", "WinRate", "DamagePerRound",
                ])

            cur_b_lr, cur_c_lr, cur_ent, cur_xy = b_lr, c_lr, 0.015, 0.30
            for epoch in range(start_epoch, int(args.epochs) + 1):
                if cancel_check is not None and cancel_check():
                    break
                if fixed:
                    stage_name, b_mode, c_mode, opp, s_rnd, ship_lvl = (
                        "fixed_joint", "model", "model", "bot", 1, 3
                    )
                else:
                    stage_name, b_mode, c_mode, opp, s_rnd, ship_lvl = governor.select_stage(epoch)

                b_trajs, c_trajs, ep_m = _collect_admiral_episodes(
                    env,
                    buyer,
                    commander,
                    episodes=eps_per_epoch,
                    base_seed=seed + epoch * 1000,
                    buyer_mode=b_mode,
                    commander_mode=c_mode,
                    opponent=opp,
                    start_round=s_rnd,
                    rounds=rounds,
                    ship_level=ship_lvl,
                    xy_std=cur_xy,
                    device=device,
                )
                ppo_cfg = AdmiralPPOConfig(entropy_coef=cur_ent, xy_std=cur_xy)
                b_stats = ppo_update_buyer(buyer, b_opt, b_trajs, ppo_cfg, device)
                c_stats = ppo_update_commander(commander, c_opt, c_trajs, ppo_cfg, device)

                mean_rew = 0.5 * (ep_m["buyer_reward"] + ep_m["commander_reward"])
                min_ent = min(b_stats["ent"] or 1.0, c_stats["ent"] or 1.0)
                avg_kl = 0.5 * (b_stats["kl"] + c_stats["kl"])
                avg_vl = 0.5 * (b_stats["vloss"] + c_stats["vloss"])

                if not fixed:
                    dec = governor.step(
                        epoch,
                        stage_name=stage_name,
                        mean_reward=mean_rew,
                        win_rate=ep_m["win_rate"],
                        damage_per_round=ep_m["damage_per_round"],
                        min_entropy_seen=min_ent,
                    )
                    cur_b_lr, cur_c_lr = dec.buyer_lr, dec.commander_lr
                    cur_ent, cur_xy = dec.entropy_coef, dec.xy_std
                    for pg in b_opt.param_groups:
                        pg["lr"] = cur_b_lr
                    for pg in c_opt.param_groups:
                        pg["lr"] = cur_c_lr

                role_tag = (
                    "buyer"
                    if c_mode == "rules"
                    else "commander"
                    if b_mode == "rules"
                    else "joint"
                )
                mw.writerow([
                    epoch, stage_name, role_tag, round(mean_rew, 4),
                    round(ep_m["win_rate"], 4), round(min_ent, 4),
                    round(ep_m["buyer_reward"], 4), round(ep_m["commander_reward"], 4),
                    round(ep_m["damage_per_round"], 4), round(ep_m["budget_saved_pct"], 2),
                    round(ep_m["mean_end_round"], 2), round(cur_c_lr, 7),
                    round(avg_kl, 5), round(avg_vl, 4),
                ])
                hw.writerow([
                    epoch, stage_name, round(b_stats["ent"], 4), round(b_stats["kl"], 5),
                    round(c_stats["ent"], 4), round(c_stats["kl"], 5),
                    round(avg_vl, 4), round(ep_m["win_rate"], 4),
                    round(ep_m["damage_per_round"], 4),
                ])
                mf.flush()
                hf.flush()

                _save_bundle(latest_path, buyer, commander, epoch, best_wr)
                if ep_m["win_rate"] >= best_wr:
                    best_wr = ep_m["win_rate"]
                    _save_bundle(best_path, buyer, commander, epoch, best_wr)

                if val_every > 0 and epoch % val_every == 0:
                    val_res = eval_admiral(
                        env, buyer_model=buyer, commander_model=commander,
                        seeds=ADMIRAL_VAL_SEEDS[:6], rounds=min(rounds, 6), device=device,
                    )
                    dod_met = governor.dod_met(
                        win_rate=val_res["win_rate_pct"] / 100.0,
                        damage_per_round=val_res["mean_damage_per_round"],
                    )
                    if dod_met:
                        _save_bundle(
                            best_path,
                            buyer,
                            commander,
                            epoch,
                            val_res["win_rate_pct"] / 100.0,
                        )

                if on_epoch_end is not None:
                    on_epoch_end(epoch, {
                        "mean_episode_reward": mean_rew,
                        "win_rate": ep_m["win_rate"],
                        "policy_entropy": min_ent,
                        "damage_per_round": ep_m["damage_per_round"],
                        "budget_saved_pct": ep_m["budget_saved_pct"],
                    })
                last_epoch = epoch
                if dod_met:
                    break
    finally:
        env.close()
        meta = {
            "model_key": "lemnet_admiral",
            "last_epoch": last_epoch,
            "best_win_rate": best_wr,
            "dod_met": dod_met,
            "finished_at": int(time.time()),
        }
        (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    exported: tuple[Path, Path] | None = None
    if not getattr(args, "skip_onnx_export", False):
        exported = export_admiral_onnx(
            buyer.cpu().eval(), commander.cpu().eval(), out_dir / "dist" / "onnx_fp32"
        )
        pt_dir = out_dir / "dist" / "pytorch"
        pt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(buyer.cpu().state_dict(), pt_dir / "admiral_buyer.pt")
        torch.save(commander.cpu().state_dict(), pt_dir / "admiral_commander.pt")
    return exported, last_epoch, dod_met


def run_default_admiral_training(
    project_root: Path,
    *,
    epochs: int = 200,
    lr: float | None = None,
    on_epoch_end: Callable[[int, dict[str, float]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[tuple[Path, Path] | None, int, bool]:
    """Run governed LemNet Admiral PPO for ``TrainingService`` / GUI integration."""
    sibling_repo = project_root.parents[2] / "StarEaterRetro"
    bridge_cwd = (
        str(sibling_repo) if (sibling_repo / "scripts" / "training-bridge.ts").is_file() else None
    )
    ns = argparse.Namespace(
        epochs=epochs,
        buyer_lr=float(lr) if lr is not None else DEFAULT_ADMIRAL_BUYER_LR,
        commander_lr=float(lr) if lr is not None else DEFAULT_ADMIRAL_CMD_LR,
        episodes_per_epoch=4,
        rounds=10,
        val_every=10,
        fixed_hparams=False,
        resume=True,
        seed=42,
        bridge_cwd=bridge_cwd,
        out_dir=str(DEFAULT_OUT_DIR),
        skip_onnx_export=False,
        cpu=False,
    )
    return train_admiral(ns, on_epoch_end=on_epoch_end, cancel_check=cancel_check)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for governed LemNet Admiral PPO training."""
    p = argparse.ArgumentParser(description="Train LemNet Admiral (Buyer + Commander) with PPO.")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--episodes-per-epoch", type=int, default=4)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--val-every", type=int, default=10)
    p.add_argument("--buyer-lr", type=float, default=DEFAULT_ADMIRAL_BUYER_LR)
    p.add_argument("--commander-lr", type=float, default=DEFAULT_ADMIRAL_CMD_LR)
    p.add_argument("--fixed-hparams", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bridge-cwd", type=str, default=None)
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    p.add_argument("--skip-onnx-export", action="store_true")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train_admiral(parse_args())
