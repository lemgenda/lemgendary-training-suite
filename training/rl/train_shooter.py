"""CLI runner for BC warm-start and Recurrent PPO training of ShooterAgentGRU."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import random
import shutil
import statistics
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from models.shooter_agent import (
    ROLE_TO_ID,
    SHOOTER_ROLES,
    ShooterAgentConfig,
    ShooterAgentGRU,
    compute_action_masks,
)
from training.checkpoint.recovery import is_fresh_start, is_resume_from_best
from training.envs.shooter_gym_env import (
    ShooterEnvConfig,
    ShooterGymEnv,
    bridge_command_for_mode,
)
from training.rl.eval_shooter import MOVE_TEMPERATURE, pick_move_t05
from training.rl.shooter_governor import ShooterRLGovernor
from training.rl.shooter_ppo import (
    RolloutState,
    ShooterPPOConfig,
    collect_batched_rollout,
    export_shooter_onnx,
    init_rollout_state,
    ppo_update,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_DIR = REPO_ROOT / "LemGendaryModels" / "shooter_agent_gru"
OBS_VERSION = "v2_real_bridge"


def run_bc_warmstart(
    model: ShooterAgentGRU,
    optimizer: torch.optim.Optimizer,
    jsonl_path: Path,
    epochs: int,
    device: torch.device,
) -> float:
    """Warm-start ShooterAgentGRU from recorded JSONL human gameplay trajectories."""
    records = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        return 0.0

    ego = torch.tensor([r["obs"]["ego"] for r in records], dtype=torch.float32, device=device)
    entities = torch.tensor(
        [r["obs"]["entities"] for r in records], dtype=torch.float32, device=device
    )
    mask = torch.tensor(
        [r["obs"]["entity_mask"] for r in records], dtype=torch.float32, device=device
    )
    status = torch.tensor(
        [r["obs"].get("status", [0.0] * model.cfg.status_dim) for r in records],
        dtype=torch.float32,
        device=device,
    )
    move_t = torch.tensor(
        [int(r["action"]["move_dir"]) for r in records], dtype=torch.long, device=device
    )
    aim_t = torch.tensor(
        [[float(r["action"]["aim_x"]), float(r["action"]["aim_y"])] for r in records],
        dtype=torch.float32,
        device=device,
    )
    fire_t = torch.tensor(
        [float(r["action"]["fire"]) for r in records], dtype=torch.float32, device=device
    )
    dash_t = torch.tensor(
        [float(r["action"]["dash"]) for r in records], dtype=torch.float32, device=device
    )

    last_loss = 0.0
    model.train()
    for _ in range(epochs):
        out = model(
            ego.unsqueeze(1),
            entities.unsqueeze(1),
            status=status.unsqueeze(1),
            entity_mask=mask.unsqueeze(1),
        )
        loss = (
            F.cross_entropy(out["move_logits"].squeeze(1), move_t)
            + F.mse_loss(out["aim_xy"].squeeze(1), aim_t)
            + F.binary_cross_entropy_with_logits(out["fire_logit"].squeeze(1), fire_t)
            + F.binary_cross_entropy_with_logits(out["dash_logit"].squeeze(1), dash_t)
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        last_loss = float(loss.item())
    return last_loss


def _save_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU, and CUDA RNG states."""
    st: dict[str, Any] = {
        "py": random.getstate(),
        "np": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _restore_rng_state(st: dict[str, Any]) -> None:
    """Restore Python, NumPy, PyTorch CPU, and CUDA RNG states."""
    random.setstate(st["py"])
    np.random.set_state(st["np"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def validate_policy_batched(
    model: ShooterAgentGRU,
    bridge_cmd: list[str] | None,
    bridge_cwd: str | None,
    bridge_mode: str,
    role: str,
    levels: list[int],
    val_seeds: tuple[int, ...],
    max_steps: int,
    device: torch.device,
    n_workers: int = 12,
    temperature: float = MOVE_TEMPERATURE,
) -> dict[str, float]:
    """Evaluate model over ``levels x val_seeds`` in parallel with batched inference.

    Each episode owns its own GRU hidden state slice and its own ``random.Random``
    instance, producing identical trajectories to sequential 1-by-1 evaluation.
    All global RNG states are saved and restored around validation.
    """
    saved_rng = _save_rng_state()
    tasks = [(lvl, seed) for lvl in levels for seed in val_seeds]
    if not tasks:
        _restore_rng_state(saved_rng)
        return {
            "mean_cleared": 0.0,
            "mean_items": 0.0,
            "med_items": 0.0,
            "mean_reward": 0.0,
            "wall_pct": 0.0,
        }

    k = max(1, min(n_workers, len(tasks)))
    envs = [
        ShooterGymEnv(
            cfg=ShooterEnvConfig(bridge_mode=bridge_mode, max_steps=max_steps),
            bridge_cmd=bridge_cmd,
            bridge_cwd=bridge_cwd,
        )
        for _ in range(k)
    ]
    role_val = ROLE_TO_ID.get(role, 0)
    cleared_list: list[int] = []
    items_list: list[int] = []
    rew_list: list[float] = []
    wall_steps = 0
    total_steps = 0

    model.eval()
    try:
        next_idx = 0
        active: list[int] = []
        slot_task: list[tuple[int, int] | None] = [None] * k
        slot_obs: list[dict[str, Any] | None] = [None] * k
        slot_rng: list[random.Random | None] = [None] * k
        slot_rew: list[float] = [0.0] * k
        h_all = torch.zeros(1, k, model.cfg.hidden_dim, device=device)

        for slot in range(k):
            if next_idx < len(tasks):
                lvl, sd = tasks[next_idx]
                next_idx += 1
                mode = "campaign" if lvl <= 75 else "endless"
                obs_i, _ = envs[slot].reset(
                    seed=sd, role=role, mode=mode, level=lvl, max_steps=max_steps
                )
                slot_task[slot] = (lvl, sd)
                slot_obs[slot] = obs_i
                slot_rng[slot] = random.Random(sd * 997 + 13)
                slot_rew[slot] = 0.0
                active.append(slot)

        with torch.no_grad():
            while active:
                bsz = len(active)
                active_obs: list[dict[str, Any]] = []
                for s in active:
                    obs_s = slot_obs[s]
                    if obs_s is None:
                        raise RuntimeError(f"Missing observation for active validation slot {s}")
                    active_obs.append(obs_s)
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
                h_b = h_all[:, active, :]

                out = model(ego_b, ent_b, h_in=h_b, status=sta_b, role_id=role_b)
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
                    assert rng_s is not None
                    act = {
                        "move_dir": pick_move_t05(logits_np[j], rng_s, temperature),
                        "aim_x": float(aim_np[j, 0]),
                        "aim_y": float(aim_np[j, 1]),
                        "fire": int(bool(fire_np[j].item())),
                        "dash": int(bool(dash_np[j].item())),
                        "ion": int(bool(ion_np[j].item())),
                        "beam": int(bool(beam_np[j].item())),
                    }
                    envs[s].send_step(act)

                still_active: list[int] = []
                for s in active:
                    n_obs, rew, term, trunc, info = envs[s].recv_step()
                    slot_rew[s] += rew
                    total_steps += 1
                    if abs(float(n_obs["ego"][0])) > 0.85 or abs(float(n_obs["ego"][1])) > 0.85:
                        wall_steps += 1
                    if term or trunc:
                        t_info = slot_task[s]
                        assert t_info is not None
                        lvl_s = t_info[0]
                        cleared_list.append(max(0, int(info.get("level", lvl_s)) - lvl_s))
                        items_list.append(int(info.get("stars", 0)))
                        rew_list.append(slot_rew[s])
                        if next_idx < len(tasks):
                            lvl_n, sd_n = tasks[next_idx]
                            next_idx += 1
                            mode_n = "campaign" if lvl_n <= 75 else "endless"
                            obs_n, _ = envs[s].reset(
                                seed=sd_n, role=role, mode=mode_n, level=lvl_n, max_steps=max_steps
                            )
                            slot_task[s] = (lvl_n, sd_n)
                            slot_obs[s] = obs_n
                            slot_rng[s] = random.Random(sd_n * 997 + 13)
                            slot_rew[s] = 0.0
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
        _restore_rng_state(saved_rng)

    return {
        "mean_cleared": round(float(statistics.mean(cleared_list)) if cleared_list else 0.0, 4),
        "mean_items": round(float(statistics.mean(items_list)) if items_list else 0.0, 4),
        "med_items": round(float(statistics.median(items_list)) if items_list else 0.0, 2),
        "mean_reward": round(float(statistics.mean(rew_list)) if rew_list else 0.0, 4),
        "wall_pct": round(100.0 * wall_steps / max(1, total_steps), 2),
    }


def _validate_on_seeds(
    model: ShooterAgentGRU,
    bridge_cmd: list[str] | None,
    bridge_cwd: str | None,
    bridge_mode: str,
    role: str,
    levels: list[int],
    val_seeds: tuple[int, ...],
    max_steps: int,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate model on fixed validation seeds x levels using batched parallel workers."""
    return validate_policy_batched(
        model,
        bridge_cmd,
        bridge_cwd,
        bridge_mode,
        role,
        levels,
        val_seeds,
        max_steps,
        device,
        n_workers=12,
    )


def _resolve_bridge(
    bridge_cwd: str | None,
    bridge_mode: str = "real",
) -> tuple[list[str] | None, str | None]:
    """Resolve StarEaterRetro Node.js bridge command for ``real`` or ``legacy`` mode."""
    cmd = bridge_command_for_mode(bridge_mode)
    target_script = cmd[1]
    if bridge_cwd:
        return cmd, bridge_cwd
    if not shutil.which("node"):
        return None, None
    here = Path(__file__).resolve()
    for ancestor in here.parents:
        cand = ancestor / "StarEaterRetro"
        if (cand / target_script).is_file():
            return cmd, str(cand)
    return None, None


def train_shooter(
    args: argparse.Namespace,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[Path | None, int, bool]:
    """Run optional BC warm-start followed by Recurrent PPO and optional ONNX export.

    Note: The ``admiral`` role flies the player's ship with reversed rewards and is
    trained/exported as a separate standalone model (never mixed into the shared pilot
    curriculum).
    """
    seed_val = int(args.seed)
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_val)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bridge_mode = str(getattr(args, "bridge_mode", "real"))

    cfg = ShooterAgentConfig()
    model = ShooterAgentGRU(cfg).to(device)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "latest.pth"
    best_path = ckpt_dir / "best.pth"
    if is_fresh_start():
        args.resume = False
        print("[SHOOTER-RL] LEM_FRESH_START=1 set; starting fresh from epoch 1.", flush=True)
    init_ckpt = getattr(args, "init_ckpt", None)
    init_ckpt_sha256: str | None = None
    if init_ckpt and Path(init_ckpt).is_file():
        from models.shooter_agent import load_shooter_checkpoint

        init_ckpt_sha256 = hashlib.sha256(Path(init_ckpt).read_bytes()).hexdigest()
        load_shooter_checkpoint(
            model, torch.load(init_ckpt, map_location=device, weights_only=True)
        )
        print(
            f"[SHOOTER-RL] Loaded start weights from {init_ckpt} (SHA-256: {init_ckpt_sha256})",
            flush=True,
        )
    elif args.resume:
        resume_src = (
            best_path
            if (is_resume_from_best() and best_path.is_file())
            else (ckpt_path if ckpt_path.is_file() else best_path)
        )
        if resume_src.is_file():
            model.load_state_dict(torch.load(resume_src, map_location=device, weights_only=True))

    move_params = list(model.move_head.parameters())
    move_ids = {id(p) for p in move_params}
    base_params = [p for p in model.parameters() if id(p) not in move_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": base_params, "lr": args.lr, "name": "base"},
            {"params": move_params, "lr": args.lr, "name": "move_head"},
        ],
        eps=1e-5,
    )

    if args.bc_jsonl:
        bc_loss = run_bc_warmstart(
            model, optimizer, Path(args.bc_jsonl), epochs=args.bc_epochs, device=device
        )
        print(f"[BC] Warm-start finished ({args.bc_epochs} epochs) | Loss: {bc_loss:.4f}")

    bridge_cmd, resolved_cwd = _resolve_bridge(args.bridge_cwd, bridge_mode=bridge_mode)
    n_envs = max(1, int(getattr(args, "n_envs", 4)))
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    envs = [
        ShooterGymEnv(
            cfg=ShooterEnvConfig(
                bridge_mode=bridge_mode,
                max_steps=int(getattr(args, "max_steps", 3600) or 3600),
                stderr_log_path=str(log_dir / f"bridge_worker_{idx}.stderr.log"),
                extra_life_penalty=float(getattr(args, "extra_life_penalty", 0.0)),
            ),
            bridge_cmd=bridge_cmd,
            bridge_cwd=resolved_cwd,
        )
        for idx in range(n_envs)
    ]
    env_cfg = envs[0].cfg

    desc = envs[0].describe()
    campaign_levels = int(desc.get("levels", 75))
    fixed_hparams = bool(getattr(args, "fixed_hparams", False))
    lr_schedule = str(getattr(args, "lr_schedule", "constant"))
    base_ent = float(getattr(args, "entropy_coef", 0.01))
    base_aim_std = float(getattr(args, "aim_std", 0.25))
    val_every = int(getattr(args, "val_every_steps", 0) or 0)
    raw_val_seeds = str(getattr(args, "val_seeds", "20001,20002,20003,20004,20005"))
    val_seeds = tuple(int(x.strip()) for x in raw_val_seeds.split(",") if x.strip())
    if fixed_hparams:
        print(
            f"[FIXED-HPARAMS] lr={args.lr} ({lr_schedule}) | entropy_coef={base_ent} | "
            f"aim_std={base_aim_std} | head_scales=1.0 | gamma={getattr(args, 'gamma', 0.99)} | "
            f"extra_life_penalty={getattr(args, 'extra_life_penalty', 0.0)}",
            flush=True,
        )

    game_git_commit = "unknown"
    if resolved_cwd:
        try:
            res_git = subprocess.run(
                ["git", "-C", resolved_cwd, "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            game_git_commit = (
                res_git.stdout.strip() if res_git.returncode == 0 else "not_a_git_repo"
            )
        except OSError:
            game_git_commit = "git_unavailable"
    print(f"[SHOOTER-RL] Game git commit: {game_git_commit}", flush=True)

    run_meta = {
        "obs_version": OBS_VERSION,
        "bridge_mode": bridge_mode,
        "bridge_cmd": bridge_cmd,
        "game_git_commit": game_git_commit,
        "init_ckpt": str(init_ckpt) if init_ckpt else None,
        "init_ckpt_sha256": init_ckpt_sha256,
        "max_steps": env_cfg.max_steps,
        "seed": int(args.seed),
        "n_envs": n_envs,
        "rollout_steps": int(args.rollout_steps),
        "fixed_hparams": fixed_hparams,
        "lr": float(args.lr),
        "lr_schedule": lr_schedule,
        "entropy_coef": base_ent,
        "aim_std": base_aim_std,
        "gamma": float(getattr(args, "gamma", 0.99)),
        "extra_life_penalty": float(getattr(args, "extra_life_penalty", 0.0)),
        "role": getattr(args, "role", "campaign"),
        "curriculum": bool(getattr(args, "curriculum", False)),
        "device": str(device),
        "platform": platform.platform(),
        "describe": desc,
        "started_at": int(time.time()),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")

    ppo_cfg = ShooterPPOConfig(
        rollout_steps=args.rollout_steps,
        ppo_epochs=args.ppo_epochs,
        gamma=float(getattr(args, "gamma", 0.99)),
        use_action_masking=(bridge_mode == "real"),
    )

    metrics_path = out_dir / "metrics.csv"
    episodes_path = out_dir / "episodes.csv"
    head_csv_path = out_dir / "head_metrics.csv"
    rew_parts_path = out_dir / "reward_breakdown.csv"
    header = [
        "Epoch",
        "Train_Loss",
        "Policy_Loss",
        "Value_Loss",
        "LR",
        "KL",
        "KL_Max",
        "KLEarlyStopped",
        "MinibatchesUsed",
        "ClipFrac",
        "ExplainedVar",
        "GradNorm",
        "MeanEpisodeReward",
        "PolicyEntropy",
        "StepsPerSec",
        "Stage",
        "Role",
        "Mode",
        "Level",
    ]
    ep_header = [
        "Epoch",
        "Role",
        "Mode",
        "Seed",
        "StartLevel",
        "EndLevel",
        "Length",
        "EndedBy",
        "Reward",
        "Survive",
        "Wall",
        "ItemsRew",
        "LivesRew",
        "ClearRew",
        "ApproachOther",
        "WallPct",
        "Score",
        "Kills",
        "Stars",
        "Bosses",
        "Lives",
        "LivesLost",
        "Victory",
    ]

    sota_target = float(getattr(args, "sota_reward", 18.0))
    horizon_ladder = tuple(int(x) for x in getattr(args, "horizon_ladder", (512, 1024, 2048)))
    governor = ShooterRLGovernor(
        base_lr=args.lr,
        sota_target=sota_target,
        horizon_ladder=horizon_ladder,
        campaign_levels=campaign_levels,
        include_wingmen=bool(getattr(args, "include_wingmen", False)),
    )

    best_reward = float("-inf")
    active_lr = args.lr
    active_ent = base_ent if fixed_hparams else ppo_cfg.entropy_coef
    active_aim_std = base_aim_std if fixed_hparams else ppo_cfg.aim_std
    head_ctrl = {
        "move_ent_scale": 1.0,
        "fire_ent_scale": 1.0,
        "dash_ent_scale": 1.0,
        "aim_norm_reg": 0.0,
    }
    best_val_key: tuple[float, float] = (-1.0, -1.0)
    start_val_cleared = 0.0
    val_collapse_streak = 0
    collapsed = False
    next_val_step = val_every
    val_csv_path = out_dir / "val_history.csv"
    val_lmin = getattr(args, "level_min", None)
    val_lmax = getattr(args, "level_max", None)
    val_levels = (
        list(range(int(val_lmin), int(val_lmax) + 1))
        if (val_lmin is not None and val_lmax is not None)
        else [int(getattr(args, "level", 1) or 1)]
    )
    if val_every > 0:
        torch.save(model.state_dict(), ckpt_dir / "ckpt_0.pth")
        v0 = _validate_on_seeds(
            model,
            bridge_cmd,
            resolved_cwd,
            bridge_mode,
            getattr(args, "role", "campaign"),
            val_levels,
            val_seeds,
            env_cfg.max_steps,
            device,
        )
        best_val_key = (v0["mean_cleared"], v0["mean_items"])
        start_val_cleared = float(v0["mean_cleared"])
        torch.save(model.state_dict(), best_path)
        with val_csv_path.open("w", newline="", encoding="utf-8") as vf:
            vw = csv.writer(vf)
            vw.writerow(["Steps", "MeanCleared", "MeanItems", "MedItems", "MeanReward", "WallPct"])
            vw.writerow(
                [
                    0,
                    v0["mean_cleared"],
                    v0["mean_items"],
                    v0["med_items"],
                    v0["mean_reward"],
                    v0["wall_pct"],
                ]
            )
        print(
            f"[VAL step=0] Cleared={v0['mean_cleared']:.4f} | "
            f"Items={v0['mean_items']:.2f} (med={v0['med_items']:.1f}) | "
            f"Wall={v0['wall_pct']:.1f}%",
            flush=True,
        )
    last_epoch = 0
    baseline_sps: float | None = None
    total_steps_done = 0
    low_wall_no_items_streak = 0
    max_total_steps = getattr(args, "max_total_steps", None)
    max_wall_sec = getattr(args, "max_wall_sec", None)
    run_t0 = time.perf_counter()
    level_min = getattr(args, "level_min", None)
    level_max = getattr(args, "level_max", None)
    persistent_state: RolloutState | None = None
    trial_level_range: tuple[int, int] | None = None
    if level_min is not None and level_max is not None:
        trial_level_range = (int(level_min), int(level_max))
        lo, hi = trial_level_range
        span = max(1, hi - lo + 1)
        init_lvls: list[int | None] = [lo + (i % span) for i in range(n_envs)]
        role_init = getattr(args, "role", "campaign")
        mode_init = getattr(args, "mode", None) or ("campaign" if lo <= 75 else "endless")
        persistent_state = init_rollout_state(
            envs,
            cfg.hidden_dim,
            device,
            seed=int(args.seed),
            role=role_init,
            mode=mode_init,
            levels=init_lvls,
            max_steps=env_cfg.max_steps,
            fixed_reset_seed=getattr(args, "fixed_reset_seed", None),
        )

    try:
        with (
            metrics_path.open("w", newline="", encoding="utf-8") as handle,
            episodes_path.open("w", newline="", encoding="utf-8") as ep_handle,
            head_csv_path.open("w", newline="", encoding="utf-8") as h_handle,
            rew_parts_path.open("w", newline="", encoding="utf-8") as rp_handle,
        ):
            writer = csv.writer(handle)
            ep_writer = csv.writer(ep_handle)
            hw = csv.writer(h_handle)
            rpw = csv.writer(rp_handle)
            writer.writerow(header)
            ep_writer.writerow(ep_header)
            rpw.writerow(
                [
                    "Epoch",
                    "Total",
                    "Survive",
                    "Wall",
                    "Items",
                    "LivesLost",
                    "ExtraLifePen",
                    "LevelCleared",
                    "ApproachAndOther",
                    "WallPct",
                    "Move0Pct",
                    "ItemsPerMin",
                ]
            )
            hw.writerow(
                [
                    "Epoch",
                    "Stage",
                    "Role",
                    "MoveEntropy",
                    "MoveTop1",
                    "AimNorm",
                    "FireRate",
                    "DashRate",
                    "IonRate",
                    "BeamRate",
                    "FireUnavail",
                    "DashUnavail",
                    "IonUnavail",
                    "BeamUnavail",
                    "ValueLoss",
                ]
            )

            for epoch in range(1, int(args.epochs) + 1):
                if cancel_check is not None and cancel_check():
                    print(f"[HALT] Cancellation requested at epoch {epoch}; stopping cleanly.")
                    break
                if max_total_steps is not None and total_steps_done >= int(max_total_steps):
                    print(f"[HALT] Reached max_total_steps={max_total_steps}; stopping cleanly.")
                    break
                if max_wall_sec is not None and (time.perf_counter() - run_t0) >= float(
                    max_wall_sec
                ):
                    print(f"[HALT] Reached max_wall_sec={max_wall_sec}; stopping cleanly.")
                    break

                if level_min is not None and level_max is not None:
                    role_name = getattr(args, "role", "campaign")
                    stage_name = f"trial_L{level_min}_L{level_max}"
                    mode_name = getattr(args, "mode", None) or (
                        "campaign" if int(level_min) <= 75 else "endless"
                    )
                    span = max(1, int(level_max) - int(level_min) + 1)
                    start_level = int(level_min) + ((epoch - 1) % span)
                    active_steps = int(args.rollout_steps)
                elif (
                    getattr(args, "curriculum", False)
                    and getattr(args, "role", "campaign") != "admiral"
                ):
                    stage_name, role_name, mode_name, start_level, active_steps = (
                        governor.select_stage(epoch)
                    )
                else:
                    role_name = getattr(args, "role", "campaign")
                    stage_name = "admiral_standalone" if role_name == "admiral" else "single_role"
                    mode_name = getattr(args, "mode", None) or (
                        "campaign" if role_name == "campaign" else "endless"
                    )
                    start_level = getattr(args, "level", None)
                    active_steps = int(args.rollout_steps)

                steps_per_env = max(1, active_steps // n_envs)
                t0 = time.perf_counter()
                buf = collect_batched_rollout(
                    envs,
                    model,
                    steps_per_env=steps_per_env,
                    device=device,
                    seed=int(args.seed) + epoch * 100,
                    role=role_name,
                    mode=mode_name,
                    level=start_level,
                    max_steps=env_cfg.max_steps,
                    aim_std=active_aim_std,
                    use_action_masking=ppo_cfg.use_action_masking,
                    state=persistent_state,
                    level_range=trial_level_range,
                )
                rollout_sps = (steps_per_env * n_envs) / max(1e-6, time.perf_counter() - t0)
                total_steps_done += steps_per_env * n_envs
                move0_pct = float((buf["move"] == 0).float().mean().item()) * 100.0
                eps = buf.get("episodes", [])
                ep_items = sum(int(ep.get("stars", 0)) for ep in eps)
                ep_len_sum = sum(int(ep.get("length", 0)) for ep in eps)
                items_per_min = ep_items / max(1e-6, ep_len_sum / 3600.0) if ep_len_sum > 0 else 0.0
                if baseline_sps is None:
                    baseline_sps = rollout_sps
                elif rollout_sps < 0.5 * baseline_sps:
                    print(
                        f"[ALERT] Speed drop at epoch {epoch}: {rollout_sps:.1f} steps/s "
                        f"(baseline {baseline_sps:.1f})",
                        flush=True,
                    )

                step_ppo_cfg = ShooterPPOConfig(
                    rollout_steps=active_steps,
                    ppo_epochs=args.ppo_epochs,
                    gamma=ppo_cfg.gamma,
                    entropy_coef=active_ent,
                    aim_std=active_aim_std,
                    move_ent_scale=head_ctrl["move_ent_scale"],
                    fire_ent_scale=head_ctrl["fire_ent_scale"],
                    dash_ent_scale=head_ctrl["dash_ent_scale"],
                    aim_norm_reg=head_ctrl["aim_norm_reg"],
                    use_action_masking=ppo_cfg.use_action_masking,
                )
                stats = ppo_update(model, optimizer, buf, step_ppo_cfg)

                if not math.isfinite(stats["ppo_loss"]) or not math.isfinite(stats["mean_reward"]):
                    print(f"[ALERT] Non-finite PPO metric at epoch {epoch}; halting.", flush=True)
                    break
                if stats["policy_entropy"] < 0.05:
                    print(
                        f"[ALERT] Collapsed entropy ({stats['policy_entropy']:.4f}) "
                        f"at epoch {epoch}",
                        flush=True,
                    )
                restarts = sum(e.restart_count for e in envs)
                if restarts > 0:
                    print(f"[ALERT] Total bridge worker restarts so far: {restarts}", flush=True)

                mean_r = float(stats["mean_reward"]) * (512.0 / max(1, steps_per_env * n_envs))
                torch.save(model.state_dict(), ckpt_path)
                if val_every == 0 and mean_r > best_reward:
                    best_reward = mean_r
                    torch.save(model.state_dict(), best_path)

                if val_every > 0 and total_steps_done >= next_val_step:
                    torch.save(model.state_dict(), ckpt_dir / f"ckpt_{total_steps_done}.pth")
                    vr = _validate_on_seeds(
                        model,
                        bridge_cmd,
                        resolved_cwd,
                        bridge_mode,
                        role_name,
                        val_levels,
                        val_seeds,
                        env_cfg.max_steps,
                        device,
                    )
                    with val_csv_path.open("a", newline="", encoding="utf-8") as vf:
                        csv.writer(vf).writerow(
                            [
                                total_steps_done,
                                vr["mean_cleared"],
                                vr["mean_items"],
                                vr["med_items"],
                                vr["mean_reward"],
                                vr["wall_pct"],
                            ]
                        )
                    val_key = (vr["mean_cleared"], vr["mean_items"])
                    if val_key > best_val_key:
                        best_val_key = val_key
                        torch.save(model.state_dict(), best_path)
                    print(
                        f"[VAL step={total_steps_done}] Cleared={vr['mean_cleared']:.4f} | "
                        f"Items={vr['mean_items']:.2f} (med={vr['med_items']:.1f}) | "
                        f"Wall={vr['wall_pct']:.1f}%",
                        flush=True,
                    )
                    if start_val_cleared > 0.0 and vr["mean_cleared"] < 0.5 * start_val_cleared:
                        val_collapse_streak += 1
                        if val_collapse_streak >= 3:
                            collapsed = True
                            print(
                                f"[COLLAPSED] Validation levels_cleared "
                                f"({vr['mean_cleared']:.4f}) stayed below half of START "
                                f"({0.5 * start_val_cleared:.4f}) for 3 checkpoints in a row.",
                                flush=True,
                            )
                            break
                    else:
                        val_collapse_streak = 0
                    next_val_step += val_every

                if fixed_hparams:
                    if lr_schedule == "linear" and max_total_steps:
                        frac = max(0.0, 1.0 - total_steps_done / max(1, int(max_total_steps)))
                        active_lr = float(args.lr) * frac
                    else:
                        active_lr = float(args.lr)
                    active_ent = base_ent
                    active_aim_std = base_aim_std
                    for group in optimizer.param_groups:
                        group["lr"] = active_lr
                else:
                    decision = governor.step(
                        epoch,
                        mean_r,
                        float(stats["policy_entropy"]),
                        stage_name=stage_name,
                        head_stats=stats,
                    )
                    head_ctrl["move_ent_scale"] = decision.move_ent_scale
                    head_ctrl["fire_ent_scale"] = decision.fire_ent_scale
                    head_ctrl["dash_ent_scale"] = decision.dash_ent_scale
                    head_ctrl["aim_norm_reg"] = decision.aim_norm_reg
                    active_lr, active_ent = decision.lr, decision.entropy_coef
                    active_aim_std = decision.aim_std
                    for group in optimizer.param_groups:
                        mult = decision.move_lr_mult if group.get("name") == "move_head" else 1.0
                        group["lr"] = active_lr * mult

                writer.writerow(
                    [
                        epoch,
                        round(stats["ppo_loss"], 6),
                        round(stats["policy_loss"], 6),
                        round(stats["value_loss"], 6),
                        f"{active_lr:.6f}",
                        round(stats["kl"], 6),
                        round(stats.get("kl_max", stats["kl"]), 6),
                        int(stats.get("kl_early_stopped", 0.0)),
                        int(stats.get("minibatches_used", 0.0)),
                        round(stats["clip_fraction"], 4),
                        round(stats["explained_variance"], 4),
                        round(stats["grad_norm"], 4),
                        round(mean_r, 4),
                        round(stats["policy_entropy"], 4),
                        round(rollout_sps, 1),
                        stage_name,
                        role_name,
                        mode_name,
                        start_level if start_level is not None else "",
                    ]
                )
                handle.flush()

                for ep in buf.get("episodes", []):
                    ep_writer.writerow(
                        [
                            epoch,
                            ep["role"],
                            ep["mode"],
                            ep.get("seed", ""),
                            ep["start_level"],
                            ep["end_level"],
                            ep["length"],
                            ep["ended_by"],
                            ep["reward"],
                            ep.get("survive", 0.0),
                            ep.get("wall", 0.0),
                            ep.get("items_rew", 0.0),
                            ep.get("lives_rew", 0.0),
                            ep.get("clear_rew", 0.0),
                            ep.get("approach_other", 0.0),
                            ep.get("wall_pct", 0.0),
                            ep["score"],
                            ep["kills"],
                            ep.get("stars", 0),
                            ep["bosses"],
                            ep["lives"],
                            ep.get("lives_lost", 0),
                            ep["victory"],
                        ]
                    )
                ep_handle.flush()

                hw.writerow(
                    [
                        epoch,
                        stage_name,
                        role_name,
                        round(stats["move_entropy"], 4),
                        round(stats["move_top1"], 4),
                        round(stats["aim_norm"], 4),
                        round(stats["fire_rate"], 4),
                        round(stats["dash_rate"], 4),
                        round(stats["ion_rate"], 4),
                        round(stats["beam_rate"], 4),
                        round(stats["fire_unavail_rate"], 4),
                        round(stats["dash_unavail_rate"], 4),
                        round(stats["ion_unavail_rate"], 4),
                        round(stats["beam_unavail_rate"], 4),
                        round(stats["value_loss"], 4),
                    ]
                )
                h_handle.flush()
                rp = buf.get("reward_parts", {})
                rp_total = float(rp.get("total", 0.0))
                rp_surv = float(rp.get("survive", 0.0))
                rp_wall = float(rp.get("wall", 0.0))
                rp_items = float(rp.get("items", 0.0))
                rp_lives = float(rp.get("lives_lost", 0.0))
                rp_extra = float(rp.get("extra_life_pen", 0.0))
                rp_clear = float(rp.get("level_cleared", 0.0))
                rp_other = rp_total - (
                    rp_surv + rp_wall + rp_items + rp_lives + rp_extra + rp_clear
                )
                wall_pct = float(rp.get("wall_pct", 0.0))
                rpw.writerow(
                    [
                        epoch,
                        round(rp_total, 4),
                        round(rp_surv, 4),
                        round(rp_wall, 4),
                        round(rp_items, 4),
                        round(rp_lives, 4),
                        round(rp_extra, 4),
                        round(rp_clear, 4),
                        round(rp_other, 4),
                        round(wall_pct, 2),
                        round(move0_pct, 2),
                        round(items_per_min, 2),
                    ]
                )
                rp_handle.flush()

                finished_eps = buf.get("episodes", [])
                if total_steps_done >= 300_000 and finished_eps:
                    ep_wall_mean = sum(float(ep.get("wall_pct", 0.0)) for ep in finished_eps) / len(
                        finished_eps
                    )
                    ep_items_mean = sum(int(ep.get("stars", 0)) for ep in finished_eps) / len(
                        finished_eps
                    )
                    if ep_wall_mean < 20.0 and ep_items_mean < 0.5:
                        low_wall_no_items_streak += 1
                        if low_wall_no_items_streak >= 10:
                            print(
                                f"[EARLY-STOP] Steps={total_steps_done}: finished-ep "
                                f"Wall={ep_wall_mean:.1f}% fell but Items/ep={ep_items_mean:.2f} "
                                f"stayed near zero.",
                                flush=True,
                            )
                            break
                    else:
                        low_wall_no_items_streak = 0

                last_epoch = epoch
                print(
                    f"[EPOCH {epoch}/{args.epochs}] "
                    f"[{stage_name}:{role_name}@{mode_name}:L{start_level}] "
                    f"Steps={total_steps_done} | Loss={stats['ppo_loss']:.4f} | "
                    f"KL={stats['kl']:.4f} | EV={stats['explained_variance']:.3f} | "
                    f"Ent={stats['policy_entropy']:.3f} | Rew={mean_r:.3f} | "
                    f"Move0={move0_pct:.1f}% | Items/m={items_per_min:.2f} | SPS={rollout_sps:.1f}",
                    flush=True,
                )
    finally:
        for e_inst in envs:
            e_inst.close()
        run_meta["collapsed"] = collapsed
        run_meta["total_steps_done"] = total_steps_done
        run_meta["finished_at"] = int(time.time())
        (out_dir / "run_meta.json").write_text(
            json.dumps(run_meta, indent=2) + "\n", encoding="utf-8"
        )

    onnx_path: Path | None = None
    if not getattr(args, "skip_onnx_export", False):
        dist_root = out_dir / "dist" / "v2"
        pt_dir = dist_root / "pytorch"
        pt_dir.mkdir(parents=True, exist_ok=True)
        model_stem = (
            "admiral_agent_gru" if getattr(args, "role", "") == "admiral" else "shooter_agent_gru"
        )
        torch.save(model.cpu().state_dict(), pt_dir / f"{model_stem}.pt")
        onnx_path = dist_root / "onnx_fp32" / f"{model_stem}.onnx"
        export_shooter_onnx(model.cpu().eval(), onnx_path, dtype=torch.float32)
        print(f"[EXPORT] Saved PyTorch + ONNX FP32 to {dist_root}")

    return onnx_path, last_epoch, False


def run_default_shooter_training(
    project_root: Path,
    epochs: int = 1000,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[Path | None, int, bool]:
    """Run default 4-stage curriculum PPO for ``training_service.py`` compatibility."""
    sibling_repo = project_root.parents[2] / "StarEaterRetro"
    bridge_cwd = (
        str(sibling_repo) if (sibling_repo / "scripts" / "training-bridge.ts").is_file() else None
    )
    rl_args = argparse.Namespace(
        epochs=epochs,
        rollout_steps=1536,
        n_envs=12,
        ppo_epochs=4,
        lr=1e-4,
        gamma=0.99,
        extra_life_penalty=0.0,
        init_ckpt=None,
        fixed_hparams=False,
        lr_schedule="constant",
        entropy_coef=0.01,
        aim_std=0.25,
        val_every_steps=0,
        val_seeds="20001,20002,20003,20004,20005",
        seed=42,
        fixed_reset_seed=None,
        bridge_mode="real",
        bridge_cwd=bridge_cwd,
        mode=None,
        level=None,
        level_min=None,
        level_max=None,
        max_steps=3600,
        max_total_steps=None,
        max_wall_sec=None,
        bc_jsonl=None,
        bc_epochs=5,
        out_dir=str(DEFAULT_OUT_DIR),
        role="campaign",
        curriculum=True,
        include_wingmen=True,
        resume=True,
        skip_onnx_export=False,
        cpu=False,
    )
    return train_shooter(rl_args, cancel_check=cancel_check)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for shooter PPO training."""
    parser = argparse.ArgumentParser(description="Train ShooterAgentGRU with BC + Recurrent PPO.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of PPO iterations.")
    parser.add_argument("--rollout-steps", type=int, default=512, help="Total steps per rollout.")
    parser.add_argument("--n-envs", type=int, default=4, help="Parallel bridge workers.")
    parser.add_argument("--ppo-epochs", type=int, default=4, help="PPO update epochs per rollout.")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate.")
    parser.add_argument("--gamma", type=float, default=0.99, help="PPO discount factor.")
    parser.add_argument(
        "--extra-life-penalty",
        type=float,
        default=0.0,
        help="Extra reward penalty added once per lost life in Python wrapper.",
    )
    parser.add_argument("--init-ckpt", type=str, default=None, help="Initial weights .pth file.")
    parser.add_argument(
        "--fixed-hparams",
        action="store_true",
        help="Bypass ShooterRLGovernor and use fixed step-only hparams.",
    )
    parser.add_argument(
        "--lr-schedule",
        type=str,
        default="constant",
        choices=("constant", "linear"),
        help="LR schedule when --fixed-hparams is set.",
    )
    parser.add_argument("--entropy-coef", type=float, default=0.01, help="Fixed entropy coef.")
    parser.add_argument("--aim-std", type=float, default=0.25, help="Fixed aim std.")
    parser.add_argument(
        "--val-every-steps",
        type=int,
        default=0,
        help="Save checkpoint and validate every N steps (0 disables).",
    )
    parser.add_argument(
        "--val-seeds",
        type=str,
        default="20001,20002,20003,20004,20005",
        help="Comma-separated validation seeds (never use 10001..10020).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed.")
    parser.add_argument(
        "--fixed-reset-seed",
        type=int,
        default=None,
        help="Optional fixed seed for every episode reset (e.g. 42 for S3 ablation).",
    )
    parser.add_argument(
        "--bridge-mode",
        type=str,
        default="real",
        choices=("real", "legacy"),
        help="Bridge backend: real (training-bridge.ts) or legacy (headless_bridge.mjs).",
    )
    parser.add_argument("--bridge-cwd", type=str, default=None, help="Path to StarEaterRetro repo.")
    parser.add_argument("--mode", type=str, default=None, choices=("campaign", "endless"))
    parser.add_argument("--level", type=int, default=None, help="Starting level (1-75 or >=76).")
    parser.add_argument("--level-min", type=int, default=None, help="Min level for trial range.")
    parser.add_argument("--level-max", type=int, default=None, help="Max level for trial range.")
    parser.add_argument("--max-total-steps", type=int, default=None, help="Stop after N env steps.")
    parser.add_argument("--max-wall-sec", type=float, default=None, help="Stop after N seconds.")
    parser.add_argument("--max-steps", type=int, default=3600, help="Max steps per episode.")
    parser.add_argument("--bc-jsonl", type=str, default=None, help="Optional BC .jsonl trajectory.")
    parser.add_argument("--bc-epochs", type=int, default=5, help="BC warm-start epochs.")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR), help="Output folder.")
    parser.add_argument(
        "--role", type=str, default="campaign", choices=SHOOTER_ROLES, help="Target role."
    )
    parser.add_argument(
        "--curriculum", action="store_true", help="Run 4-stage progressive pilot curriculum."
    )
    parser.add_argument(
        "--include-wingmen",
        action="store_true",
        help="Add stage5_wingmen (berserker, sentinel, pirate) to ShooterRLGovernor.",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from latest.pth if present.")
    parser.add_argument("--skip-onnx-export", action="store_true", help="Skip ONNX export.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    return parser.parse_args()


if __name__ == "__main__":
    train_shooter(parse_args())
