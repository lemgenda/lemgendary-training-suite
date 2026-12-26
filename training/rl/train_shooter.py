"""CLI runner for BC warm-start and Recurrent PPO training of ShooterAgentGRU."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path

import torch
import yaml
from torch.nn import functional as F

from models.shooter_agent import SHOOTER_ROLES, ShooterAgentConfig, ShooterAgentGRU
from training.checkpoint.recovery import is_fresh_start, is_resume_from_best
from training.envs.shooter_gym_env import ShooterGymEnv
from training.rl.opponent_pool import OpponentLeaguePool
from training.rl.shooter_governor import ShooterRLGovernor
from training.rl.shooter_ppo import (
    RunningMeanStd,
    ShooterPPOConfig,
    collect_batched_rollout,
    collect_rollout,
    export_shooter_onnx,
    ppo_update,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_DIR = REPO_ROOT / "LemGendaryModels" / "shooter_agent_gru"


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
    move_t = torch.tensor(
        [int(r["action"]["move_dir"]) for r in records], dtype=torch.long, device=device
    )
    aim_t = torch.tensor(
        [[float(r["action"]["aim_x"]), float(r["action"]["aim_y"])] for r in records],
        dtype=torch.float32,
        device=device,
    )
    fire_t = torch.tensor(
        [[float(r["action"]["fire"])] for r in records], dtype=torch.float32, device=device
    )
    dash_t = torch.tensor(
        [[float(r["action"]["dash"])] for r in records], dtype=torch.float32, device=device
    )

    last_loss = 0.0
    model.train()
    for _ in range(epochs):
        out = model(ego.unsqueeze(1), entities.unsqueeze(1), mask.unsqueeze(1))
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


def _resolve_bridge(bridge_cwd: str | None) -> tuple[list[str] | None, str | None]:
    """Resolve StarEaterRetro Node.js headless bridge if explicitly set or auto-discovered."""
    if bridge_cwd:
        return ["node", "scripts/headless_bridge.mjs"], bridge_cwd
    if not shutil.which("node"):
        return None, None
    here = Path(__file__).resolve()
    for ancestor in here.parents:
        cand = ancestor / "StarEaterRetro"
        if (cand / "scripts" / "headless_bridge.mjs").is_file():
            return ["node", "scripts/headless_bridge.mjs"], str(cand)
    return None, None


def train_shooter(
    args: argparse.Namespace,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[Path, int, bool]:
    """Run optional BC warm-start followed by Recurrent PPO and ONNX export."""
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = ShooterAgentConfig()
    model = ShooterAgentGRU(cfg).to(device)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "latest.pth"
    best_path = ckpt_dir / "best.pth"
    if is_fresh_start():
        args.resume = False
        print("[SHOOTER-RL] LEM_FRESH_START=1 set; starting fresh from epoch 1.", flush=True)
    if args.resume:
        if is_resume_from_best() and best_path.is_file():
            resume_src = best_path
            print(
                "[SHOOTER-RL] LEM_RESUME_FROM_BEST=1 set; resuming strictly from best.pth.",
                flush=True,
            )
        else:
            resume_src = ckpt_path if ckpt_path.is_file() else best_path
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

    bridge_cmd, resolved_cwd = _resolve_bridge(args.bridge_cwd)
    env = ShooterGymEnv(bridge_cmd=bridge_cmd, bridge_cwd=resolved_cwd)
    ppo_cfg = ShooterPPOConfig(rollout_steps=args.rollout_steps, ppo_epochs=args.ppo_epochs)

    metrics_path = out_dir / "metrics.csv"
    history_path = out_dir / "history.csv"
    header = [
        "Epoch",
        "Train_Loss",
        "Val_Loss",
        "LR",
        "WinRate",
        "MeanEpisodeReward",
        "PolicyEntropy",
        "Quality_Score",
        "Stage",
        "Role",
        "Data",
    ]
    history_header = [*header, "RolloutSteps", "Timestamp"]
    start_epoch = 1
    best_reward = float("-inf")
    best_win_rate = 0.0
    last_entropy = 0.0
    stage_bests: dict[str, float] = {}
    if args.resume and metrics_path.is_file():
        rows = [ln for ln in metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(rows) > 1 and rows[0].startswith("Epoch,"):
            try:
                last_cols = rows[-1].split(",")
                start_epoch = int(last_cols[0]) + 1
                for raw_row in rows[1:]:
                    cols = raw_row.split(",")
                    if len(cols) > 8:
                        best_win_rate = max(best_win_rate, float(cols[4]))
                        val = float(cols[5])
                        best_reward = max(best_reward, val)
                        last_entropy = float(cols[6])
                        st = cols[8]
                        stage_bests[st] = max(stage_bests.get(st, float("-inf")), val)
            except ValueError:
                start_epoch = 1
    write_header = not metrics_path.is_file() or start_epoch == 1
    sota_target = float(getattr(args, "sota_reward", 18.0))
    sota_win_rate = float(getattr(args, "sota_win_rate", 0.75))
    sota_entropy = float(getattr(args, "sota_entropy", 0.15))
    horizon_ladder = tuple(int(x) for x in getattr(args, "horizon_ladder", (512, 1024, 2048)))
    max_epochs_raw = getattr(args, "max_epochs", None)
    max_epochs: int | None = int(max_epochs_raw) if max_epochs_raw else None
    target_epochs = start_epoch + int(args.epochs) - 1
    governor = ShooterRLGovernor(
        base_lr=args.lr, sota_target=sota_target, horizon_ladder=horizon_ladder
    )
    stage_bests_path = ckpt_dir / "stage_bests.json"
    if args.resume and stage_bests_path.is_file():
        try:
            saved_sb = json.loads(stage_bests_path.read_text(encoding="utf-8"))
            if isinstance(saved_sb, dict):
                for st_k, st_v in saved_sb.items():
                    stage_bests[str(st_k)] = max(
                        stage_bests.get(str(st_k), float("-inf")), float(st_v)
                    )
        except (OSError, ValueError, TypeError) as exc:
            print(f"[WARN] Could not restore stage_bests.json: {exc}")
    if best_reward > float("-inf"):
        governor.best_reward = best_reward
    governor.stage_bests.update(stage_bests)
    active_lr = args.lr
    active_ent = ppo_cfg.entropy_coef
    active_aim_std = ppo_cfg.aim_std
    head_ctrl = {
        "move_ent_scale": 1.0,
        "fire_ent_scale": 1.0,
        "dash_ent_scale": 1.0,
        "aim_norm_reg": 0.0,
    }
    last_epoch = start_epoch - 1
    vault_bests: dict[str, float] = {
        "win_rate": 0.0,
        "mean_episode_reward": float("-inf"),
        "policy_entropy": float("-inf"),
    }

    n_envs = max(1, int(getattr(args, "n_envs", 4)))
    envs = [env] + [
        ShooterGymEnv(bridge_cmd=bridge_cmd, bridge_cwd=resolved_cwd)
        for _ in range(n_envs - 1)
    ]
    opponent_pool = OpponentLeaguePool(max_size=8, seed=int(args.seed))
    opponent_pool.add_snapshot(model)
    opponent_model = ShooterAgentGRU(cfg).to(device).eval()
    obs_rms = RunningMeanStd((cfg.ego_dim,))
    obs_rms_path = ckpt_dir / "obs_rms.pt"
    if args.resume and obs_rms_path.is_file():
        try:
            saved_rms = torch.load(obs_rms_path, map_location="cpu", weights_only=True)
            if isinstance(saved_rms, dict) and "mean" in saved_rms and "var" in saved_rms:
                obs_rms.mean = saved_rms["mean"].float()
                obs_rms.var = saved_rms["var"].float()
                obs_rms.count = float(saved_rms.get("count", 1.0))
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            print(f"[WARN] Could not restore obs_rms.pt: {exc}")
    try:
        mode = "w" if write_header else "a"
        write_hist_header = not history_path.is_file() or write_header
        with (
            metrics_path.open(mode, newline="", encoding="utf-8") as handle,
            history_path.open(mode, newline="", encoding="utf-8") as hist_handle,
        ):
            writer = csv.writer(handle)
            hist_writer = csv.writer(hist_handle)
            if write_header:
                writer.writerow(header)
            if write_hist_header:
                hist_writer.writerow(history_header)
            epoch = start_epoch
            while epoch <= target_epochs:
                if cancel_check is not None and cancel_check():
                    print(f"[HALT] Cancellation requested at epoch {epoch}; stopping cleanly.")
                    break
                if getattr(args, "curriculum", False):
                    stage_name, role_name, active_steps = governor.select_stage(epoch)
                else:
                    stage_name, role_name = "single_role", getattr(args, "role", "campaign")
                    active_steps = int(args.rollout_steps)
                if len(envs) > 1:
                    steps_per_env = max(1, active_steps // len(envs))
                    active_opp = None
                    if stage_name == "stage4_skynet":
                        opp_sd = opponent_pool.sample_state()
                        if opp_sd is not None:
                            opponent_model.load_state_dict(opp_sd)
                            active_opp = opponent_model
                    buf = collect_batched_rollout(
                        envs,
                        model,
                        steps_per_env,
                        device,
                        seed=args.seed + epoch,
                        role=role_name,
                        obs_rms=obs_rms,
                        opponent=active_opp,
                        aim_std=active_aim_std,
                    )
                else:
                    buf = collect_rollout(
                        env,
                        model,
                        active_steps,
                        device,
                        seed=args.seed + epoch,
                        role=role_name,
                        aim_std=active_aim_std,
                    )
                if epoch % 10 == 0:
                    opponent_pool.add_snapshot(model)
                step_ppo_cfg = ShooterPPOConfig(
                    rollout_steps=active_steps,
                    ppo_epochs=args.ppo_epochs,
                    entropy_coef=active_ent,
                    aim_std=active_aim_std,
                    move_ent_scale=head_ctrl["move_ent_scale"],
                    fire_ent_scale=head_ctrl["fire_ent_scale"],
                    dash_ent_scale=head_ctrl["dash_ent_scale"],
                    aim_norm_reg=head_ctrl["aim_norm_reg"],
                )
                pilot_heads = (
                    model.move_head,
                    model.aim_head,
                    model.fire_head,
                    model.dash_head,
                )
                freeze_pilot = role_name == "admiral"
                for head in pilot_heads:
                    for p in head.parameters():
                        p.requires_grad = not freeze_pilot
                stats = ppo_update(model, optimizer, buf, step_ppo_cfg)
                # Normalize reward to per-512-step rate across horizon rungs
                mean_r = float(stats["mean_reward"]) * (512.0 / max(1, active_steps))
                win_rate = min(1.0, max(0.0, mean_r / max(1.0, sota_target)))
                best_win_rate = max(best_win_rate, win_rate)
                quality = round(min(100.0, max(0.0, win_rate * 100.0)), 4)
                if mean_r > best_reward:
                    best_reward = mean_r
                    torch.save(model.state_dict(), best_path)
                    if ckpt_path.exists():
                        ckpt_path.unlink()
                else:
                    torch.save(model.state_dict(), ckpt_path)
                cur_ent = float(stats["policy_entropy"])
                last_entropy = cur_ent
                for v_key, v_val in (
                    ("win_rate", win_rate),
                    ("mean_episode_reward", mean_r),
                    ("policy_entropy", cur_ent),
                    (role_name, mean_r),
                ):
                    if v_val > vault_bests.get(v_key, float("-inf")):
                        vault_bests[v_key] = v_val
                        torch.save(model.state_dict(), ckpt_dir / f"vault_{v_key}.pth")
                governor.record_role_outcome(role_name, mean_r, win_rate, stats)
                decision = governor.step(
                    epoch, mean_r, cur_ent, stage_name=stage_name, head_stats=stats
                )
                head_ctrl["move_ent_scale"] = decision.move_ent_scale
                head_ctrl["fire_ent_scale"] = decision.fire_ent_scale
                head_ctrl["dash_ent_scale"] = decision.dash_ent_scale
                head_ctrl["aim_norm_reg"] = decision.aim_norm_reg
                try:
                    stage_bests_path.write_text(
                        json.dumps(governor.stage_bests, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    torch.save(
                        {"mean": obs_rms.mean, "var": obs_rms.var, "count": obs_rms.count},
                        obs_rms_path,
                    )
                except OSError as exc:
                    print(f"[WARN] Could not persist stage_bests/obs_rms: {exc}")
                active_lr, active_ent = decision.lr, decision.entropy_coef
                active_aim_std = decision.aim_std
                for group in optimizer.param_groups:
                    mult = decision.move_lr_mult if group.get("name") == "move_head" else 1.0
                    group["lr"] = active_lr * mult
                row = [
                    epoch,
                    round(float(stats["ppo_loss"]), 6),
                    round(float(stats["ppo_loss"]), 6),
                    f"{active_lr:.6f}",
                    round(win_rate, 4),
                    round(mean_r, 4),
                    round(cur_ent, 4),
                    quality,
                    stage_name,
                    role_name,
                    "1.00",
                ]
                writer.writerow(row)
                hist_writer.writerow([*row, active_steps, int(time.time())])
                handle.flush()
                hist_handle.flush()
                head_csv_path = out_dir / "head_metrics.csv"
                write_head_hdr = not head_csv_path.is_file() or head_csv_path.stat().st_size == 0
                with head_csv_path.open("a", newline="", encoding="utf-8") as h_f:
                    hw = csv.writer(h_f)
                    if write_head_hdr:
                        hw.writerow([
                            "Epoch",
                            "Stage",
                            "Role",
                            "MoveEntropy",
                            "MoveTop1",
                            "AimNorm",
                            "FireRate",
                            "DashRate",
                            "ValueLoss",
                        ])
                    hw.writerow([
                        epoch,
                        stage_name,
                        role_name,
                        round(float(stats.get("move_entropy", 0.0)), 4),
                        round(float(stats.get("move_top1", 0.0)), 4),
                        round(float(stats.get("aim_norm", 0.0)), 4),
                        round(float(stats.get("fire_rate", 0.0)), 4),
                        round(float(stats.get("dash_rate", 0.0)), 4),
                        round(float(stats.get("value_loss", 0.0)), 4),
                    ])
                last_epoch = epoch
                nudge_tag = f" | Gov: {decision.nudge_note}" if decision.nudge_note else ""
                print(
                    f"[EPOCH {epoch}/{target_epochs}] [{stage_name}:{role_name}@{active_steps}] "
                    f"Loss: {stats['ppo_loss']:.4f} | LR: {active_lr:.6f} | "
                    f"Entropy: {cur_ent:.4f} | "
                    f"MeanReward: {mean_r:.4f} | Best: {best_reward:.4f}{nudge_tag}"
                )
                can_extend = max_epochs is None or target_epochs < max_epochs
                stages_ok = (
                    not getattr(args, "curriculum", False) or governor.all_stages_mastered()
                )
                heads_ok = governor.heads_ready()
                all_sota_met = (
                    best_reward >= sota_target
                    and best_win_rate >= sota_win_rate
                    and last_entropy >= sota_entropy
                    and stages_ok
                    and heads_ok
                    and (
                        not getattr(args, "curriculum", False)
                        or governor.roles_ready(
                            pilot_reward=sota_target, pilot_win_rate=sota_win_rate
                        )
                    )
                )
                if epoch == target_epochs and not all_sota_met and can_extend:
                    target_epochs = (
                        target_epochs + 50
                        if max_epochs is None
                        else min(max_epochs, target_epochs + 50)
                    )
                    cap_str = "unlimited" if max_epochs is None else str(max_epochs)
                    print(
                        f"[GOVERNOR] [AUTO-EXTEND] SOTA/stages unmet "
                        f"(Reward={best_reward:.2f}/{sota_target:.1f}, "
                        f"WinRate={best_win_rate:.4f}/{sota_win_rate:.2f}, "
                        f"Entropy={last_entropy:.4f}/{sota_entropy:.2f}, "
                        f"AllStages={stages_ok}); "
                        f"extending target epochs to {target_epochs}/{cap_str}."
                    )
                epoch += 1
    finally:
        for e_inst in envs:
            e_inst.close()

    dist_root = out_dir / "dist" / "kaggle"
    pt_dir = dist_root / "pytorch"
    pt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().state_dict(), pt_dir / "shooter_agent_gru.pt")
    onnx_path = dist_root / "onnx_fp32" / "shooter_agent_gru.onnx"
    onnx_fp16_path = dist_root / "onnx_fp16" / "shooter_agent_gru_fp16.onnx"
    export_shooter_onnx(model.cpu().eval(), onnx_path, dtype=torch.float32, obs_rms=obs_rms)
    export_shooter_onnx(model.cpu().eval(), onnx_fp16_path, dtype=torch.float16, obs_rms=obs_rms)
    print(f"[EXPORT] Saved PyTorch + ONNX FP32/FP16 to {dist_root}")
    final_stages_ok = not getattr(args, "curriculum", False) or governor.all_stages_mastered()
    final_sota_met = (
        best_reward >= sota_target
        and best_win_rate >= sota_win_rate
        and last_entropy >= sota_entropy
        and final_stages_ok
    )
    return onnx_path, last_epoch, final_sota_met


def run_default_shooter_training(
    project_root: Path,
    epochs: int = 1000,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[Path, int, bool]:
    """Run 4-stage curriculum PPO until SOTA target is reached or halted."""
    bridge_env = os.environ.get("LEM_STAREATER_DIR", "").strip()
    sibling_repo = project_root.parents[2] / "StarEaterRetro"
    bridge_cwd = (
        bridge_env
        if bridge_env and Path(bridge_env).is_dir()
        else str(sibling_repo)
        if (sibling_repo / "scripts" / "headless_bridge.mjs").is_file()
        else None
    )
    bc_candidate = (
        project_root.parent / "LemGendaryDatasets" / "LemGendizedShooterBC" / "train.jsonl"
    )
    spec_path = project_root / "unified_models_v2.yaml"
    sota_reward = 18.0
    sota_win_rate = 0.75
    sota_entropy = 0.15
    horizon_ladder = (512, 1024, 2048)
    if spec_path.is_file():
        spec_data = (yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}).get(
            "shooter_agent_gru", {}
        )
        targets = spec_data.get("sota_targets") or {}
        sota_reward = float(targets.get("mean_episode_reward", sota_reward))
        sota_win_rate = float(targets.get("win_rate", sota_win_rate))
        sota_entropy = float(targets.get("policy_entropy", sota_entropy))
        raw_ladder = (spec_data.get("optimization") or {}).get("horizon_ladder")
        if isinstance(raw_ladder, list) and raw_ladder:
            horizon_ladder = tuple(int(x) for x in raw_ladder)
    rl_args = argparse.Namespace(
        epochs=epochs,
        max_epochs=None,
        sota_reward=sota_reward,
        sota_win_rate=sota_win_rate,
        sota_entropy=sota_entropy,
        horizon_ladder=horizon_ladder,
        rollout_steps=horizon_ladder[0],
        ppo_epochs=4,
        lr=3e-4,
        seed=42,
        bridge_cwd=bridge_cwd,
        bc_jsonl=str(bc_candidate) if bc_candidate.is_file() else None,
        bc_epochs=5,
        out_dir=str(DEFAULT_OUT_DIR),
        role="campaign",
        curriculum=True,
        resume=True,
        cpu=False,
    )
    return train_shooter(rl_args, cancel_check=cancel_check)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for shooter PPO training."""
    parser = argparse.ArgumentParser(description="Train ShooterAgentGRU with BC + Recurrent PPO.")
    parser.add_argument("--epochs", type=int, default=1000, help="Number of PPO iterations.")
    parser.add_argument("--rollout-steps", type=int, default=256, help="Steps per rollout.")
    parser.add_argument("--ppo-epochs", type=int, default=4, help="PPO update epochs per rollout.")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed.")
    parser.add_argument("--bridge-cwd", type=str, default=None, help="Path to StarEaterRetro repo.")
    parser.add_argument("--bc-jsonl", type=str, default=None, help="Optional BC .jsonl trajectory.")
    parser.add_argument("--bc-epochs", type=int, default=5, help="BC warm-start epochs.")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR), help="Output folder.")
    parser.add_argument(
        "--role", type=str, default="campaign", choices=SHOOTER_ROLES, help="Target role."
    )
    parser.add_argument(
        "--curriculum", action="store_true", help="Run 4-stage progressive role curriculum."
    )
    parser.add_argument("--resume", action="store_true", help="Resume from latest.pth if present.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    return parser.parse_args()


if __name__ == "__main__":
    train_shooter(parse_args())
