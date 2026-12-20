"""CLI runner for BC warm-start and Recurrent PPO training of ShooterAgentGRU."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from models.shooter_agent import ShooterAgentConfig, ShooterAgentGRU
from training.envs.shooter_gym_env import ShooterGymEnv
from training.rl.shooter_ppo import (
    ShooterPPOConfig,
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


def train_shooter(args: argparse.Namespace) -> Path:
    """Run optional BC warm-start followed by Recurrent PPO and ONNX export."""
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = ShooterAgentConfig()
    model = ShooterAgentGRU(cfg).to(device)
    ckpt_path = out_dir / "latest.pth"
    if args.resume and ckpt_path.is_file():
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    if args.bc_jsonl:
        bc_loss = run_bc_warmstart(
            model, optimizer, Path(args.bc_jsonl), epochs=args.bc_epochs, device=device
        )
        print(f"[BC] Warm-start finished ({args.bc_epochs} epochs) | Loss: {bc_loss:.4f}")

    bridge_cmd = ["node", "scripts/headless_bridge.mjs"] if args.bridge_cwd else None
    env = ShooterGymEnv(bridge_cmd=bridge_cmd, bridge_cwd=args.bridge_cwd)
    ppo_cfg = ShooterPPOConfig(rollout_steps=args.rollout_steps, ppo_epochs=args.ppo_epochs)

    metrics_path = out_dir / "metrics.csv"
    write_header = not metrics_path.is_file()
    best_reward = float("-inf")

    try:
        with metrics_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if write_header:
                writer.writerow(
                    ["epoch", "ppo_loss", "policy_entropy", "mean_reward", "best_reward"]
                )
            for epoch in range(1, args.epochs + 1):
                buf = collect_rollout(
                    env, model, args.rollout_steps, device, seed=args.seed + epoch
                )
                stats = ppo_update(model, optimizer, buf, ppo_cfg)
                mean_r = float(stats["mean_reward"])
                if mean_r > best_reward:
                    best_reward = mean_r
                    torch.save(model.state_dict(), out_dir / "best.pth")
                torch.save(model.state_dict(), ckpt_path)
                writer.writerow(
                    [
                        epoch,
                        round(float(stats["ppo_loss"]), 6),
                        round(float(stats["policy_entropy"]), 6),
                        round(mean_r, 6),
                        round(best_reward, 6),
                    ]
                )
                handle.flush()
                print(
                    f"[EPOCH {epoch}/{args.epochs}] "
                    f"Loss: {stats['ppo_loss']:.4f} | "
                    f"Entropy: {stats['policy_entropy']:.4f} | "
                    f"MeanReward: {mean_r:.4f} | Best: {best_reward:.4f}"
                )
    finally:
        env.close()

    onnx_path = out_dir / "shooter_agent_gru.onnx"
    export_shooter_onnx(model.cpu().eval(), onnx_path)
    print(f"[EXPORT] Saved ONNX model to {onnx_path}")
    return onnx_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for shooter PPO training."""
    parser = argparse.ArgumentParser(description="Train ShooterAgentGRU with BC + Recurrent PPO.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of PPO iterations.")
    parser.add_argument("--rollout-steps", type=int, default=256, help="Steps per rollout.")
    parser.add_argument("--ppo-epochs", type=int, default=4, help="PPO update epochs per rollout.")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed.")
    parser.add_argument("--bridge-cwd", type=str, default=None, help="Path to StarEaterRetro repo.")
    parser.add_argument("--bc-jsonl", type=str, default=None, help="Optional BC .jsonl trajectory.")
    parser.add_argument("--bc-epochs", type=int, default=5, help="BC warm-start epochs.")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR), help="Output folder.")
    parser.add_argument("--resume", action="store_true", help="Resume from latest.pth if present.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    return parser.parse_args()


if __name__ == "__main__":
    train_shooter(parse_args())
