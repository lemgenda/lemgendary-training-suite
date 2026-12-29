"""Held-out evaluation harness for StarEaterRetro policies (v1 ONNX, v2 PyTorch, random, noop)."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    import onnxruntime as ort
except ImportError:
    ort = None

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

MOVE_TEMPERATURE = 0.5
DEFAULT_HELDOUT_SEEDS: tuple[int, ...] = tuple(range(10001, 10021))


def pick_move_t05(
    logits: np.ndarray, rng: random.Random, temperature: float = MOVE_TEMPERATURE
) -> int:
    """Sample move_dir from logits with temperature 0.5, matching js/ai-agent-bridge.ts."""
    scaled = (logits - float(np.max(logits))) / max(1e-6, temperature)
    weights = np.exp(scaled)
    total = float(np.sum(weights))
    if not math.isfinite(total) or total <= 0.0:
        return 0
    left = rng.random() * total
    for idx, w in enumerate(weights):
        left -= float(w)
        if left <= 0.0:
            return idx
    return len(weights) - 1


class _V1OnnxPolicy:
    """Wrapper for the legacy v1 ONNX model (ego, entities, h_in)."""

    def __init__(self, onnx_path: Path) -> None:
        if ort is None:
            raise RuntimeError("onnxruntime is required to evaluate v1 ONNX models")
        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.h = np.zeros((1, 1, 256), dtype=np.float32)

    def reset(self) -> None:
        self.h.fill(0.0)

    def act(
        self, obs: dict[str, np.ndarray], role: str, move_mode: str, rng: random.Random
    ) -> dict[str, Any]:
        del role
        feeds = {
            "ego": obs["ego"].astype(np.float32)[None, :],
            "entities": obs["entities"].astype(np.float32)[None, :, :],
            "h_in": self.h,
        }
        outs = self.sess.run(None, feeds)
        move_arr = np.asarray(outs[0], dtype=np.float32)
        aim_arr = np.asarray(outs[1], dtype=np.float32)
        fire_arr = np.asarray(outs[2], dtype=np.float32)
        dash_arr = np.asarray(outs[3], dtype=np.float32)
        h_arr = np.asarray(outs[5], dtype=np.float32)
        move_logits = move_arr[0]
        aim_xy = aim_arr[0]
        fire = 1 if float(fire_arr.reshape(-1)[0]) > 0.0 else 0
        dash = 1 if float(dash_arr.reshape(-1)[0]) > 0.0 else 0
        self.h = h_arr
        move_dir = (
            int(np.argmax(move_logits))
            if move_mode == "greedy"
            else pick_move_t05(move_logits, rng)
        )
        return {
            "move_dir": move_dir,
            "aim_x": float(aim_xy[0]),
            "aim_y": float(aim_xy[1]),
            "fire": fire,
            "dash": dash,
            "ion": 0,
            "beam": 0,
        }


class _V2TorchPolicy:
    """Wrapper for a v2 ShooterAgentGRU PyTorch checkpoint."""

    def __init__(self, ckpt_path: Path, device: torch.device) -> None:
        self.device = device
        self.model = ShooterAgentGRU(ShooterAgentConfig()).to(device).eval()
        self.model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        self.h = torch.zeros(1, 1, self.model.cfg.hidden_dim, device=device)

    def reset(self) -> None:
        self.h.zero_()

    def act(
        self, obs: dict[str, np.ndarray], role: str, move_mode: str, rng: random.Random
    ) -> dict[str, Any]:
        ego_t = torch.from_numpy(obs["ego"]).to(self.device).view(1, 1, -1)
        ent_t = torch.from_numpy(obs["entities"]).to(self.device).unsqueeze(0).unsqueeze(0)
        sta_t = torch.from_numpy(obs["status"]).to(self.device).view(1, 1, -1)
        role_t = torch.tensor([[ROLE_TO_ID.get(role, 0)]], dtype=torch.long, device=self.device)
        with torch.no_grad():
            out = self.model(ego_t, ent_t, h_in=self.h, status=sta_t, role_id=role_t)
            self.h = out["h_out"]
            avail = compute_action_masks(ego_t.squeeze(1), sta_t.squeeze(1))
        move_logits = out["move_logits"].squeeze(0).squeeze(0).cpu().numpy()
        aim_xy = out["aim_xy"].squeeze(0).squeeze(0).cpu().numpy()
        move_dir = (
            int(np.argmax(move_logits))
            if move_mode == "greedy"
            else pick_move_t05(move_logits, rng)
        )
        return {
            "move_dir": move_dir,
            "aim_x": float(aim_xy[0]),
            "aim_y": float(aim_xy[1]),
            "fire": 1
            if (float(out["fire_logit"].item()) > 0.0 and bool(avail["fire"].item()))
            else 0,
            "dash": 1
            if (float(out["dash_logit"].item()) > 0.0 and bool(avail["dash"].item()))
            else 0,
            "ion": 1 if (float(out["ion_logit"].item()) > 0.0 and bool(avail["ion"].item())) else 0,
            "beam": 1
            if (float(out["beam_logit"].item()) > 0.0 and bool(avail["beam"].item()))
            else 0,
        }


class _SimplePolicy:
    """Baseline random or do-nothing policy."""

    def __init__(self, kind: str) -> None:
        self.kind = kind

    def reset(self) -> None:
        return None

    def act(
        self, obs: dict[str, np.ndarray], role: str, move_mode: str, rng: random.Random
    ) -> dict[str, Any]:
        del obs, role, move_mode
        if self.kind == "noop":
            return {
                "move_dir": 0,
                "aim_x": 1.0,
                "aim_y": 0.0,
                "fire": 0,
                "dash": 0,
                "ion": 0,
                "beam": 0,
            }
        return {
            "move_dir": rng.randint(0, 8),
            "aim_x": rng.uniform(-1.0, 1.0),
            "aim_y": rng.uniform(-1.0, 1.0),
            "fire": rng.randint(0, 1),
            "dash": rng.randint(0, 1),
            "ion": rng.randint(0, 1),
            "beam": rng.randint(0, 1),
        }


def evaluate_policy(
    env: ShooterGymEnv,
    policy: Any,
    role: str,
    mode: str,
    level: int,
    seeds: tuple[int, ...],
    move_mode: str,
    max_steps: int,
) -> dict[str, Any]:
    """Run held-out episodes on ``env`` and aggregate game + reward metrics."""
    rewards, lengths, scores, kills, stars_list, bosses = [], [], [], [], [], []
    lives_lost_list, cleared, victories = [], [], []
    wall_steps = 0
    move0_steps = 0
    idle_steps = 0
    total_steps = 0

    for seed in seeds:
        rng = random.Random(seed * 997 + 13)
        obs, _ = env.reset(seed=seed, role=role, mode=mode, level=level, max_steps=max_steps)
        policy.reset()
        ep_rew = 0.0
        ep_len = 0
        start_lives: int | None = None
        last_info: dict[str, Any] = {}
        while True:
            act = policy.act(obs, role=role, move_mode=move_mode, rng=rng)
            obs, rew, term, trunc, info = env.step(act)
            if start_lives is None and "lives" in info:
                start_lives = int(info["lives"])
            ep_rew += rew
            ep_len += 1
            total_steps += 1
            if abs(float(obs["ego"][0])) > 0.85 or abs(float(obs["ego"][1])) > 0.85:
                wall_steps += 1
            if act["move_dir"] == 0:
                move0_steps += 1
                if act["fire"] == 0:
                    idle_steps += 1
            last_info = info
            if term or trunc:
                break
        rewards.append(ep_rew)
        lengths.append(ep_len)
        scores.append(int(last_info.get("score", 0)))
        kills.append(int(last_info.get("kills", 0)))
        stars_list.append(int(last_info.get("stars", 0)))
        bosses.append(int(last_info.get("bosses", 0)))
        end_lives = int(last_info.get("lives", 0))
        init_lives = start_lives if start_lives is not None else 3
        lives_lost_list.append(max(0, init_lives - end_lives))
        end_lvl = int(last_info.get("level", level))
        cleared.append(max(0, end_lvl - level))
        victories.append(1.0 if last_info.get("victory") else 0.0)

    mean_len = float(np.mean(lengths))
    mean_items = float(np.mean(stars_list))
    items_per_min = mean_items / max(1e-6, mean_len / 3600.0)
    return {
        "role": role,
        "mode": mode,
        "level": level,
        "move_mode": move_mode,
        "seeds": len(seeds),
        "mean_reward": round(float(np.mean(rewards)), 4),
        "median_reward": round(float(np.median(rewards)), 4),
        "std_reward": round(float(np.std(rewards)), 4),
        "mean_length": round(mean_len, 1),
        "mean_items": round(mean_items, 2),
        "median_items": round(float(np.median(stars_list)), 2),
        "items_per_min": round(items_per_min, 2),
        "mean_lives_lost": round(float(np.mean(lives_lost_list)), 2),
        "mean_levels_cleared": round(float(np.mean(cleared)), 3),
        "mean_score": round(float(np.mean(scores)), 1),
        "mean_kills": round(float(np.mean(kills)), 2),
        "mean_bosses": round(float(np.mean(bosses)), 2),
        "victory_rate": round(float(np.mean(victories)), 3),
        "wall_pct": round(100.0 * wall_steps / max(1, total_steps), 1),
        "move0_pct": round(100.0 * move0_steps / max(1, total_steps), 1),
        "idle_pct": round(100.0 * idle_steps / max(1, total_steps), 1),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate StarEaterRetro policies on held-out seeds."
    )
    parser.add_argument(
        "--bridge-cwd", type=str, required=True, help="Path to StarEaterRetro repo."
    )
    parser.add_argument("--v1-onnx", type=str, default=None, help="Path to legacy v1 ONNX model.")
    parser.add_argument(
        "--v2-ckpt", type=str, default=None, help="Optional v2 PyTorch .pth checkpoint."
    )
    parser.add_argument(
        "--roles", type=str, default="campaign,autopilot", help="Comma-separated roles."
    )
    parser.add_argument(
        "--levels",
        type=str,
        default="1,76",
        help="Comma-separated levels (1-75 campaign, >=76 endless).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=",".join(str(s) for s in DEFAULT_HELDOUT_SEEDS),
        help="Comma-separated held-out seeds.",
    )
    parser.add_argument(
        "--max-steps", type=int, default=3600, help="Max steps per evaluation episode."
    )
    parser.add_argument(
        "--move-mode", type=str, default="both", choices=("sample_t05", "greedy", "both")
    )
    parser.add_argument("--out-json", type=str, default=None, help="Optional JSON report path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
    roles = [x.strip() for x in args.roles.split(",") if x.strip()]
    levels = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
    move_modes = ("sample_t05", "greedy") if args.move_mode == "both" else (args.move_mode,)

    policies: dict[str, Any] = {
        "noop": _SimplePolicy("noop"),
        "random": _SimplePolicy("random"),
    }
    if args.v1_onnx and Path(args.v1_onnx).is_file():
        policies["v1_onnx"] = _V1OnnxPolicy(Path(args.v1_onnx))
    if args.v2_ckpt and Path(args.v2_ckpt).is_file():
        policies["v2_pt"] = _V2TorchPolicy(Path(args.v2_ckpt), torch.device("cpu"))

    env = ShooterGymEnv(
        cfg=ShooterEnvConfig(bridge_mode="real", max_steps=args.max_steps),
        bridge_cmd=bridge_command_for_mode("real"),
        bridge_cwd=args.bridge_cwd,
    )
    results: list[dict[str, Any]] = []
    try:
        for role in roles:
            for level in levels:
                mode = "campaign" if level <= 75 else "endless"
                if (role == "campaign" and mode != "campaign") or (
                    role != "campaign" and mode != "endless"
                ):
                    continue
                for p_name, pol in policies.items():
                    modes_for_pol = ("sample_t05",) if p_name in ("noop", "random") else move_modes
                    for m_mode in modes_for_pol:
                        row = evaluate_policy(
                            env, pol, role, mode, level, seeds, m_mode, args.max_steps
                        )
                        row["policy"] = p_name
                        results.append(row)
                        print(
                            f"[{p_name:7s}|{m_mode:10s}] {role:9s} L{level:<2d} | "
                            f"Rew={row['mean_reward']:7.2f} "
                            f"(med={row['median_reward']:7.2f}, +/-{row['std_reward']:5.2f}) | "
                            f"Items={row['mean_items']:5.2f} "
                            f"(med={row['median_items']:4.1f}, {row['items_per_min']:5.2f}/m) | "
                            f"LivesLost={row['mean_lives_lost']:4.2f} | "
                            f"Cleared={row['mean_levels_cleared']:.2f} | "
                            f"Wall={row['wall_pct']:4.1f}% | Move0={row['move0_pct']:4.1f}%"
                        )
    finally:
        env.close()

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
