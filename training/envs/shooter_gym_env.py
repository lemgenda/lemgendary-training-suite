"""Gymnasium-style top-down arcade shooter environment with StarEaterRetro Node.js bridge."""

from __future__ import annotations

import json
import math
import random
import subprocess
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ShooterEnvConfig:
    """Observation and episode configuration for :class:`ShooterGymEnv`."""

    ego_dim: int = 16
    entity_dim: int = 8
    max_entities: int = 32
    max_steps: int = 1800
    dt: float = 1.0 / 30.0
    arena_half: float = 1.0
    domain_randomization: bool = True
    pbrs_weight: float = 0.05
    gamma: float = 0.99


class ShooterGymEnv:
    """Deterministic top-down shooter environment for BC/PPO training.

    When ``bridge_cmd`` is provided (e.g. ``["node", "scripts/headless_bridge.mjs"]``),
    steps are forwarded over JSON-lines stdin/stdout to ``StarEaterRetro``.
    Otherwise a fast deterministic built-in arena simulator runs in-process for
    unit tests and rapid PPO prototyping.
    """

    def __init__(
        self,
        cfg: ShooterEnvConfig | None = None,
        bridge_cmd: list[str] | None = None,
        bridge_cwd: str | None = None,
    ) -> None:
        self.cfg = cfg or ShooterEnvConfig()
        self._bridge_cmd = bridge_cmd
        self._bridge_cwd = bridge_cwd
        self._proc: subprocess.Popen[str] | None = None
        self._rng = random.Random(0)
        self._step_count = 0
        self._px = 0.0
        self._py = 0.0
        self._hp = 1.0
        self._cooldown = 0.0
        self._enemies: list[list[float]] = []
        self._prev_potential = 0.0

    def _ensure_bridge(self) -> subprocess.Popen[str]:
        if self._proc is None or self._proc.poll() is not None:
            if not self._bridge_cmd:
                raise RuntimeError("bridge_cmd is not configured")
            self._proc = subprocess.Popen(
                self._bridge_cmd,
                cwd=self._bridge_cwd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        return self._proc

    def _bridge_rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        proc = self._ensure_bridge()
        if proc.stdin is None or proc.stdout is None:
            raise RuntimeError("Bridge pipes unavailable")
        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("StarEaterRetro headless bridge closed stdout")
        return json.loads(line)

    def _build_obs(self) -> dict[str, np.ndarray]:
        ego = np.zeros(self.cfg.ego_dim, dtype=np.float32)
        ego[0], ego[1] = self._px, self._py
        ego[4] = 1.0  # cos(0)
        ego[6] = self._hp
        ego[7] = 1.0  # shield
        ego[8] = self._cooldown
        ego[11] = 1.0  # ammo
        ego[12] = 0.1  # wave / 10
        ego[13] = self._step_count / max(1, self.cfg.max_steps)
        ego[14] = len(self._enemies) / 16.0
        entities = np.zeros((self.cfg.max_entities, self.cfg.entity_dim), dtype=np.float32)
        mask = np.zeros(self.cfg.max_entities, dtype=np.float32)
        ordered = sorted(
            self._enemies,
            key=lambda e: math.hypot(e[0] - self._px, e[1] - self._py),
        )
        for idx, (ex, ey, evx, evy) in enumerate(ordered[: self.cfg.max_entities]):
            entities[idx, 0] = ex - self._px
            entities[idx, 1] = ey - self._py
            entities[idx, 2] = evx
            entities[idx, 3] = evy
            entities[idx, 4] = 1.0  # enemy type id (matches headless_bridge.mjs)
            entities[idx, 6] = 1.0  # enemy hp
            mask[idx] = 1.0
        return {"ego": ego, "entities": entities, "entity_mask": mask}

    def reset(
        self, seed: int | None = None, role: str = "campaign"
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Reset episode state deterministically and return ``(obs, info)``."""
        if self._bridge_cmd:
            resp = self._bridge_rpc({"cmd": "reset", "seed": seed, "role": role})
            return (
                {
                    "ego": np.asarray(resp["ego"], dtype=np.float32),
                    "entities": np.asarray(resp["entities"], dtype=np.float32),
                    "entity_mask": np.asarray(resp["entity_mask"], dtype=np.float32),
                },
                dict(resp.get("info", {})),
            )
        self._rng = random.Random(0 if seed is None else seed)
        self._step_count = 0
        self._px, self._py, self._hp, self._cooldown = 0.0, 0.0, 1.0, 0.0
        enemy_count = self._rng.randint(3, 6) if self.cfg.domain_randomization else 4
        self._enemies = [
            [
                self._rng.uniform(-0.85, 0.85),
                self._rng.uniform(0.35, 0.95),
                self._rng.uniform(-0.08, 0.08) if self.cfg.domain_randomization else 0.0,
                self._rng.uniform(-0.22, -0.10) if self.cfg.domain_randomization else -0.15,
            ]
            for _ in range(enemy_count)
        ]
        self._prev_potential = self._engagement_potential()
        return self._build_obs(), {"step": 0}

    def _engagement_potential(self) -> float:
        """Potential function Phi(s) = -min_enemy_distance for PBRS."""
        if not self._enemies:
            return 0.0
        min_dist = min(math.hypot(ex - self._px, ey - self._py) for ex, ey, _, _ in self._enemies)
        return -min_dist

    def step(
        self, action: dict[str, Any]
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Advance simulation by one fixed tick and return Gym 5-tuple."""
        if self._bridge_cmd:
            resp = self._bridge_rpc({"cmd": "step", "action": action})
            obs = {
                "ego": np.asarray(resp["ego"], dtype=np.float32),
                "entities": np.asarray(resp["entities"], dtype=np.float32),
                "entity_mask": np.asarray(resp["entity_mask"], dtype=np.float32),
            }
            return (
                obs,
                float(resp["reward"]),
                bool(resp["terminated"]),
                bool(resp["truncated"]),
                dict(resp.get("info", {})),
            )

        self._step_count += 1
        move = int(action.get("move", 0))
        fire = bool(action.get("fire", False))
        dirs = [
            (0.0, 0.0), (0.0, 1.0), (0.7, 0.7), (1.0, 0.0), (0.7, -0.7),
            (0.0, -1.0), (-0.7, -0.7), (-1.0, 0.0), (-0.7, 0.7),
        ]
        dx, dy = dirs[move % len(dirs)]
        self._px = max(-1.0, min(1.0, self._px + dx * 0.4 * self.cfg.dt))
        self._py = max(-1.0, min(1.0, self._py + dy * 0.4 * self.cfg.dt))
        self._cooldown = max(0.0, self._cooldown - self.cfg.dt)

        reward = 0.005
        opp_move = action.get("opponent_move")
        opp_dx = dirs[int(opp_move) % len(dirs)][0] * 0.12 if opp_move is not None else 0.0
        surviving: list[list[float]] = []
        for ex, ey, evx, evy in self._enemies:
            ex = max(-1.0, min(1.0, ex + (evx + opp_dx) * self.cfg.dt))
            ey += evy * self.cfg.dt
            dist = math.hypot(ex - self._px, ey - self._py)
            if fire and self._cooldown <= 0.0 and dist < 0.5:
                reward += 1.0
                self._cooldown = 0.2
                continue
            if dist < 0.08:
                self._hp -= 0.34
                reward -= 1.0
                continue
            if ey > -1.0:
                surviving.append([ex, ey, evx, evy])
        self._enemies = surviving
        next_potential = self._engagement_potential()
        if self.cfg.pbrs_weight > 0.0:
            reward += self.cfg.pbrs_weight * (
                self.cfg.gamma * next_potential - self._prev_potential
            )
        self._prev_potential = next_potential
        terminated = self._hp <= 0.0
        if terminated:
            reward -= 5.0
        truncated = self._step_count >= self.cfg.max_steps
        return self._build_obs(), float(reward), terminated, truncated, {"step": self._step_count}

    def close(self) -> None:
        """Terminate any active StarEaterRetro Node.js bridge process."""
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            self._proc.wait(timeout=3)
        self._proc = None
