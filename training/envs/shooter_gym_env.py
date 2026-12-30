"""Gymnasium-style top-down arcade shooter environment with StarEaterRetro Node.js bridge."""

from __future__ import annotations

import json
import logging
import math
import queue
import random
import subprocess
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

STATUS_NAMES: tuple[str, ...] = (
    "shieldReady",
    "shieldActive",
    "ionReady",
    "starPower",
    "freeze",
    "bossSlow",
    "gun",
    "beamReady",
    "beamFiring",
    "beamEnergy",
    "levelDone",
    "inPlay",
    "boss",
    "warped",
    "combo",
    "lives",
    "mission.killAll",
    "mission.hunt",
    "mission.survive",
    "mission.waves",
    "mission.bosses",
)
STATUS_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(STATUS_NAMES)}


@dataclass(frozen=True)
class ShooterEnvConfig:
    """Observation and episode configuration for :class:`ShooterGymEnv`."""

    ego_dim: int = 16
    entity_dim: int = 8
    max_entities: int = 32
    status_dim: int = len(STATUS_NAMES)
    max_steps: int = 3600
    dt: float = 1.0 / 60.0
    arena_half: float = 1.0
    domain_randomization: bool = True
    pbrs_weight: float = 0.05
    gamma: float = 0.99
    bridge_mode: str = "real"
    rpc_timeout_sec: float = 15.0
    stderr_log_path: str | None = None
    extra_life_penalty: float = 0.0


def bridge_command_for_mode(bridge_mode: str) -> list[str]:
    """Return the Node.js command for ``real`` or ``legacy`` StarEaterRetro bridge."""
    if bridge_mode == "legacy":
        return ["node", "scripts/headless_bridge.mjs"]
    if bridge_mode == "real":
        return ["node", "scripts/training-bridge.ts"]
    raise ValueError(f"Unsupported bridge_mode: {bridge_mode!r} (expected 'real' or 'legacy')")


class ShooterGymEnv:
    """Deterministic top-down shooter environment for BC/PPO training.

    When ``bridge_cmd`` is provided (e.g. ``["node", "scripts/training-bridge.ts"]``
    or legacy ``["node", "scripts/headless_bridge.mjs"]``), steps are forwarded over
    JSON-lines stdin/stdout to ``StarEaterRetro``. Otherwise a fast deterministic
    built-in arena simulator runs in-process for unit tests.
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
        self._stderr_file: Any = None
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self._reader_thread: threading.Thread | None = None
        self._restart_count = 0
        self._last_reset_kwargs: dict[str, Any] = {}
        self._prev_bridge_lives: int | None = None
        self._rng = random.Random(0)
        self._step_count = 0
        self._px = 0.0
        self._py = 0.0
        self._hp = 1.0
        self._cooldown = 0.0
        self._enemies: list[list[float]] = []
        self._prev_potential = 0.0

    @property
    def restart_count(self) -> int:
        """Number of times the bridge subprocess was restarted after crash/hang."""
        return self._restart_count

    def _stdout_reader(self, proc: subprocess.Popen[str], out_q: queue.Queue[str | None]) -> None:
        """Read lines from bridge stdout into a queue so RPC calls can enforce timeouts."""
        if proc.stdout is None:
            out_q.put(None)
            return
        try:
            for line in proc.stdout:
                out_q.put(line)
        except (OSError, ValueError) as exc:
            logger.debug("Bridge stdout reader terminated: %s", exc)
        finally:
            out_q.put(None)

    def _start_bridge(self) -> subprocess.Popen[str]:
        if not self._bridge_cmd:
            raise RuntimeError("bridge_cmd is not configured")
        self._stdout_queue = queue.Queue()
        stderr_target: Any = subprocess.DEVNULL
        if self.cfg.stderr_log_path:
            from pathlib import Path

            log_p = Path(self.cfg.stderr_log_path)
            log_p.parent.mkdir(parents=True, exist_ok=True)
            self._stderr_file = log_p.open("a", encoding="utf-8")
            stderr_target = self._stderr_file
        proc = subprocess.Popen(
            self._bridge_cmd,
            cwd=self._bridge_cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr_target,
            text=True,
            bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._proc = proc
        self._reader_thread = threading.Thread(
            target=self._stdout_reader,
            args=(proc, self._stdout_queue),
            daemon=True,
        )
        self._reader_thread.start()
        return proc

    def _ensure_bridge(self) -> subprocess.Popen[str]:
        if self._proc is None or self._proc.poll() is not None:
            return self._start_bridge()
        return self._proc

    def _restart_bridge(self, reason: str) -> None:
        logger.warning("Restarting StarEaterRetro bridge (%s)", reason)
        self.close()
        self._restart_count += 1
        self._start_bridge()

    def _bridge_rpc(self, payload: dict[str, Any], allow_retry: bool = False) -> dict[str, Any]:
        for attempt in range(2 if allow_retry else 1):
            proc = self._ensure_bridge()
            if proc.stdin is None or proc.stdout is None:
                raise RuntimeError("Bridge pipes unavailable")
            try:
                proc.stdin.write(json.dumps(payload) + "\n")
                proc.stdin.flush()
                line = self._stdout_queue.get(timeout=self.cfg.rpc_timeout_sec)
            except (OSError, queue.Empty) as exc:
                self._restart_bridge(f"{type(exc).__name__}: {exc}")
                if attempt == 0 and allow_retry:
                    continue
                raise RuntimeError(f"StarEaterRetro bridge RPC failed: {exc}") from exc
            if not line:
                self._restart_bridge("bridge closed stdout")
                if attempt == 0 and allow_retry:
                    continue
                raise RuntimeError("StarEaterRetro bridge closed stdout")
            resp = json.loads(line)
            if isinstance(resp, dict) and "error" in resp:
                raise ValueError(f"StarEaterRetro bridge error: {resp['error']}")
            return resp
        raise RuntimeError("StarEaterRetro bridge RPC exhausted retries")

    def describe(self) -> dict[str, Any]:
        """Query status field names and campaign level count from the bridge."""
        if self._bridge_cmd and self.cfg.bridge_mode == "real":
            return self._bridge_rpc({"cmd": "describe"}, allow_retry=True)
        return {"status": list(STATUS_NAMES), "levels": 75}

    def _parse_obs(self, resp: dict[str, Any]) -> dict[str, np.ndarray]:
        raw_status = resp.get("status")
        if raw_status is None:
            status = np.zeros(self.cfg.status_dim, dtype=np.float32)
        else:
            status = np.asarray(raw_status, dtype=np.float32)
        return {
            "ego": np.asarray(resp["ego"], dtype=np.float32),
            "entities": np.asarray(resp["entities"], dtype=np.float32),
            "entity_mask": np.asarray(resp["entity_mask"], dtype=np.float32),
            "status": status,
        }

    def _build_obs(self) -> dict[str, np.ndarray]:
        ego = np.zeros(self.cfg.ego_dim, dtype=np.float32)
        ego[0], ego[1] = self._px, self._py
        ego[4] = 1.0  # cos(0)
        ego[6] = self._hp
        ego[7] = 1.0  # shield
        ego[8] = self._cooldown
        ego[11] = 1.0  # ammo
        ego[12] = 0.1  # level / 10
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
            entities[idx, 4] = 1.0  # enemy type id
            entities[idx, 6] = 1.0  # enemy hp
            mask[idx] = 1.0
        status = np.zeros(self.cfg.status_dim, dtype=np.float32)
        status[STATUS_INDEX["shieldReady"]] = 1.0
        status[STATUS_INDEX["gun"]] = 1.0
        status[STATUS_INDEX["inPlay"]] = 1.0
        status[STATUS_INDEX["lives"]] = self._hp
        return {"ego": ego, "entities": entities, "entity_mask": mask, "status": status}

    def reset(
        self,
        seed: int | None = None,
        role: str = "campaign",
        mode: str | None = None,
        level: int | None = None,
        max_steps: int | None = None,
        pilot: str | None = None,
        ship: int | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Reset episode state deterministically and return ``(obs, info)``."""
        is_wingman = role in ("berserker", "sentinel", "pirate")
        eff_mode = mode
        eff_level = level
        if is_wingman:
            if eff_mode == "campaign":
                raise ValueError(f"Wingman role {role!r} is only valid in Survival (endless) mode")
            eff_mode = "endless"
            if eff_level is not None and eff_level < 76:
                raise ValueError(f"Wingman role {role!r} requires level >= 76, got {eff_level}")
        self._last_reset_kwargs = {
            "seed": seed,
            "role": role,
            "mode": eff_mode,
            "level": eff_level,
            "max_steps": max_steps,
            "pilot": pilot,
            "ship": ship,
        }
        if self._bridge_cmd:
            payload: dict[str, Any] = {"cmd": "reset", "role": role}
            if seed is not None:
                payload["seed"] = seed
            if self.cfg.bridge_mode == "real":
                if eff_mode is not None:
                    payload["mode"] = eff_mode
                if eff_level is not None:
                    payload["level"] = eff_level
                if max_steps is not None:
                    payload["max_steps"] = max_steps
                if pilot is not None:
                    payload["pilot"] = str(pilot)
                if ship is not None:
                    payload["ship"] = int(ship)
            resp = self._bridge_rpc(payload, allow_retry=True)
            info = dict(resp.get("info", {}))
            self._prev_bridge_lives = int(info["lives"]) if "lives" in info else None
            return self._parse_obs(resp), info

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

    def _format_bridge_action(self, action: dict[str, Any]) -> dict[str, Any]:
        formatted: dict[str, Any] = {
            "move_dir": int(action.get("move_dir", action.get("move", 0))),
            "aim_x": float(action.get("aim_x", 1.0)),
            "aim_y": float(action.get("aim_y", 0.0)),
            "fire": int(bool(action.get("fire", 0))),
            "dash": int(bool(action.get("dash", 0))),
        }
        if self.cfg.bridge_mode == "real":
            if "ion" in action:
                formatted["ion"] = int(bool(action["ion"]))
            if "beam" in action:
                formatted["beam"] = int(bool(action["beam"]))
        return formatted

    def send_step(self, action: dict[str, Any]) -> None:
        """Send a step command to the bridge without blocking for the response."""
        if not self._bridge_cmd:
            self._pending_local_action = action
            return
        proc = self._ensure_bridge()
        if proc.stdin is None:
            raise RuntimeError("Bridge stdin unavailable")
        payload = {"cmd": "step", "action": self._format_bridge_action(action)}
        try:
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
        except OSError as exc:
            self._restart_bridge(f"{type(exc).__name__}: {exc}")
            raise RuntimeError(f"StarEaterRetro bridge send_step failed: {exc}") from exc

    def _apply_extra_life_penalty(
        self, reward: float, info: dict[str, Any]
    ) -> tuple[float, dict[str, Any]]:
        """Add ``extra_life_penalty`` once per lost life (including the last)."""
        extra = 0.0
        if "lives" in info:
            cur_lives = int(info["lives"])
            if self._prev_bridge_lives is not None and cur_lives < self._prev_bridge_lives:
                lost = self._prev_bridge_lives - cur_lives
                extra = self.cfg.extra_life_penalty * lost
            self._prev_bridge_lives = cur_lives
        if extra != 0.0:
            info = dict(info)
            info["extra_life_penalty"] = extra
            reward += extra
        return reward, info

    def recv_step(self) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Read the response to a previously sent ``send_step`` call."""
        if not self._bridge_cmd:
            return self.step(getattr(self, "_pending_local_action", {}))
        try:
            line = self._stdout_queue.get(timeout=self.cfg.rpc_timeout_sec)
        except queue.Empty as exc:
            self._restart_bridge(f"Timeout: {exc}")
            obs, info = self.reset(**self._last_reset_kwargs)
            info["worker_restarted"] = True
            return obs, 0.0, False, True, info
        if not line:
            self._restart_bridge("bridge closed stdout")
            obs, info = self.reset(**self._last_reset_kwargs)
            info["worker_restarted"] = True
            return obs, 0.0, False, True, info
        resp = json.loads(line)
        if isinstance(resp, dict) and "error" in resp:
            raise ValueError(f"StarEaterRetro bridge error: {resp['error']}")
        rew, info = self._apply_extra_life_penalty(
            float(resp["reward"]), dict(resp.get("info", {}))
        )
        return (
            self._parse_obs(resp),
            rew,
            bool(resp["terminated"]),
            bool(resp["truncated"]),
            info,
        )

    def step(
        self, action: dict[str, Any]
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Advance simulation by one fixed tick and return Gym 5-tuple."""
        if self._bridge_cmd:
            payload = {"cmd": "step", "action": self._format_bridge_action(action)}
            try:
                resp = self._bridge_rpc(payload, allow_retry=False)
            except RuntimeError as exc:
                logger.error("Bridge crashed/hung on step (%s); restarting episode", exc)
                obs, info = self.reset(**self._last_reset_kwargs)
                info["worker_restarted"] = True
                return obs, 0.0, False, True, info
            rew, info = self._apply_extra_life_penalty(
                float(resp["reward"]), dict(resp.get("info", {}))
            )
            return (
                self._parse_obs(resp),
                rew,
                bool(resp["terminated"]),
                bool(resp["truncated"]),
                info,
            )

        self._step_count += 1
        move = int(action.get("move_dir", action.get("move", 0)))
        fire = bool(action.get("fire", False))
        dirs = [
            (0.0, 0.0),
            (0.0, 1.0),
            (0.7, 0.7),
            (1.0, 0.0),
            (0.7, -0.7),
            (0.0, -1.0),
            (-0.7, -0.7),
            (-1.0, 0.0),
            (-0.7, 0.7),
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
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=3)
            self._proc = None
        if self._stderr_file is not None:
            try:
                self._stderr_file.close()
            except OSError as exc:
                logger.debug("Failed closing bridge stderr log: %s", exc)
            self._stderr_file = None
