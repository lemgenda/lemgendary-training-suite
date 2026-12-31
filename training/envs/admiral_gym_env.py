"""Gym-style wrapper for StarEaterRetro LemNet Admiral (``role='lemnet'``) bridge."""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("lemtrain.envs.admiral")

BUYER_STATE_DIM = 31
BUYER_BASKET_DIM = 38
NUM_STRATEGIES = 7
BUYER_BUY_CHOICES = BUYER_BASKET_DIM + 1  # 38 goods + 1 stop choice
COMMANDER_STATE_DIM = 34
UNIT_ROWS = 15
UNIT_COLS = 17
NUM_ATTACKS = 17  # 1 own choice + 16 boss attacks
TRACK_ROWS = 16
TRACK_COLS = 12

ADMIRAL_HELDOUT_SEEDS: tuple[int, ...] = tuple(range(70001, 70051))  # 50 episodes
ADMIRAL_VAL_SEEDS: tuple[int, ...] = tuple(range(71001, 71021))  # 20 episodes


@dataclass(frozen=True)
class AdmiralEnvConfig:
    """Configuration for a LemNet Admiral bridge episode."""

    buyer: str = "model"  # "model" | "rules"
    commander: str = "model"  # "model" | "rules"
    opponent: str = "bot"  # "bot" | "model"
    rounds: int = 10
    start_round: int | None = None
    ship: int | None = None
    rpc_timeout_sec: float = 30.0


def _as_f32(value: Any, expected_shape: tuple[int, ...], name: str) -> np.ndarray:
    """Convert raw JSON list to float32 array and assert exact shape and finiteness."""
    arr = np.asarray(value, dtype=np.float32)
    if arr.shape != expected_shape:
        raise ValueError(f"Admiral field '{name}' shape {arr.shape} != expected {expected_shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Admiral field '{name}' contains non-finite values")
    return arr


def parse_buyer_obs(raw: dict[str, Any] | None) -> dict[str, np.ndarray] | None:
    """Validate and parse a ``turn == 'buyer'`` observation payload."""
    if raw is None:
        return None
    mask_arr = np.asarray(raw["mask"], dtype=np.float32)
    if mask_arr.shape not in ((NUM_STRATEGIES,), (BUYER_BUY_CHOICES,)):
        raise ValueError(
            f"Admiral buyer mask shape {mask_arr.shape} not in "
            f"{((NUM_STRATEGIES,), (BUYER_BUY_CHOICES,))}"
        )
    if not np.all(np.isfinite(mask_arr)):
        raise ValueError("Admiral buyer mask contains non-finite values")
    is_strategy = mask_arr.shape[0] == NUM_STRATEGIES
    return {
        "state": _as_f32(raw["state"], (BUYER_STATE_DIM,), "buyer.state"),
        "basket": _as_f32(raw["basket"], (BUYER_BASKET_DIM,), "buyer.basket"),
        "track": _as_f32(raw["track"], (TRACK_ROWS, TRACK_COLS), "buyer.track"),
        "mask": mask_arr,
        "is_strategy": np.asarray([1.0 if is_strategy else 0.0], dtype=np.float32),
    }


def parse_commander_obs(raw: dict[str, Any] | None) -> dict[str, np.ndarray] | None:
    """Validate and parse a ``turn == 'commander'`` observation payload."""
    if raw is None:
        return None
    return {
        "state": _as_f32(raw["state"], (COMMANDER_STATE_DIM,), "commander.state"),
        "track": _as_f32(raw["track"], (TRACK_ROWS, TRACK_COLS), "commander.track"),
        "units": _as_f32(raw["units"], (UNIT_ROWS, UNIT_COLS), "commander.units"),
        "unit_mask": _as_f32(raw["unit_mask"], (UNIT_ROWS,), "commander.unit_mask"),
        "attack_mask": _as_f32(
            raw["attack_mask"], (UNIT_ROWS, NUM_ATTACKS), "commander.attack_mask"
        ),
    }


def parse_admiral_response(resp: dict[str, Any]) -> dict[str, Any]:
    """Validate and parse one JSON response line from the LemNet Admiral bridge."""
    if "error" in resp:
        raise ValueError(f"StarEaterRetro Admiral bridge error: {resp['error']}")
    turn = str(resp.get("turn", ""))
    if turn not in ("buyer", "commander", "player", "over"):
        raise ValueError(f"Unknown Admiral turn: {turn!r}")
    rewards_raw = resp.get("rewards", {})
    rew_buyer = float(rewards_raw.get("buyer", 0.0))
    rew_cmd = float(rewards_raw.get("commander", 0.0))
    if not (np.isfinite(rew_buyer) and np.isfinite(rew_cmd)):
        raise ValueError(f"Non-finite Admiral rewards: {rewards_raw}")
    return {
        "turn": turn,
        "buyer": parse_buyer_obs(resp.get("buyer")) if turn == "buyer" else None,
        "commander": parse_commander_obs(resp.get("commander")) if turn == "commander" else None,
        "player": resp.get("player") if turn == "player" else None,
        "rewards": {"buyer": rew_buyer, "commander": rew_cmd},
        "terminated": bool(resp.get("terminated", False)),
        "truncated": bool(resp.get("truncated", False)),
        "info": dict(resp.get("info", {})),
    }


def format_commander_action(
    go: np.ndarray,
    xy: np.ndarray,
    hold: np.ndarray,
    attack: np.ndarray,
    reserve: int,
) -> dict[str, Any]:
    """Format Commander numpy outputs into the JSON ``admiral`` step payload."""
    units = [
        {
            "go": int(go[i] > 0.5),
            "x": float(max(-1.0, min(1.0, float(xy[i, 0])))),
            "y": float(max(-1.0, min(1.0, float(xy[i, 1])))),
            "hold": int(hold[i] > 0.5),
            "attack": int(attack[i]),
        }
        for i in range(UNIT_ROWS)
    ]
    return {"units": units, "reserve": int(reserve > 0.5)}


class AdmiralGymEnv:
    """Turn-based subprocess client for ``StarEaterRetro`` ``role='lemnet'`` episodes."""

    def __init__(
        self,
        cfg: AdmiralEnvConfig | None = None,
        bridge_cmd: list[str] | None = None,
        bridge_cwd: str | None = None,
        stderr_log: str | None = None,
    ) -> None:
        self.cfg = cfg or AdmiralEnvConfig()
        self._bridge_cmd = bridge_cmd or ["node", "scripts/training-bridge.ts"]
        self._bridge_cwd = bridge_cwd
        self._stderr_log = stderr_log
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_handle: Any = None

    def _ensure_bridge(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        stderr_target: Any = subprocess.DEVNULL
        if self._stderr_log:
            log_path = Path(self._stderr_log)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._stderr_handle = log_path.open("a", encoding="utf-8")
            stderr_target = self._stderr_handle
        self._proc = subprocess.Popen(
            self._bridge_cmd,
            cwd=self._bridge_cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr_target,
            text=True,
            bufsize=1,
        )
        return self._proc

    def send_raw(self, payload: dict[str, Any]) -> None:
        """Write one JSON command line to the bridge stdin."""
        proc = self._ensure_bridge()
        if proc.stdin is None:
            raise RuntimeError("Admiral bridge stdin is closed")
        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.flush()

    def recv_raw(self) -> dict[str, Any]:
        """Read and JSON-decode one line from the bridge stdout."""
        proc = self._ensure_bridge()
        if proc.stdout is None:
            raise RuntimeError("Admiral bridge stdout is closed")
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("Admiral bridge closed stdout unexpectedly")
        return json.loads(line)

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.send_raw(payload)
        return self.recv_raw()

    def describe(self) -> dict[str, Any]:
        """Return ``describe.admiral`` metadata from the real bridge."""
        resp = self._rpc({"cmd": "describe"})
        if "error" in resp:
            raise ValueError(f"Admiral describe error: {resp['error']}")
        admiral = resp.get("admiral")
        if not isinstance(admiral, dict):
            raise TypeError("Bridge describe response missing 'admiral' block")
        return admiral

    def reset(
        self,
        *,
        seed: int = 42,
        buyer: str | None = None,
        commander: str | None = None,
        opponent: str | None = None,
        start_round: int | None = None,
        rounds: int | None = None,
        ship: int | None = None,
    ) -> dict[str, Any]:
        """Start a new LemNet episode and return the first turn response."""
        payload: dict[str, Any] = {
            "cmd": "reset",
            "role": "lemnet",
            "seed": int(seed),
            "buyer": buyer or self.cfg.buyer,
            "commander": commander or self.cfg.commander,
            "opponent": opponent or self.cfg.opponent,
            "rounds": int(self.cfg.rounds if rounds is None else rounds),
        }
        rnd = self.cfg.start_round if start_round is None else start_round
        if rnd is not None:
            payload["round"] = int(rnd)
        shp = self.cfg.ship if ship is None else ship
        if shp is not None:
            payload["ship"] = int(shp)
        return parse_admiral_response(self._rpc(payload))

    def send_step(self, admiral_action: dict[str, Any]) -> None:
        """Pipeline one ``cmd='step'`` with an ``admiral`` action dict."""
        self.send_raw({"cmd": "step", "admiral": admiral_action})

    def recv_step(self) -> dict[str, Any]:
        """Receive and parse the response for a pipelined ``send_step``."""
        return parse_admiral_response(self.recv_raw())

    def step(self, admiral_action: dict[str, Any]) -> dict[str, Any]:
        """Advance the episode for the current turn (buyer, commander, or player)."""
        self.send_step(admiral_action)
        return self.recv_step()

    def close(self) -> None:
        """Terminate the bridge subprocess and close any stderr log handle."""
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5.0)
            except (OSError, subprocess.TimeoutExpired) as exc:
                logger.debug("Force-killing Admiral bridge after terminate error: %s", exc)
                self._proc.kill()
            self._proc = None
        if self._stderr_handle is not None:
            try:
                self._stderr_handle.close()
            except OSError as exc:
                logger.debug("Failed closing Admiral stderr handle: %s", exc)
            self._stderr_handle = None
