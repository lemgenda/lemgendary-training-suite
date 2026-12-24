"""Self-play opponent league pool for ShooterAgentGRU."""

from __future__ import annotations

import copy
import random
from typing import Any

import torch
from torch.distributions import Categorical

from models.shooter_agent import ShooterAgentGRU


class OpponentLeaguePool:
    """Rolling pool of historical ShooterAgentGRU snapshots for self-play.

    Sampling policy:
    - 20% scripted bot (returns ``None``)
    - 50% most recent snapshot (latest self)
    - 30% uniform random historical snapshot (anti-cycling)
    """

    def __init__(self, max_size: int = 8, seed: int = 0) -> None:
        self.max_size = max(1, max_size)
        self._rng = random.Random(seed)
        self._snapshots: list[dict[str, torch.Tensor]] = []

    def __len__(self) -> int:
        return len(self._snapshots)

    def add_snapshot(self, agent: ShooterAgentGRU) -> None:
        """Store a detached CPU state_dict copy of ``agent``."""
        cpu_state = {
            k: v.detach().cpu().clone() for k, v in agent.state_dict().items()
        }
        self._snapshots.append(cpu_state)
        if len(self._snapshots) > self.max_size:
            self._snapshots.pop(0)

    def sample_state(self) -> dict[str, torch.Tensor] | None:
        """Sample a league opponent state_dict, or ``None`` for scripted fallback."""
        if not self._snapshots:
            return None
        roll = self._rng.random()
        if roll < 0.20:
            return None
        if roll < 0.70 or len(self._snapshots) == 1:
            return copy.deepcopy(self._snapshots[-1])
        idx = self._rng.randrange(0, len(self._snapshots) - 1)
        return copy.deepcopy(self._snapshots[idx])

    @staticmethod
    def select_opponent_move(
        opponent: ShooterAgentGRU,
        obs: dict[str, Any],
        h_in: torch.Tensor,
        device: torch.device,
    ) -> tuple[int, torch.Tensor]:
        """Run one no-grad inference step for a league opponent."""
        ego_t = torch.from_numpy(obs["ego"]).to(device).view(1, 1, -1)
        ent_t = torch.from_numpy(obs["entities"]).to(device).unsqueeze(0).unsqueeze(0)
        msk_t = torch.from_numpy(obs["entity_mask"]).to(device).view(1, 1, -1)
        with torch.no_grad():
            out = opponent(ego_t, ent_t, h_in=h_in, entity_mask=msk_t)
            move = int(Categorical(logits=out["move_logits"].squeeze(1)).sample().item())
        return move, out["h_out"]
