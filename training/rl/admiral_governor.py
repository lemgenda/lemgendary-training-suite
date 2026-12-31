"""Autonomous RL Governor for LemNet Admiral (Buyer + Commander)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AdmiralStageSpec:
    """Typed specification for one LemNet Admiral curriculum stage."""

    name: str
    buyer: str
    commander: str
    round_range: tuple[int, int]
    ship_range: tuple[int, int]
    promote_win_rate: float


ADMIRAL_CURRICULUM_STAGES: tuple[AdmiralStageSpec, ...] = (
    AdmiralStageSpec(
        name="stage1_commander_vs_rules_buyer",
        buyer="rules",
        commander="model",
        round_range=(1, 15),
        ship_range=(0, 3),
        promote_win_rate=0.35,
    ),
    AdmiralStageSpec(
        name="stage2_buyer_vs_rules_commander",
        buyer="model",
        commander="rules",
        round_range=(1, 25),
        ship_range=(0, 5),
        promote_win_rate=0.35,
    ),
    AdmiralStageSpec(
        name="stage3_joint_mid",
        buyer="model",
        commander="model",
        round_range=(1, 40),
        ship_range=(0, 6),
        promote_win_rate=0.45,
    ),
    AdmiralStageSpec(
        name="stage4_joint_late",
        buyer="model",
        commander="model",
        round_range=(15, 55),
        ship_range=(4, 10),
        promote_win_rate=0.55,
    ),
)

DEFAULT_ADMIRAL_BUYER_LR = 2e-4
DEFAULT_ADMIRAL_CMD_LR = 1e-4
DEFAULT_ADMIRAL_MIN_LR = 2e-5


@dataclass(frozen=True)
class AdmiralGovernorDecision:
    """Hyperparameter and curriculum step emitted by :class:`AdmiralRLGovernor`."""

    stage_name: str
    buyer_mode: str
    commander_mode: str
    opponent: str
    start_round: int
    ship_level: int
    buyer_lr: float
    commander_lr: float
    entropy_coef: float
    xy_std: float
    nudge_note: str


class AdmiralRLGovernor:
    """Manages curriculum progression, decoupled LR/entropy, and DoD gates for LemNet Admiral."""

    def __init__(
        self,
        *,
        base_buyer_lr: float = DEFAULT_ADMIRAL_BUYER_LR,
        base_commander_lr: float = DEFAULT_ADMIRAL_CMD_LR,
        min_lr: float = DEFAULT_ADMIRAL_MIN_LR,
        base_entropy: float = 0.015,
        min_entropy: float = 0.002,
        target_win_rate: float = 0.55,
        target_damage_per_round: float = 0.50,
        stagnation_patience: int = 20,
    ) -> None:
        self.base_buyer_lr = base_buyer_lr
        self.base_commander_lr = base_commander_lr
        self.min_lr = min_lr
        self.base_entropy = base_entropy
        self.min_entropy = min_entropy
        self.target_win_rate = target_win_rate
        self.target_damage_per_round = target_damage_per_round
        self.stagnation_patience = stagnation_patience
        self.stage_bests: dict[str, float] = {}
        self.stage_win_rates: dict[str, float] = {}
        self.stagnant_epochs = 0
        self.nudge_remaining = 0
        self.best_win_rate = 0.0
        self.best_damage = 0.0

    def _active_stage_index(self) -> int:
        for idx, stage in enumerate(ADMIRAL_CURRICULUM_STAGES[:-1]):
            if self.stage_win_rates.get(stage.name, 0.0) < stage.promote_win_rate:
                return idx
        return len(ADMIRAL_CURRICULUM_STAGES) - 1

    def select_stage(self, epoch: int) -> tuple[str, str, str, str, int, int]:
        """Return ``(stage_name, buyer_mode, commander_mode, opponent, start_round, ship)``."""
        active_idx = self._active_stage_index()
        if active_idx > 0 and epoch % 4 == 0:
            stage = ADMIRAL_CURRICULUM_STAGES[(epoch // 4 - 1) % active_idx]
        else:
            stage = ADMIRAL_CURRICULUM_STAGES[active_idx]
        r_lo, r_hi = stage.round_range
        s_lo, s_hi = stage.ship_range
        start_round = r_lo + ((epoch - 1) % max(1, r_hi - r_lo + 1))
        ship_level = s_lo + ((epoch - 1) % max(1, s_hi - s_lo + 1))
        return (stage.name, stage.buyer, stage.commander, "bot", start_round, ship_level)

    def dod_met(
        self,
        *,
        win_rate: float,
        damage_per_round: float,
        beats_rules: bool = True,
    ) -> bool:
        """Return True when LemNet Admiral clears its target DoD."""
        return (
            win_rate >= self.target_win_rate
            and damage_per_round >= self.target_damage_per_round
            and beats_rules
        )

    def step(
        self,
        epoch: int,
        *,
        stage_name: str,
        mean_reward: float,
        win_rate: float,
        damage_per_round: float,
        min_entropy_seen: float,
    ) -> AdmiralGovernorDecision:
        """Update governor state after one epoch and emit next-epoch hyperparameters."""
        prev_best = self.stage_bests.get(stage_name, float("-inf"))
        if mean_reward > prev_best:
            self.stage_bests[stage_name] = mean_reward
            self.stagnant_epochs = 0
        else:
            self.stagnant_epochs += 1

        prev_wr = self.stage_win_rates.get(stage_name, 0.0)
        self.stage_win_rates[stage_name] = max(prev_wr, win_rate)
        self.best_win_rate = max(self.best_win_rate, win_rate)
        self.best_damage = max(self.best_damage, damage_per_round)

        progress = min(1.0, max(0.0, self.best_win_rate / max(0.1, self.target_win_rate)))
        b_lr = self.base_buyer_lr - (self.base_buyer_lr - self.min_lr) * progress
        c_lr = self.base_commander_lr - (self.base_commander_lr - self.min_lr) * progress
        ent = self.base_entropy - (self.base_entropy - self.min_entropy) * progress
        xy_std = 0.35 - (0.35 - 0.12) * progress
        note = ""

        if min_entropy_seen < 0.25:
            ent = max(ent, 0.03)
            note = "entropy_shield"
        elif self.stagnant_epochs >= self.stagnation_patience and self.nudge_remaining == 0:
            self.nudge_remaining = 8
            self.stagnant_epochs = 0
            note = "stagnation_nudge_start"

        if self.nudge_remaining > 0:
            b_lr = min(self.base_buyer_lr * 1.25, b_lr * 1.25)
            c_lr = min(self.base_commander_lr * 1.25, c_lr * 1.25)
            ent = min(0.03, ent * 1.5)
            self.nudge_remaining -= 1
            if not note:
                note = f"nudge_active({self.nudge_remaining})"

        next_stage, b_mode, c_mode, opp, s_round, ship_lvl = self.select_stage(epoch + 1)
        return AdmiralGovernorDecision(
            stage_name=next_stage,
            buyer_mode=b_mode,
            commander_mode=c_mode,
            opponent=opp,
            start_round=s_round,
            ship_level=ship_lvl,
            buyer_lr=b_lr,
            commander_lr=c_lr,
            entropy_coef=ent,
            xy_std=xy_std,
            nudge_note=note,
        )
