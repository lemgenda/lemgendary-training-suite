"""Smart RL Governor for ShooterAgentGRU: annealing, nudges, and mode/level curriculum."""

from __future__ import annotations

from dataclasses import dataclass

from models.shooter_agent import PILOT_ROLES

DEFAULT_BOSS_LEVELS: tuple[int, ...] = (15, 30, 45, 60, 75)

CURRICULUM_STAGES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("stage1_campaign_early", ("campaign",)),
    ("stage2_mid_defensive", ("campaign", "autopilot", "shepherd")),
    ("stage3_bosses_high", ("campaign",)),
    ("stage4_survival_roles", ("autopilot", "shepherd", "ant", "hunter", "assassin")),
)


@dataclass(frozen=True)
class GovernorDecision:
    """Hyperparameter and curriculum adjustments emitted by :class:`ShooterRLGovernor`."""

    lr: float
    entropy_coef: float
    rollout_steps: int
    stage_name: str
    role_name: str
    mode: str
    level: int
    nudge_note: str
    aim_std: float = 0.25
    move_ent_scale: float = 1.0
    fire_ent_scale: float = 1.0
    dash_ent_scale: float = 1.0
    aim_norm_reg: float = 0.0
    move_lr_mult: float = 1.0


def _heads_pass(h: dict[str, float]) -> bool:
    """Return True when one role's policy/critic heads meet readiness gates."""
    if not h:
        return False
    m_ent = float(h.get("move_entropy", 9.9))
    m_top1 = float(h.get("move_top1", 0.0))
    v_loss = float(h.get("value_loss", 9.9))
    return 0.25 <= m_ent <= 1.20 and m_top1 >= 0.55 and v_loss <= 0.35


class ShooterRLGovernor:
    """Autonomous RL governor managing LR/entropy annealing and mode/level curriculum.

    Only manages the 6 shared pilot roles (``PILOT_ROLES``). The ``admiral`` role
    flies the player's ship with reversed rewards and is trained separately.
    """

    def __init__(
        self,
        base_lr: float = 3e-4,
        min_lr: float = 5e-5,
        base_entropy: float = 0.01,
        min_entropy: float = 0.001,
        sota_target: float = 18.0,
        stagnation_patience: int = 25,
        horizon_ladder: tuple[int, ...] = (512, 1024, 2048),
        campaign_levels: int = 75,
        boss_levels: tuple[int, ...] = DEFAULT_BOSS_LEVELS,
    ) -> None:
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.base_entropy = base_entropy
        self.min_entropy = min_entropy
        self.sota_target = max(1.0, sota_target)
        self.stagnation_patience = stagnation_patience
        self.horizon_ladder = horizon_ladder or (512, 1024, 2048)
        self.campaign_levels = max(1, campaign_levels)
        self.survival_start = self.campaign_levels + 1
        self.boss_levels = tuple(
            lvl for lvl in boss_levels if 1 <= lvl <= self.campaign_levels
        ) or (self.campaign_levels,)
        self.best_reward = float("-inf")
        self.stage_bests: dict[str, float] = {}
        self.stagnant_epochs = 0
        self.nudge_remaining = 0
        self.move_deficit = 0.0
        self.last_pilot_heads: dict[str, float] = {}
        self.role_heads: dict[str, dict[str, float]] = {}
        self.role_history: dict[str, list[tuple[float, float]]] = {}

    def _level_for_stage(self, stage_name: str, role_name: str, epoch: int) -> tuple[str, int]:
        """Return ``(mode, level)`` valid for ``training-bridge.ts``."""
        if role_name != "campaign":
            # Survival starts at campaign_levels + 1 (76).
            offset = (epoch - 1) % 10
            return "endless", self.survival_start + offset
        if stage_name == "stage1_campaign_early":
            return "campaign", 1 + ((epoch - 1) % min(10, self.campaign_levels))
        if stage_name == "stage2_mid_defensive":
            span = max(1, min(45, self.campaign_levels) - 10)
            return "campaign", 11 + ((epoch - 1) % span)
        if stage_name == "stage3_bosses_high":
            # 50% targeted boss-level starts, 50% late campaign (46..75).
            if epoch % 2 == 1:
                return "campaign", self.boss_levels[(epoch // 2) % len(self.boss_levels)]
            low = min(46, self.campaign_levels)
            span = max(1, self.campaign_levels - low + 1)
            return "campaign", low + ((epoch // 2) % span)
        return "campaign", 1 + ((epoch - 1) % self.campaign_levels)

    def select_stage(self, epoch: int) -> tuple[str, str, str, int, int]:
        """Return ``(stage_name, role_name, mode, level, rollout_steps)``."""
        rungs = self.horizon_ladder
        r0 = rungs[0]
        r1 = rungs[min(1, len(rungs) - 1)]
        r2 = rungs[-1]
        s1 = self.stage_bests.get("stage1_campaign_early", float("-inf"))
        s2 = self.stage_bests.get("stage2_mid_defensive", float("-inf"))
        s3 = self.stage_bests.get("stage3_bosses_high", float("-inf"))
        if s1 < 0.50 * self.sota_target:
            active_idx, horizon = 0, r0
        elif s2 < 0.65 * self.sota_target:
            active_idx, horizon = 1, r1
        elif s3 < 0.85 * self.sota_target:
            active_idx, horizon = 2, r1
        else:
            active_idx, horizon = 3, r2

        # Anti-forgetting replay across earlier stages.
        replay_every = 2 if self.move_deficit >= 0.60 else 3 if self.move_deficit >= 0.25 else 5
        if active_idx > 0 and epoch % replay_every == 0:
            replay_idx = (epoch // replay_every - 1) % active_idx
            stage_name, roles = CURRICULUM_STAGES[replay_idx]
        else:
            stage_name, roles = CURRICULUM_STAGES[active_idx]
        role_name = roles[(epoch - 1) % len(roles)]
        mode, level = self._level_for_stage(stage_name, role_name, epoch)
        return stage_name, role_name, mode, level, horizon

    def all_stages_mastered(self) -> bool:
        """Return True when all 4 pilot curriculum stages meet their mastery thresholds."""
        return (
            self.stage_bests.get("stage1_campaign_early", float("-inf")) >= 0.50 * self.sota_target
            and self.stage_bests.get("stage2_mid_defensive", float("-inf"))
            >= 0.65 * self.sota_target
            and self.stage_bests.get("stage3_bosses_high", float("-inf")) >= 0.85 * self.sota_target
            and self.stage_bests.get("stage4_survival_roles", float("-inf"))
            >= 0.70 * self.sota_target
        )

    def record_role_outcome(
        self,
        role_name: str,
        mean_reward: float,
        win_rate: float,
        head_stats: dict[str, float] | None = None,
    ) -> None:
        """Record rolling (reward, win_rate) and latest head stats for one role."""
        hist = self.role_history.setdefault(role_name, [])
        hist.append((float(mean_reward), float(win_rate)))
        if len(hist) > 3:
            del hist[:-3]
        if head_stats:
            self.role_heads[role_name] = dict(head_stats)

    def heads_ready(self) -> bool:
        """Return True when all 6 pilot roles meet head readiness gates."""
        if not self.role_heads:
            return _heads_pass(self.last_pilot_heads)
        return all(_heads_pass(self.role_heads.get(role, {})) for role in PILOT_ROLES)

    def roles_ready(
        self,
        pilot_reward: float = 18.0,
        pilot_win_rate: float = 0.75,
    ) -> bool:
        """Return True when all 6 pilot roles meet rolling reward/win gates."""
        for role in PILOT_ROLES:
            hist = self.role_history.get(role)
            if not hist:
                return False
            avg_r = sum(r for r, _ in hist) / len(hist)
            avg_w = sum(w for _, w in hist) / len(hist)
            if avg_r < pilot_reward or avg_w < pilot_win_rate:
                return False
        return True

    def step(
        self,
        epoch: int,
        mean_reward: float,
        policy_entropy: float,
        stage_name: str = "stage1_campaign_early",
        head_stats: dict[str, float] | None = None,
    ) -> GovernorDecision:
        """Update governor state after an epoch and return next-epoch nudges."""
        prev_stage_best = self.stage_bests.get(stage_name, float("-inf"))
        if mean_reward > prev_stage_best:
            self.stage_bests[stage_name] = mean_reward
            self.stagnant_epochs = 0
        else:
            self.stagnant_epochs += 1
        self.best_reward = max(self.best_reward, mean_reward)

        stage_best = self.stage_bests.get(stage_name, 0.0)
        progress = min(1.0, max(0.0, stage_best / self.sota_target))
        lr = self.base_lr - (self.base_lr - self.min_lr) * progress
        ent = self.base_entropy - (self.base_entropy - self.min_entropy) * progress
        aim_std = 0.25 - (0.25 - 0.08) * progress
        note = ""

        if policy_entropy < 0.35:
            ent = max(ent, 0.025)
            note = "entropy_shield"
        elif self.stagnant_epochs >= self.stagnation_patience and self.nudge_remaining == 0:
            self.nudge_remaining = 10
            self.stagnant_epochs = 0
            note = "stagnation_nudge_start"

        if self.nudge_remaining > 0:
            lr = min(self.base_lr * 1.25, lr * 1.25)
            if self.move_deficit < 0.25:
                ent = min(0.025, ent * 1.5)
            self.nudge_remaining -= 1
            if not note:
                note = f"nudge_active({self.nudge_remaining})"

        if head_stats:
            self.last_pilot_heads = dict(head_stats)
            m_ent = float(head_stats.get("move_entropy", 0.0))
            m_top1 = float(head_stats.get("move_top1", 1.0))
            ent_def = max(0.0, (m_ent - 1.1) / 0.8) if m_ent > 0.0 else 0.0
            top1_def = max(0.0, (0.60 - m_top1) / 0.35) if m_top1 > 0.0 else 0.0
            self.move_deficit = min(1.0, max(ent_def, top1_def))

        next_stage, role_name, mode, level, rollout_steps = self.select_stage(epoch + 1)
        next_heads = self.role_heads.get(role_name) or head_stats or {}
        next_m_ent = float(next_heads.get("move_entropy", 0.0))
        next_m_top1 = float(next_heads.get("move_top1", 1.0))
        next_def = min(
            1.0,
            max(
                max(0.0, (next_m_ent - 1.1) / 0.8) if next_m_ent > 0.0 else 0.0,
                max(0.0, (0.60 - next_m_top1) / 0.35) if next_m_top1 > 0.0 else 0.0,
            ),
        )

        move_ent_scale, fire_ent_scale, dash_ent_scale = 1.0, 1.0, 1.0
        aim_norm_reg, move_lr_mult = 0.0, 1.0
        if 0.0 < next_m_ent < 0.35:
            move_ent_scale = 1.5
        elif next_def > 0.0:
            move_ent_scale = round(max(0.25, 1.0 - 0.75 * next_def), 3)
            move_lr_mult = round(1.0 + 1.50 * next_def, 3)
        if next_heads:
            f_rate = float(next_heads.get("fire_rate", 0.5))
            if f_rate < 0.10 or f_rate > 0.85:
                fire_ent_scale = 1.5
            d_rate = float(next_heads.get("dash_rate", 0.25))
            if d_rate < 0.08 or d_rate > 0.80:
                dash_ent_scale = 1.5
            if float(next_heads.get("aim_norm", 0.0)) > 1.35:
                aim_norm_reg = 0.03

        return GovernorDecision(
            lr=lr,
            entropy_coef=ent,
            rollout_steps=rollout_steps,
            stage_name=next_stage,
            role_name=role_name,
            mode=mode,
            level=level,
            nudge_note=note,
            aim_std=aim_std,
            move_ent_scale=move_ent_scale,
            fire_ent_scale=fire_ent_scale,
            dash_ent_scale=dash_ent_scale,
            aim_norm_reg=aim_norm_reg,
            move_lr_mult=move_lr_mult,
        )
