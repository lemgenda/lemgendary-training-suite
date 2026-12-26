"""Smart RL Governor for ShooterAgentGRU: annealing, stagnation nudges, and stage gates."""

from __future__ import annotations

from dataclasses import dataclass

CURRICULUM_STAGES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("stage1_campaign", ("campaign",)),
    ("stage2_defensive", ("autopilot", "shepherd")),
    ("stage3_endless", ("ant", "hunter", "assassin")),
    ("stage4_skynet", ("admiral",)),
)


@dataclass(frozen=True)
class GovernorDecision:
    """Hyperparameter and curriculum adjustments emitted by :class:`ShooterRLGovernor`."""

    lr: float
    entropy_coef: float
    rollout_steps: int
    stage_name: str
    role_name: str
    nudge_note: str
    aim_std: float = 0.25
    move_ent_scale: float = 1.0
    fire_ent_scale: float = 1.0
    dash_ent_scale: float = 1.0
    aim_norm_reg: float = 0.0
    move_lr_mult: float = 1.0


class ShooterRLGovernor:
    """Autonomous RL governor managing LR/entropy annealing and stagnation nudges."""

    def __init__(
        self,
        base_lr: float = 3e-4,
        min_lr: float = 5e-5,
        base_entropy: float = 0.01,
        min_entropy: float = 0.001,
        sota_target: float = 18.0,
        stagnation_patience: int = 25,
        horizon_ladder: tuple[int, ...] = (512, 1024, 2048),
    ) -> None:
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.base_entropy = base_entropy
        self.min_entropy = min_entropy
        self.sota_target = max(1.0, sota_target)
        self.stagnation_patience = stagnation_patience
        self.horizon_ladder = horizon_ladder or (512, 1024, 2048)
        self.best_reward = float("-inf")
        self.stage_bests: dict[str, float] = {}
        self.stagnant_epochs = 0
        self.nudge_remaining = 0
        self.move_deficit = 0.0
        self.last_pilot_heads: dict[str, float] = {}

    def select_stage(self, epoch: int) -> tuple[str, str, int]:
        """Return ``(stage_name, role_name, rollout_steps)`` via per-stage mastery."""
        rungs = self.horizon_ladder
        r0 = rungs[0]
        r1 = rungs[min(1, len(rungs) - 1)]
        r2 = rungs[-1]
        s1 = self.stage_bests.get("stage1_campaign", float("-inf"))
        s2 = self.stage_bests.get("stage2_defensive", float("-inf"))
        s3 = self.stage_bests.get("stage3_endless", float("-inf"))
        if s1 < 0.50 * self.sota_target:
            active_idx, horizon = 0, r0
        elif s2 < 0.65 * self.sota_target:
            active_idx, horizon = 1, r1
        elif s3 < 0.85 * self.sota_target:
            active_idx, horizon = 2, r1
        else:
            active_idx, horizon = 3, r2

        # Adaptive anti-forgetting replay: scale pilot cadence from move_head deficit.
        replay_every = 2 if self.move_deficit >= 0.60 else 3 if self.move_deficit >= 0.25 else 5
        if active_idx > 0 and epoch % replay_every == 0:
            replay_idx = (epoch // replay_every - 1) % active_idx
            stage_name, roles = CURRICULUM_STAGES[replay_idx]
        else:
            stage_name, roles = CURRICULUM_STAGES[active_idx]
        return stage_name, roles[(epoch - 1) % len(roles)], horizon

    def all_stages_mastered(self) -> bool:
        """Return True only when all 4 curriculum stages meet their mastery thresholds."""
        return (
            self.stage_bests.get("stage1_campaign", float("-inf")) >= 0.50 * self.sota_target
            and self.stage_bests.get("stage2_defensive", float("-inf")) >= 0.65 * self.sota_target
            and self.stage_bests.get("stage3_endless", float("-inf")) >= 0.85 * self.sota_target
            and self.stage_bests.get("stage4_skynet", float("-inf")) >= 0.50 * self.sota_target
        )

    def heads_ready(self) -> bool:
        """Return True when all policy/critic heads meet gameplay readiness gates."""
        h = self.last_pilot_heads
        if not h:
            return False
        m_ent = float(h.get("move_entropy", 9.9))
        m_top1 = float(h.get("move_top1", 0.0))
        f_rate = float(h.get("fire_rate", 0.0))
        d_rate = float(h.get("dash_rate", 0.0))
        aim_n = float(h.get("aim_norm", 0.0))
        v_loss = float(h.get("value_loss", 9.9))
        return (
            m_ent <= 1.20
            and m_top1 >= 0.55
            and 0.15 <= f_rate <= 0.80
            and 0.08 <= d_rate <= 0.70
            and 0.75 <= aim_n <= 1.38
            and v_loss <= 0.35
        )

    def step(
        self,
        epoch: int,
        mean_reward: float,
        policy_entropy: float,
        stage_name: str = "stage1_campaign",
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

        # Anneal LR/entropy from the active stage's mastery, not a prior stage's peak.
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
            ent = min(0.025, ent * 1.5)
            self.nudge_remaining -= 1
            if not note:
                note = f"nudge_active({self.nudge_remaining})"

        if head_stats:
            if stage_name != "stage4_skynet":
                self.last_pilot_heads = dict(head_stats)
            m_ent = float(head_stats.get("move_entropy", 0.0))
            m_top1 = float(head_stats.get("move_top1", 1.0))
            ent_def = max(0.0, (m_ent - 1.1) / 0.8) if m_ent > 0.0 else 0.0
            top1_def = max(0.0, (0.60 - m_top1) / 0.35) if m_top1 > 0.0 else 0.0
            self.move_deficit = min(1.0, max(ent_def, top1_def))

        stage_name, role_name, rollout_steps = self.select_stage(epoch + 1)
        if stage_name == "stage4_skynet":
            lr = min(lr, 5e-5)

        move_ent_scale, fire_ent_scale, dash_ent_scale = 1.0, 1.0, 1.0
        aim_norm_reg, move_lr_mult = 0.0, 1.0
        if head_stats and stage_name != "stage4_skynet":
            if self.move_deficit > 0.0:
                move_ent_scale = round(max(0.20, 1.0 - 0.80 * self.move_deficit), 3)
                move_lr_mult = round(1.0 + 0.80 * self.move_deficit, 3)
            f_rate = float(head_stats.get("fire_rate", 0.5))
            if f_rate < 0.10 or f_rate > 0.85:
                fire_ent_scale = 1.5
            d_rate = float(head_stats.get("dash_rate", 0.25))
            if d_rate < 0.08 or d_rate > 0.80:
                dash_ent_scale = 1.5
            if float(head_stats.get("aim_norm", 0.0)) > 1.35:
                aim_norm_reg = 0.01

        return GovernorDecision(
            lr=lr,
            entropy_coef=ent,
            rollout_steps=rollout_steps,
            stage_name=stage_name,
            role_name=role_name,
            nudge_note=note,
            aim_std=aim_std,
            move_ent_scale=move_ent_scale,
            fire_ent_scale=fire_ent_scale,
            dash_ent_scale=dash_ent_scale,
            aim_norm_reg=aim_norm_reg,
            move_lr_mult=move_lr_mult,
        )
