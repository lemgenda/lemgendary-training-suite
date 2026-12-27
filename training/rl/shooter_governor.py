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


PILOT_ROLES: tuple[str, ...] = ("campaign", "shepherd", "autopilot", "assassin")
ALL_ROLES: tuple[str, ...] = (*PILOT_ROLES, "admiral")
_ROLE_STAGE: dict[str, str] = {
    "campaign": "stage1_campaign",
    "shepherd": "stage2_defensive",
    "autopilot": "stage2_defensive",
    "assassin": "stage3_endless",
    "admiral": "stage4_skynet",
}


def _heads_pass(h: dict[str, float]) -> bool:
    """Return True when one role's policy/critic heads meet all 6 readiness gates."""
    if not h:
        return False
    m_ent = float(h.get("move_entropy", 9.9))
    m_top1 = float(h.get("move_top1", 0.0))
    f_rate = float(h.get("fire_rate", 0.0))
    d_rate = float(h.get("dash_rate", 0.0))
    aim_n = float(h.get("aim_norm", 0.0))
    v_loss = float(h.get("value_loss", 9.9))
    return (
        0.25 <= m_ent <= 1.20
        and m_top1 >= 0.55
        and 0.15 <= f_rate <= 0.80
        and 0.08 <= d_rate <= 0.70
        and 0.75 <= aim_n <= 1.38
        and v_loss <= 0.35
    )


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
        self.role_heads: dict[str, dict[str, float]] = {}
        self.role_history: dict[str, list[tuple[float, float]]] = {}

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

        if active_idx == 3 and self.role_history:
            if epoch % 5 not in (0, 2):
                weak = self._weakest_role()
                if weak is not None:
                    return weak[0], weak[1], horizon
            rot_role = ALL_ROLES[(epoch // 2) % len(ALL_ROLES)]
            return _ROLE_STAGE[rot_role], rot_role, horizon
        if active_idx < 3 and self.role_history and epoch % 20 == 0:
            return "stage4_skynet", "admiral", horizon

        # Adaptive anti-forgetting replay: scale pilot cadence from move_head deficit.
        replay_every = 2 if self.move_deficit >= 0.60 else 3 if self.move_deficit >= 0.25 else 5
        if active_idx > 0 and epoch % replay_every == 0:
            replay_idx = (epoch // replay_every - 1) % active_idx
            stage_name, roles = CURRICULUM_STAGES[replay_idx]
        else:
            stage_name, roles = CURRICULUM_STAGES[active_idx]
        return stage_name, roles[(epoch - 1) % len(roles)], horizon

    def _weakest_role(self) -> tuple[str, str] | None:
        """Return ``(stage_name, role_name)`` of the role furthest from DoD."""
        head_failing: list[tuple[float, str]] = []
        reward_deficits: list[tuple[float, str]] = []
        for role in ALL_ROLES:
            h = self.role_heads.get(role, {})
            if not _heads_pass(h):
                score = float(h.get("move_top1", 0.0)) - 0.5 * float(h.get("move_entropy", 2.2))
                head_failing.append((score, role))
                continue
            hist = self.role_history.get(role)
            r_goal = 10.0 if role == "admiral" else self.sota_target
            w_goal = 0.55 if role == "admiral" else 0.75
            avg_r = sum(r for r, _ in hist) / len(hist) if hist else -30.0
            avg_w = sum(w for _, w in hist) / len(hist) if hist else 0.0
            deficit = max(0.0, (r_goal - avg_r) / max(1.0, r_goal)) + max(0.0, w_goal - avg_w)
            reward_deficits.append((deficit, role))
        if head_failing:
            target = min(head_failing, key=lambda x: x[0])[1]
            return _ROLE_STAGE[target], target
        if reward_deficits:
            target = max(reward_deficits, key=lambda x: x[0])[1]
            return _ROLE_STAGE[target], target
        return None

    def all_stages_mastered(self) -> bool:
        """Return True only when all 4 curriculum stages meet their mastery thresholds."""
        return (
            self.stage_bests.get("stage1_campaign", float("-inf")) >= 0.50 * self.sota_target
            and self.stage_bests.get("stage2_defensive", float("-inf")) >= 0.65 * self.sota_target
            and self.stage_bests.get("stage3_endless", float("-inf")) >= 0.85 * self.sota_target
            and self.stage_bests.get("stage4_skynet", float("-inf")) >= 0.50 * self.sota_target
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
        """Return True when all 5 roles meet all 6 policy/critic head readiness gates."""
        if not self.role_heads:
            return _heads_pass(self.last_pilot_heads)
        return all(_heads_pass(self.role_heads.get(role, {})) for role in ALL_ROLES)

    def roles_ready(
        self,
        pilot_reward: float = 18.0,
        pilot_win_rate: float = 0.75,
        admiral_reward: float = 10.0,
        admiral_win_rate: float = 0.55,
    ) -> bool:
        """Return True when all 4 pilot roles and admiral meet rolling reward/win gates."""
        for role in PILOT_ROLES:
            hist = self.role_history.get(role)
            if not hist:
                return False
            avg_r = sum(r for r, _ in hist) / len(hist)
            avg_w = sum(w for _, w in hist) / len(hist)
            if avg_r < pilot_reward or avg_w < pilot_win_rate:
                return False
        adm_hist = self.role_history.get("admiral")
        if not adm_hist:
            return False
        adm_r = sum(r for r, _ in adm_hist) / len(adm_hist)
        adm_w = sum(w for _, w in adm_hist) / len(adm_hist)
        return adm_r >= admiral_reward and adm_w >= admiral_win_rate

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
            if self.move_deficit < 0.25:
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
            adm_hist = self.role_history.get("admiral")
            adm_avg = sum(r for r, _ in adm_hist) / len(adm_hist) if adm_hist else -1.0
            lr = min(lr, 1.5e-4 if adm_avg < 0.0 else 5e-5)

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
            move_ent_scale = round(max(0.0, 1.0 - 1.25 * next_def), 3)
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
