"""Unit tests for ShooterRLGovernor (wingmen/DoD) and AdmiralRLGovernor."""

from __future__ import annotations

import unittest

from training.rl.admiral_governor import AdmiralRLGovernor
from training.rl.shooter_governor import (
    DEFAULT_S2_LR,
    ShooterRLGovernor,
)


class TestRLGovernors(unittest.TestCase):
    """Verify curriculum progression, S2 defaults, nudges, and DoD gates."""

    def test_shooter_governor_s2_defaults_and_wingmen_dod(self) -> None:
        """ShooterRLGovernor uses S2 LR default, schedules wingmen, and evaluates DoD."""
        gov = ShooterRLGovernor(include_wingmen=True)
        self.assertEqual(gov.base_lr, DEFAULT_S2_LR)
        # Promote through pilot stages to reach stage5_wingmen
        gov.stage_bests.update(
            {
                "stage1_campaign_early": 12.0,
                "stage2_mid_defensive": 14.0,
                "stage3_bosses_high": 16.0,
                "stage4_survival_roles": 15.0,
            }
        )
        stage_name, role_name, mode, level, _ = gov.select_stage(1)
        self.assertEqual(stage_name, "stage5_wingmen")
        self.assertIn(role_name, ("berserker", "sentinel", "pirate"))
        self.assertEqual(mode, "endless")
        self.assertGreaterEqual(level, 76)

        self.assertFalse(gov.all_dod_met())
        gov.record_eval_dod(
            star_cleared=0.5875,
            star_med_items=10.0,
            mini_boss_beaten_pct=97.5,
            big_boss_beaten_pct=35.0,
            big_boss_hp_removed=0.777,
            campaign_forgetting_ci_lo=0.05,
            wingmen_results={
                "berserker": (0.2, 1.0),
                "sentinel": (0.1, 2.0),
                "pirate": (0.3, 5.0),
            },
        )
        self.assertTrue(gov.all_dod_met())

        # Forgetting breach fails DoD
        gov.record_eval_dod(campaign_forgetting_ci_lo=-0.08)
        self.assertFalse(gov.all_dod_met())

    def test_admiral_governor_curriculum_and_dod(self) -> None:
        """AdmiralRLGovernor promotes through stages, shields entropy, and gates DoD."""
        gov = AdmiralRLGovernor(stagnation_patience=2)
        s0, b0, c0, opp0, _, _ = gov.select_stage(1)
        self.assertEqual(
            (s0, b0, c0, opp0),
            ("stage1_commander_vs_rules_buyer", "rules", "model", "bot"),
        )

        dec = gov.step(
            1,
            stage_name=s0,
            mean_reward=2.0,
            win_rate=0.40,
            damage_per_round=0.45,
            min_entropy_seen=0.10,
        )
        self.assertEqual(dec.nudge_note, "entropy_shield")
        self.assertEqual(dec.stage_name, "stage2_buyer_vs_rules_commander")
        self.assertTrue(
            gov.dod_met(win_rate=0.60, damage_per_round=0.55, beats_rules=True)
        )
        self.assertFalse(
            gov.dod_met(win_rate=0.60, damage_per_round=0.55, beats_rules=False)
        )


if __name__ == "__main__":
    unittest.main()
