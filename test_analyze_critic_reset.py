"""Tests for the critic-reset development analysis."""

from __future__ import annotations

import unittest

import numpy as np

from analyze_critic_reset import (
    SCENARIOS,
    bootstrap_mean_interval,
    evaluate_gate,
)


class CriticResetAnalysisTest(unittest.TestCase):
    def test_bootstrap_interval_is_deterministic(self) -> None:
        values = np.asarray([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        left = bootstrap_mean_interval(values, seed=17, samples=500)
        right = bootstrap_mean_interval(values, seed=17, samples=500)
        self.assertEqual(left, right)
        self.assertLessEqual(left[0], left[1])

    def test_gate_requires_gain_recovery_and_no_unexpected_reset(self) -> None:
        rows = []
        for scenario in SCENARIOS:
            for method in ["fixed", "decision", "decision_critic_reset"]:
                base_value = 30.0
                final_value = base_value
                if scenario == "global_flip":
                    if method == "decision":
                        final_value = 25.0
                    elif method == "decision_critic_reset":
                        final_value = 26.0
                reset_events = (
                    1
                    if method == "decision_critic_reset"
                    and scenario in {"global_flip", "gradual_flip"}
                    else 0
                )
                rows.append(
                    {
                        "scenario": scenario,
                        "method": method,
                        "mean_final_value": final_value,
                        "mean_post_change_min_value": final_value - 1.0,
                        "mean_recovery_delay": 100.0 if method != "decision_critic_reset" else 90.0,
                        "reset_events": reset_events,
                        "total_reset_seconds": 0.01 if reset_events else 0.0,
                    }
                )

        gate = evaluate_gate(rows)

        self.assertTrue(gate["all_checks_passed"])
        self.assertEqual(gate["eligible_change_scenarios"], ["global_flip"])

    def test_gate_fails_if_reset_fires_in_stable_environment(self) -> None:
        rows = []
        for scenario in SCENARIOS:
            for method in ["fixed", "decision", "decision_critic_reset"]:
                rows.append(
                    {
                        "scenario": scenario,
                        "method": method,
                        "mean_final_value": 30.0,
                        "mean_post_change_min_value": 29.0,
                        "mean_recovery_delay": 100.0,
                        "reset_events": 1
                        if scenario == "stable"
                        and method == "decision_critic_reset"
                        else 0,
                        "total_reset_seconds": 0.01,
                    }
                )

        gate = evaluate_gate(rows)

        self.assertFalse(gate["all_checks_passed"])
        self.assertFalse(gate["checks"]["stable_reward_reset_events_zero"])


if __name__ == "__main__":
    unittest.main()
