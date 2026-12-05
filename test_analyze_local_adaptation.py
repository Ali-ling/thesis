"""Tests for the decision-localized adaptation analysis."""

from __future__ import annotations

import unittest

from analyze_local_adaptation import SCENARIOS, evaluate_gate


class LocalAdaptationAnalysisTest(unittest.TestCase):
    def _rows(
        self,
        *,
        local_final: float = 30.0,
        random_final: float = 30.0,
        local_delay: float = 100.0,
        random_delay: float = 100.0,
        local_kl: float = 0.01,
        random_kl: float = 0.02,
        local_epochs: float = 6.0,
        random_epochs: float = 6.0,
    ) -> list[dict[str, object]]:
        rows = []
        for scenario in SCENARIOS:
            for method in [
                "fixed",
                "decision",
                "decision_local_weight",
                "random_local_weight",
            ]:
                final_value = 30.0
                recovery_delay = 100.0
                policy_kl = 0.01
                epochs = 6.0
                if method == "decision_local_weight":
                    final_value = local_final
                    recovery_delay = local_delay
                    policy_kl = local_kl
                    epochs = local_epochs
                elif method == "random_local_weight":
                    final_value = random_final
                    recovery_delay = random_delay
                    policy_kl = random_kl
                    epochs = random_epochs
                rows.append(
                    {
                        "scenario": scenario,
                        "method": method,
                        "mean_final_value": final_value,
                        "mean_post_change_min_value": final_value - 1.0,
                        "mean_recovery_delay": recovery_delay,
                        "mean_unchanged_policy_kl": policy_kl,
                        "mean_epochs_post_change": epochs,
                    }
                )
        return rows

    def test_gate_passes_with_localized_gain_and_equal_budget(self) -> None:
        gate = evaluate_gate(self._rows(local_final=30.6))
        self.assertTrue(gate["all_checks_passed"])

    def test_gate_fails_with_unequal_epoch_budget(self) -> None:
        gate = evaluate_gate(self._rows(local_epochs=9.0, random_epochs=6.0))
        self.assertFalse(gate["checks"]["local_random_equal_epoch_budget"])
        self.assertFalse(gate["all_checks_passed"])

    def test_gate_fails_without_localization_advantage(self) -> None:
        gate = evaluate_gate(
            self._rows(local_final=29.0, random_final=30.0)
        )
        self.assertFalse(gate["all_checks_passed"])


if __name__ == "__main__":
    unittest.main()
