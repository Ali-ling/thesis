"""Tests for the independent v2 localized adaptation gate."""

from __future__ import annotations

import unittest

from analyze_local_adaptation_v2 import SCENARIOS, evaluate_gate


class LocalAdaptationV2GateTest(unittest.TestCase):
    def _rows(
        self,
        *,
        local_final: float = 30.0,
        random_final: float = 30.0,
        local_kl: float = 0.01,
        random_kl: float = 0.02,
    ) -> list[dict[str, object]]:
        result = []
        for scenario in SCENARIOS:
            for method in [
                "fixed",
                "decision",
                "decision_local_state",
                "random_local_state",
            ]:
                final = 30.0
                policy_kl = 0.01
                if method == "decision_local_state":
                    final = local_final
                    policy_kl = local_kl
                elif method == "random_local_state":
                    final = random_final
                    policy_kl = random_kl
                result.append(
                    {
                        "scenario": scenario,
                        "method": method,
                        "mean_final_value": final,
                        "mean_recovery_delay": 100.0,
                        "mean_epochs_post_change": 6.0,
                        "mean_unchanged_policy_kl": policy_kl,
                    }
                )
        return result

    def test_v2_passes_with_local_gain_and_equal_budget(self) -> None:
        self.assertTrue(evaluate_gate(self._rows(local_final=30.6))["all_checks_passed"])

    def test_v2_fails_with_higher_anchor_drift(self) -> None:
        gate = evaluate_gate(
            self._rows(
                local_final=30.6,
                local_kl=0.05,
                random_kl=0.01,
            )
        )
        self.assertFalse(gate["all_checks_passed"])
        self.assertFalse(gate["checks"]["anchor_kl_not_higher_than_random"])


if __name__ == "__main__":
    unittest.main()
