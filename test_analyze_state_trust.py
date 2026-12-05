"""Tests for the evidence-driven state trust-region gate."""

from __future__ import annotations

import unittest

from analyze_state_trust import SCENARIOS, evaluate_gate


class StateTrustAnalysisTest(unittest.TestCase):
    def _summary(
        self,
        *,
        evidence_final: float = 30.0,
        random_final: float = 30.0,
        evidence_epochs: float = 6.0,
        random_epochs: float = 6.0,
    ) -> list[dict[str, object]]:
        rows = []
        for scenario in SCENARIOS:
            for method in [
                "fixed",
                "decision",
                "decision_state_trust",
                "random_state_trust",
            ]:
                final = 30.0 if scenario != "local_flip" else 31.0
                epochs = 6.0
                violation = 0.01
                if method == "decision_state_trust":
                    final = evidence_final
                    epochs = evidence_epochs
                elif method == "random_state_trust":
                    final = random_final
                    epochs = random_epochs
                    violation = 0.02
                rows.append(
                    {
                        "scenario": scenario,
                        "method": method,
                        "mean_final_value": final,
                        "mean_recovery_delay": 100.0,
                        "mean_epochs_post_change": epochs,
                        "max_trust_violation": violation,
                    }
                )
        return rows

    def test_gate_passes_with_evidence_gain(self) -> None:
        gate = evaluate_gate(
            self._summary(evidence_final=30.6, random_final=30.0)
        )
        self.assertTrue(gate["all_checks_passed"])

    def test_gate_fails_with_unequal_epochs(self) -> None:
        gate = evaluate_gate(
            self._summary(
                evidence_final=30.6,
                random_final=30.0,
                evidence_epochs=9.0,
            )
        )
        self.assertFalse(gate["checks"]["equal_epoch_budget"])
        self.assertFalse(gate["all_checks_passed"])


if __name__ == "__main__":
    unittest.main()
