"""Tests for sequential decision-impact CUSUM monitoring."""

from __future__ import annotations

import unittest

from sequential_decision_cusum import (
    DecisionCusum,
    DecisionCusumConfig,
    calibrate_threshold,
    first_trigger_index,
)


class DecisionCusumTest(unittest.TestCase):
    def test_accumulates_impact_until_threshold(self) -> None:
        monitor = DecisionCusum(
            DecisionCusumConfig(allowance=0.1, threshold=0.15)
        )
        self.assertFalse(monitor.update(0.2))
        self.assertTrue(monitor.update(0.2))
        self.assertEqual(monitor.trigger_count, 1)
        self.assertEqual(monitor.statistic, 0.0)

    def test_first_trigger_index(self) -> None:
        index = first_trigger_index(
            [0.01, 0.01, 0.30, 0.30],
            DecisionCusumConfig(allowance=0.05, threshold=0.25),
        )
        self.assertEqual(index, 2)

    def test_threshold_calibration_selects_positive_threshold(self) -> None:
        null_sequences = [
            [0.0, 0.01, 0.02, 0.0] * 10,
            [0.03, 0.0, 0.01, 0.0] * 10,
        ]
        result = calibrate_threshold(
            null_sequences,
            allowance=0.09,
            target_arl0=20.0,
            threshold_grid=[0.05, 0.2, 0.5],
            calibration_trials=100,
            sequence_length=100,
            random_seed=3,
        )
        self.assertIn(result["threshold"], {0.05, 0.2, 0.5})
        self.assertGreaterEqual(result["estimated_arl0"], 20.0)


if __name__ == "__main__":
    unittest.main()
