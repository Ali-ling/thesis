"""Tests for the hierarchical decision-change monitor."""

from __future__ import annotations

import unittest

import numpy as np

from hierarchical_change_monitor import (
    HierarchicalMonitorConfig,
    hierarchical_change,
)


class HierarchicalChangeMonitorTest(unittest.TestCase):
    def test_clear_global_flip_is_high_evidence(self) -> None:
        counts = np.full((2, 2), 2_000.0)
        reference = np.asarray(
            [[1_800.0, 200.0], [1_800.0, 200.0]],
            dtype=np.float64,
        )
        recent = np.asarray(
            [[200.0, 1_800.0], [200.0, 1_800.0]],
            dtype=np.float64,
        )
        result = hierarchical_change(
            counts,
            reference,
            counts,
            recent,
            HierarchicalMonitorConfig(posterior_samples=1_000, random_seed=3),
        )
        self.assertAlmostEqual(result.impact, 1.0)
        self.assertEqual(result.evidence_level, "high")

    def test_identical_windows_are_low_evidence(self) -> None:
        counts = np.full((3, 4), 500.0)
        successes = np.asarray(
            [
                [300.0, 120.0, 80.0, 40.0],
                [250.0, 150.0, 90.0, 50.0],
                [200.0, 170.0, 100.0, 60.0],
            ],
            dtype=np.float64,
        )
        result = hierarchical_change(
            counts,
            successes,
            counts,
            successes,
            HierarchicalMonitorConfig(posterior_samples=1_000, random_seed=5),
        )
        self.assertEqual(result.evidence_level, "low")
        self.assertLessEqual(result.impact, 0.03)

    def test_sparse_context_rates_remain_finite(self) -> None:
        counts = np.asarray([[0.0, 0.0], [10.0, 20.0]], dtype=np.float64)
        successes = np.asarray([[0.0, 0.0], [5.0, 10.0]], dtype=np.float64)
        result = hierarchical_change(
            counts,
            successes,
            counts,
            successes,
            HierarchicalMonitorConfig(posterior_samples=200, random_seed=7),
        )
        self.assertTrue(np.isfinite(result.reference_rates).all())
        self.assertTrue(np.isfinite(result.recent_rates).all())


if __name__ == "__main__":
    unittest.main()
