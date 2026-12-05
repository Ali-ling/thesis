"""Unit tests for the v8 hysteresis route state machine."""

from __future__ import annotations

import unittest

from flappy_hysteresis_routing_v8 import next_hysteresis_route


class HysteresisRoutingTest(unittest.TestCase):
    def route(self, current: str, evidence: float, dwell: int):
        return next_hysteresis_route(
            current,
            evidence=evidence,
            dwell_blocks=dwell,
            entry_threshold=0.025,
            exit_threshold=0.015,
            minimum_dwell_blocks=2,
        )

    def test_base_enters_task_at_entry_threshold(self) -> None:
        self.assertEqual(self.route("base", 0.025, 0), ("task", 0))
        self.assertEqual(self.route("base", 0.024, 0), ("base", 0))

    def test_task_does_not_exit_between_thresholds(self) -> None:
        self.assertEqual(self.route("task", 0.020, 3), ("task", 3))

    def test_task_exit_requires_low_evidence_and_dwell(self) -> None:
        self.assertEqual(self.route("task", 0.010, 1), ("task", 1))
        self.assertEqual(self.route("task", 0.010, 2), ("base", 0))


if __name__ == "__main__":
    unittest.main()
