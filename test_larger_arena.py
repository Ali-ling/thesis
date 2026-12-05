"""Tests for the 32-state known-truth arena extension."""

from __future__ import annotations

import unittest
from pathlib import Path

from arena_env import NonStationaryArenaEnv


class LargerArenaTest(unittest.TestCase):
    def setUp(self) -> None:
        self.protocol = Path("arena_protocol_32.json")

    def test_hybrid_shift_flips_eight_of_thirty_two_states(self) -> None:
        env = NonStationaryArenaEnv(
            scenario="hybrid_shift",
            change_step=4_000,
            protocol_path=self.protocol,
        )
        before = env.optimal_actions(3_999)
        after = env.optimal_actions(4_000)
        flips = [
            state
            for state, (left, right) in enumerate(zip(before, after))
            if left != right
        ]
        self.assertEqual(env.n_states, 32)
        self.assertEqual(env.n_actions, 2)
        self.assertEqual(flips, list(range(8, 16)))

    def test_transition_shift_preserves_optimal_value(self) -> None:
        env = NonStationaryArenaEnv(
            scenario="transition_shift",
            change_step=4_000,
            protocol_path=self.protocol,
        )
        q_values = env.true_q_values(4_000)
        value = max(row[0] for row in q_values)
        self.assertAlmostEqual(value, 12.5, places=5)


if __name__ == "__main__":
    unittest.main()
