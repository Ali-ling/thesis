"""Unit tests for deterministic KuaiRand application transforms."""

from __future__ import annotations

import unittest

import numpy as np

from build_kuairand_application import (
    V2_ACTIVITY_GROUPS,
    V2_TAB_GROUPS,
    context_index,
)
from run_kuairand_semisynthetic import flip_topk_actions, true_impact


class KuaiRandApplicationTest(unittest.TestCase):
    def test_v2_context_mapping_drops_unsupported_strata(self) -> None:
        active = np.asarray([6, 7, 9, 2], dtype=np.int64)
        tab = np.asarray([1, 2, 5, 1], dtype=np.int64)
        contexts = context_index(
            active,
            tab,
            V2_ACTIVITY_GROUPS,
            V2_TAB_GROUPS,
            tab_count=3,
        )
        np.testing.assert_array_equal(contexts, [0, 4, 5, -1])

    def test_top_one_flip_has_full_true_impact(self) -> None:
        baseline = np.asarray([[0.30, 0.20, 0.10, 0.05]], dtype=float)
        target = flip_topk_actions(
            baseline,
            [0],
            top_k=1,
            effect_size=0.06,
        )
        self.assertEqual(int(np.argmax(target[0])), 1)
        self.assertEqual(
            true_impact(
                baseline,
                target,
                np.asarray([1.0]),
                top_k=1,
            ),
            1.0,
        )

    def test_global_shift_without_rank_change_has_zero_impact(self) -> None:
        baseline = np.asarray([[0.30, 0.20, 0.10]], dtype=float)
        shifted = baseline + 0.03
        self.assertEqual(
            true_impact(
                baseline,
                shifted,
                np.asarray([1.0]),
                top_k=1,
            ),
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
