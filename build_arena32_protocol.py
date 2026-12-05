"""Build the 32-state known-truth arena used for the larger-MDP experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def build_protocol() -> dict:
    state_count = 32
    action_count = 2
    block_width = 8
    rewards = np.zeros((state_count, action_count), dtype=np.float64)
    transitions = np.zeros(
        (state_count, action_count, state_count),
        dtype=np.float64,
    )

    block_preferences = (
        (1.0, 0.2),
        (0.2, 1.0),
        (0.8, 0.4),
        (0.4, 0.8),
    )
    for state in range(state_count):
        block = state // block_width
        phase = state % block_width
        rewards[state] = block_preferences[block]
        for action, delta in ((0, 1), (1, -1)):
            next_phase = (phase + delta) % block_width
            next_state = block * block_width + next_phase
            transitions[state, action, state] = 0.10
            transitions[state, action, next_state] += 0.90

    return {
        "states": [f"S{index}" for index in range(state_count)],
        "actions": ["A0", "A1"],
        "gamma": 0.92,
        "tie_tolerance": 1e-9,
        "change_step": 8000,
        "gradual_duration": 4000,
        "horizon": 64,
        "random_seed": 20260916,
        "initial_state": 0,
        "base_rewards": rewards.tolist(),
        "base_transitions": transitions.tolist(),
        "reward_shift_amount": 0.5,
        "local_flip_states": list(range(8, 16)),
        "transition_shift_states": list(range(0, 32, 4)),
        "hybrid_shift_states": list(range(8, 20)),
        "monitor_window": 2000,
        "scenarios": [
            "stable",
            "reward_shift",
            "transition_shift",
            "hybrid_shift",
            "global_flip",
            "local_flip",
            "gradual_flip",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("arena_protocol_32.json"),
    )
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(build_protocol(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(args.output)


if __name__ == "__main__":
    main()
