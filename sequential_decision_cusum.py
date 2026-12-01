"""Sequential CUSUM monitoring for decision-impact estimates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class DecisionCusumConfig:
    allowance: float = 0.09
    threshold: float = 0.30
    reset_after_trigger: bool = True

    def __post_init__(self) -> None:
        if self.allowance < 0.0:
            raise ValueError("allowance cannot be negative")
        if self.threshold <= 0.0:
            raise ValueError("threshold must be positive")


class DecisionCusum:
    """One-sided cumulative sum over occupancy-weighted decision impact."""

    def __init__(self, config: DecisionCusumConfig | None = None) -> None:
        self.config = config or DecisionCusumConfig()
        self.statistic = 0.0
        self.trigger_count = 0

    def update(self, impact: float) -> bool:
        value = float(impact)
        if not np.isfinite(value):
            raise ValueError("impact must be finite")
        self.statistic = max(
            0.0,
            self.statistic + value - self.config.allowance,
        )
        triggered = self.statistic >= self.config.threshold
        if triggered:
            self.trigger_count += 1
            if self.config.reset_after_trigger:
                self.statistic = 0.0
        return triggered


def first_trigger_index(
    impacts: Iterable[float],
    config: DecisionCusumConfig,
) -> int | None:
    monitor = DecisionCusum(config)
    for index, impact in enumerate(impacts):
        if monitor.update(impact):
            return index
    return None


def calibrate_threshold(
    null_sequences: Iterable[Iterable[float]],
    *,
    allowance: float,
    target_arl0: float = 200.0,
    threshold_grid: Iterable[float] | None = None,
    random_seed: int = 20272601,
    calibration_trials: int = 2_000,
    sequence_length: int = 500,
) -> dict[str, float | int]:
    """Calibrate the CUSUM threshold by block-resampling null sequences.

    The target is an average run length before any false alarm under the null.
    """
    if target_arl0 <= 1.0:
        raise ValueError("target_arl0 must exceed one")
    if calibration_trials <= 0 or sequence_length <= 0:
        raise ValueError("calibration sizes must be positive")
    materialized_sequences = [
        np.asarray(list(sequence), dtype=np.float64)
        for sequence in null_sequences
    ]
    sequences = [
        sequence for sequence in materialized_sequences if sequence.size > 0
    ]
    if not sequences:
        raise ValueError("at least one non-empty null sequence is required")
    grid = np.asarray(
        list(threshold_grid)
        if threshold_grid is not None
        else np.linspace(0.05, 1.50, 60),
        dtype=np.float64,
    )
    if np.any(grid <= 0.0):
        raise ValueError("thresholds must be positive")
    rng = np.random.default_rng(random_seed)
    trial_count = int(calibration_trials)
    sequence_length = int(sequence_length)
    trials = np.empty((trial_count, sequence_length), dtype=np.float64)
    for trial in range(trial_count):
        pieces: list[float] = []
        while len(pieces) < sequence_length:
            source = sequences[int(rng.integers(0, len(sequences)))]
            start = int(rng.integers(0, source.size))
            block_length = min(
                int(rng.integers(1, min(12, source.size) + 1)),
                sequence_length - len(pieces),
            )
            indices = (start + np.arange(block_length)) % source.size
            pieces.extend(source[indices].tolist())
        trials[trial] = pieces

    estimated_arl = []
    for threshold in grid:
        run_lengths = np.full(
            trial_count,
            sequence_length + 1,
            dtype=np.int64,
        )
        alive = np.ones(trial_count, dtype=bool)
        statistics = np.zeros(trial_count, dtype=np.float64)
        for step in range(sequence_length):
            statistics[alive] = np.maximum(
                0.0,
                statistics[alive] + trials[alive, step] - allowance,
            )
            triggered = alive & (statistics >= threshold)
            if np.any(triggered):
                run_lengths[triggered] = step + 1
                alive[triggered] = False
                statistics[triggered] = 0.0
            if not np.any(alive):
                break
        estimated_arl.append(float(np.mean(run_lengths)))
    estimated = np.asarray(estimated_arl)
    eligible = np.flatnonzero(estimated >= target_arl0)
    selected_index = int(eligible[0]) if eligible.size else int(np.argmax(estimated))
    return {
        "allowance": float(allowance),
        "threshold": float(grid[selected_index]),
        "estimated_arl0": float(estimated[selected_index]),
        "target_arl0": float(target_arl0),
        "null_sequences": len(sequences),
        "calibration_trials": trial_count,
        "sequence_length": sequence_length,
    }
