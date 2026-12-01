"""Temporal CUSUM confirmation for the official KuaiRand-Pure intervention."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from open_bandit_topk import empirical_topk_change
from sequential_decision_cusum import (
    DecisionCusum,
    DecisionCusumConfig,
    calibrate_threshold,
)


ANALYSIS_START_BLOCK = 96
ANALYSIS_END_BLOCK = 1488
CHANGE_DAY_INDEX = 12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/kuairand/pure/application_v1/aggregated.npz"),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("data/kuairand/pure/application_v1/metadata.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/kuairand_pure_temporal_cusum_v2"),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=100)
    parser.add_argument("--min-exposures", type=int, default=100)
    parser.add_argument("--margin", type=float, default=0.005)
    parser.add_argument("--prior-strength", type=float, default=50.0)
    parser.add_argument("--delta0", type=float, default=0.03)
    parser.add_argument("--delta1", type=float, default=0.15)
    parser.add_argument("--max-unresolved", type=float, default=0.20)
    parser.add_argument("--allowance", type=float, default=0.03)
    parser.add_argument("--target-arl0", type=float, default=600.0)
    parser.add_argument("--calibration-sequences", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20273201)
    return parser.parse_args()


def estimate_with_ci(
    args: argparse.Namespace,
    reference_counts: np.ndarray,
    reference_successes: np.ndarray,
    recent_counts: np.ndarray,
    recent_successes: np.ndarray,
    rng: np.random.Generator,
):
    def estimate(
        ref_counts: np.ndarray,
        ref_successes: np.ndarray,
        new_counts: np.ndarray,
        new_successes: np.ndarray,
    ):
        return empirical_topk_change(
            ref_counts,
            ref_successes,
            new_counts,
            new_successes,
            top_k=1,
            min_exposures=args.min_exposures,
            margin=args.margin,
            prior_strength=args.prior_strength,
        )

    point = estimate(
        reference_counts.sum(axis=0),
        reference_successes.sum(axis=0),
        recent_counts.sum(axis=0),
        recent_successes.sum(axis=0),
    )
    values = []
    block_count = reference_counts.shape[0]
    for _ in range(args.bootstrap_samples):
        ref_indices = rng.integers(0, block_count, block_count)
        recent_indices = rng.integers(0, block_count, block_count)
        replicate = estimate(
            reference_counts[ref_indices].sum(axis=0),
            reference_successes[ref_indices].sum(axis=0),
            recent_counts[recent_indices].sum(axis=0),
            recent_successes[recent_indices].sum(axis=0),
        )
        values.append(replicate.impact)
    return point, float(np.quantile(values, 0.025)), float(
        np.quantile(values, 0.975)
    )


def sequence_scores(
    args: argparse.Namespace,
    daily_counts: np.ndarray,
    daily_successes: np.ndarray,
    seed: int,
):
    rng = np.random.default_rng(seed)
    rows = []
    for transition in range(1, daily_counts.shape[0]):
        reference_total = int(daily_counts[transition - 1].sum())
        recent_total = int(daily_counts[transition].sum())
        if reference_total == 0 or recent_total == 0:
            rows.append(
                {
                    "transition": transition,
                    "impact": 0.0,
                    "ci_lower": 0.0,
                    "ci_upper": 0.0,
                    "unresolved_mass": 1.0,
                    "high": 0,
                    "point_result": None,
                }
            )
            continue
        point, lower, upper = estimate_with_ci(
            args,
            daily_counts[transition - 1],
            daily_successes[transition - 1],
            daily_counts[transition],
            daily_successes[transition],
            rng,
        )
        high = (
            point.unresolved_mass <= args.max_unresolved
            and lower >= args.delta1
        )
        rows.append(
            {
                "transition": transition,
                "impact": point.impact,
                "ci_lower": lower,
                "ci_upper": upper,
                "unresolved_mass": point.unresolved_mass,
                "high": int(high),
                "point_result": point,
            }
        )
    return rows


def generate_stable_days(
    pre_blocks: np.ndarray,
    pre_success_blocks: np.ndarray,
    day_count: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    indices = np.stack(
        [
            rng.integers(0, pre_blocks.shape[0], 48)
            for _ in range(day_count)
        ]
    )
    sampled_counts = pre_blocks[indices]
    sampled_successes = pre_success_blocks[indices]
    return (
        sampled_counts,
        sampled_counts.sum(axis=1),
        sampled_successes,
        sampled_successes.sum(axis=1),
    )


def main() -> None:
    args = parse_args()
    data = np.load(args.data)
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    context_names = list(metadata["context_names"])
    action_names = list(metadata["action_names"])
    context_indices = np.asarray(
        [
            index
            for index, name in enumerate(context_names)
            if name.endswith("|tab_1")
        ],
        dtype=np.int64,
    )
    standard_blocks = data["standard_counts"][
        ANALYSIS_START_BLOCK:ANALYSIS_END_BLOCK
    ][:, context_indices]
    standard_success_blocks = data["standard_long_views"][
        ANALYSIS_START_BLOCK:ANALYSIS_END_BLOCK
    ][:, context_indices]
    random_blocks = data["random_counts"][
        ANALYSIS_START_BLOCK:ANALYSIS_END_BLOCK
    ][:, context_indices]
    random_success_blocks = data["random_long_views"][
        ANALYSIS_START_BLOCK:ANALYSIS_END_BLOCK
    ][:, context_indices]
    combined_blocks = standard_blocks + random_blocks
    combined_success_blocks = standard_success_blocks + random_success_blocks
    day_count = combined_blocks.shape[0] // 48
    block_daily_counts = combined_blocks.reshape(day_count, 48, *combined_blocks.shape[1:])
    block_daily_successes = combined_success_blocks.reshape(
        day_count,
        48,
        *combined_success_blocks.shape[1:],
    )

    pre_days = CHANGE_DAY_INDEX
    pre_blocks = standard_blocks[: pre_days * 48]
    pre_success_blocks = standard_success_blocks[: pre_days * 48]
    calibration_sequences = []
    for index in range(args.calibration_sequences):
        rng = np.random.default_rng(args.seed + 100 + index)
        (
            stable_block_counts,
            _,
            stable_block_successes,
            _,
        ) = generate_stable_days(
            pre_blocks,
            pre_success_blocks,
            day_count,
            rng,
        )
        rows = sequence_scores(
            args,
            stable_block_counts,
            stable_block_successes,
            args.seed + 1000 + index,
        )
        calibration_sequences.append([row["ci_lower"] for row in rows])
    calibration = calibrate_threshold(
        calibration_sequences,
        allowance=args.allowance,
        target_arl0=args.target_arl0,
        threshold_grid=np.linspace(0.001, 0.15, 100),
        random_seed=args.seed,
        calibration_trials=2_000,
        sequence_length=1_000,
    )
    threshold = float(calibration["threshold"])
    real_rows = sequence_scores(
        args,
        block_daily_counts,
        block_daily_successes,
        args.seed,
    )
    monitor = DecisionCusum(
        DecisionCusumConfig(
            allowance=args.allowance,
            threshold=threshold,
            reset_after_trigger=True,
        )
    )
    trigger_indices = [
        index
        for index, row in enumerate(real_rows)
        if monitor.update(float(row["ci_lower"]))
    ]
    change_transition = CHANGE_DAY_INDEX - 1
    post_triggers = [
        index for index in trigger_indices if index >= change_transition
    ]
    pre_triggers = [
        index for index in trigger_indices if index < change_transition
    ]
    first_post = post_triggers[0] if post_triggers else None
    high_indices = [
        index for index, row in enumerate(real_rows) if row["high"]
    ]
    post_high = [index for index in high_indices if index >= change_transition]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    window_rows = []
    for row in real_rows:
        window_rows.append(
            {
                "transition": row["transition"],
                "impact": row["impact"],
                "ci_lower": row["ci_lower"],
                "ci_upper": row["ci_upper"],
                "unresolved_mass": row["unresolved_mass"],
                "high_evidence": row["high"],
            }
        )
    with (args.output_dir / "windows.csv").open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(window_rows[0]))
        writer.writeheader()
        writer.writerows(window_rows)

    localization = []
    if trigger_indices:
        index = trigger_indices[0]
        point = real_rows[index]["point_result"]
        for context, name in enumerate(context_names):
            if name not in context_names or not name.endswith("|tab_1"):
                continue
            local_context = int(np.flatnonzero(context_indices == context)[0])
            if np.array_equal(
                point.reference_sets[local_context],
                point.recent_sets[local_context],
            ):
                continue
            reference_action = next(
                int(action)
                for action in point.reference_sets[local_context]
                if action >= 0
            )
            recent_action = next(
                int(action)
                for action in point.recent_sets[local_context]
                if action >= 0
            )
            localization.append(
                {
                    "context": name,
                    "reference_action": action_names[reference_action],
                    "recent_action": action_names[recent_action],
                }
            )

    summary = {
        "analysis_days": day_count,
        "known_change_day_index": CHANGE_DAY_INDEX,
        "calibration": calibration,
        "real": {
            "cusum_triggers": [index + 1 for index in trigger_indices],
            "pre_change_cusum_alarms": len(pre_triggers),
            "first_post_change_trigger": first_post + 1
            if first_post is not None
            else None,
            "post_change_trigger_delay": first_post - change_transition
            if first_post is not None
            else None,
            "single_window_high_transitions": [index + 1 for index in high_indices],
            "post_change_single_window_delay": post_high[0] - change_transition
            if post_high
            else None,
            "localization": localization,
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
