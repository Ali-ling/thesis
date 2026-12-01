"""Real-scale CUSUM monitoring prototype on KuaiRand aggregated windows."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from open_bandit_topk import empirical_topk_change
from run_kuairand_semisynthetic import (
    SCENARIOS,
    build_scenario,
    select_contexts,
    true_impact,
)
from sequential_decision_cusum import (
    DecisionCusum,
    DecisionCusumConfig,
    calibrate_threshold,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/kuairand/application_v2_block1/aggregated.npz"),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("data/kuairand/application_v2_block1/metadata.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/kuairand_cusum_application"),
    )
    parser.add_argument("--window-hours", type=int, default=24)
    parser.add_argument("--bootstrap-samples", type=int, default=100)
    parser.add_argument("--min-exposures", type=int, default=100)
    parser.add_argument("--margin", type=float, default=0.005)
    parser.add_argument("--prior-strength", type=float, default=50.0)
    parser.add_argument("--delta0", type=float, default=0.03)
    parser.add_argument("--delta1", type=float, default=0.15)
    parser.add_argument("--max-unresolved", type=float, default=0.20)
    parser.add_argument("--change-window", type=int, default=15)
    parser.add_argument("--effect-size", type=float, default=0.06)
    parser.add_argument("--allowance", type=float, default=0.03)
    parser.add_argument("--target-arl0", type=float, default=600.0)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--calibration-seeds", type=int, default=20)
    parser.add_argument("--calibration-seed-start", type=int, default=20272801)
    parser.add_argument("--evaluation-seeds", type=int, default=10)
    parser.add_argument("--evaluation-seed-start", type=int, default=20272901)
    parser.add_argument("--seed", type=int, default=20272701)
    return parser.parse_args()


def load_windows(
    data_path: Path,
    metadata_path: Path,
    window_hours: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    data = np.load(data_path)
    counts = data["counts"]
    long_views = data["long_views"]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    blocks_per_window = window_hours * 60 // int(metadata["block_minutes"])
    first_full = blocks_per_window
    window_count = (counts.shape[0] - first_full) // blocks_per_window
    counts = counts[
        first_full : first_full + window_count * blocks_per_window
    ].reshape(
        window_count,
        blocks_per_window,
        counts.shape[1],
        counts.shape[2],
    )
    long_views = long_views[
        first_full : first_full + window_count * blocks_per_window
    ].reshape(
        window_count,
        blocks_per_window,
        long_views.shape[1],
        long_views.shape[2],
    )
    return counts, long_views, metadata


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
    lower = float(np.quantile(values, 0.025))
    upper = float(np.quantile(values, 0.975))
    return point, lower, upper


def sequence_metrics(
    args: argparse.Namespace,
    counts: np.ndarray,
    successes: np.ndarray,
    threshold: float,
) -> dict[str, object]:
    impacts = []
    lower_bounds = []
    upper_bounds = []
    unresolved = []
    high_indices = []
    point_results = []
    rng = np.random.default_rng(args.seed)
    for transition in range(1, counts.shape[0]):
        point, lower, upper = estimate_with_ci(
            args,
            counts[transition - 1],
            successes[transition - 1],
            counts[transition],
            successes[transition],
            rng,
        )
        impacts.append(point.impact)
        lower_bounds.append(lower)
        upper_bounds.append(upper)
        unresolved.append(point.unresolved_mass)
        if (
            point.unresolved_mass <= args.max_unresolved
            and lower >= args.delta1
        ):
            high_indices.append(transition - 1)
        point_results.append(point)
    monitor = DecisionCusum(
        DecisionCusumConfig(
            allowance=args.allowance,
            threshold=threshold,
            reset_after_trigger=True,
        )
    )
    cusum_indices = [
        index
        for index, score in enumerate(lower_bounds)
        if monitor.update(score)
    ]
    return {
        "impacts": impacts,
        "lower_bounds": lower_bounds,
        "upper_bounds": upper_bounds,
        "unresolved": unresolved,
        "high_indices": high_indices,
        "cusum_indices": cusum_indices,
        "point_results": point_results,
    }


def simulated_sequence(
    args: argparse.Namespace,
    counts: np.ndarray,
    long_views: np.ndarray,
    baseline: np.ndarray,
    high_contexts: list[int],
    low_contexts: list[int],
    scenario: str,
    seed: int,
) -> tuple[dict[str, object], np.ndarray]:
    rng = np.random.default_rng(seed)
    probabilities = build_scenario(
        scenario,
        baseline,
        high_contexts,
        low_contexts,
        counts.shape[0],
        args.change_window,
        1,
        args.effect_size,
    )
    block_probabilities = np.broadcast_to(
        probabilities[:, None, :, :],
        counts.shape,
    )
    simulated = rng.binomial(counts, block_probabilities)
    args_copy = argparse.Namespace(**vars(args))
    args_copy.seed = seed
    threshold = getattr(args, "_threshold", 0.0)
    return sequence_metrics(
        args_copy,
        counts,
        simulated,
        threshold,
    ), probabilities


def evaluate_runs(
    args: argparse.Namespace,
    counts: np.ndarray,
    baseline: np.ndarray,
    occupancy: np.ndarray,
    high_contexts: list[int],
    low_contexts: list[int],
    *,
    seed_start: int,
    seed_count: int,
    threshold: float,
) -> tuple[list[dict[str, object]], list[list[float]]]:
    args._threshold = threshold
    rows: list[dict[str, object]] = []
    stable_sequences: list[list[float]] = []
    for seed in range(seed_start, seed_start + seed_count):
        for scenario in SCENARIOS:
            metrics, probabilities = simulated_sequence(
                args,
                counts,
                None,
                baseline,
                high_contexts,
                low_contexts,
                scenario,
                seed,
            )
            if scenario == "stable":
                stable_sequences.append(metrics["lower_bounds"])
            cusum_indices = metrics["cusum_indices"]
            high_indices = metrics["high_indices"]
            change_index = args.change_window - 1
            post_cusum = [index for index in cusum_indices if index >= change_index]
            post_high = [index for index in high_indices if index >= change_index]
            pre_cusum = [index for index in cusum_indices if index < change_index]
            has_true_change = scenario not in {"stable", "global_reward_shift"}
            selected_cusum = (
                post_cusum[0]
                if has_true_change and post_cusum
                else cusum_indices[0]
                if cusum_indices
                else None
            )
            selected_high = (
                post_high[0]
                if has_true_change and post_high
                else high_indices[0]
                if high_indices
                else None
            )
            if scenario == "high_exposure_local":
                true_contexts = set(high_contexts)
            elif scenario == "low_exposure_local":
                true_contexts = set(low_contexts)
            elif scenario in {"global_flip", "gradual_flip"}:
                true_contexts = set(range(counts.shape[2]))
            else:
                true_contexts = set()
            detected_contexts: set[int] = set()
            if selected_cusum is not None:
                point = metrics["point_results"][selected_cusum]
                detected_contexts = {
                    context
                    for context in range(point.reference_sets.shape[0])
                    if not np.array_equal(
                        point.reference_sets[context],
                        point.recent_sets[context],
                    )
                }
            localization_precision = (
                len(detected_contexts & true_contexts)
                / max(1, len(detected_contexts))
                if detected_contexts
                else ""
            )
            localization_recall = (
                len(detected_contexts & true_contexts)
                / max(1, len(true_contexts))
                if true_contexts and detected_contexts
                else ""
            )
            rows.append(
                {
                    "seed": seed,
                    "scenario": scenario,
                    "true_high_events": int(
                        np.count_nonzero(
                            [
                                true_impact(
                                    probabilities[index],
                                    probabilities[index + 1],
                                    occupancy,
                                    1,
                                )
                                >= args.delta1
                                for index in range(counts.shape[0] - 1)
                            ]
                        )
                    ),
                    "single_window_triggered": int(selected_high is not None),
                    "single_window_delay": selected_high - change_index
                    if selected_high is not None and selected_high >= change_index
                    else "",
                    "cusum_triggered": int(selected_cusum is not None),
                    "cusum_delay": selected_cusum - change_index
                    if selected_cusum is not None and selected_cusum >= change_index
                    else "",
                    "cusum_pre_change_alarm": int(bool(pre_cusum)),
                    "mean_unresolved": float(np.mean(metrics["unresolved"])),
                    "detected_contexts": "|".join(
                        str(context) for context in sorted(detected_contexts)
                    ),
                    "localization_precision": localization_precision,
                    "localization_recall": localization_recall,
                }
            )
    return rows, stable_sequences


def main() -> None:
    args = parse_args()
    counts, long_views, metadata = load_windows(
        args.data,
        args.metadata,
        args.window_hours,
    )
    total_counts = counts.sum(axis=(0, 1))
    total_long_views = long_views.sum(axis=(0, 1))
    baseline = (total_long_views + 1.0) / (total_counts + 2.0)
    occupancy = total_counts.sum(axis=1).astype(float)
    occupancy /= occupancy.sum()
    high_contexts = select_contexts(occupancy, high=True, mass=0.60)
    low_contexts = select_contexts(occupancy, high=False, mass=0.20)

    if args.threshold is None:
        _, calibration_sequences = evaluate_runs(
            args,
            counts,
            baseline,
            occupancy,
            high_contexts,
            low_contexts,
            seed_start=args.calibration_seed_start,
            seed_count=args.calibration_seeds,
            threshold=0.001,
        )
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
    else:
        threshold = float(args.threshold)
        calibration = {
            "allowance": float(args.allowance),
            "threshold": threshold,
            "estimated_arl0": "",
            "target_arl0": float(args.target_arl0),
            "null_sequences": 0,
            "calibration_trials": 0,
            "sequence_length": 0,
            "frozen": True,
        }

    evaluation_rows, _ = evaluate_runs(
        args,
        counts,
        baseline,
        occupancy,
        high_contexts,
        low_contexts,
        seed_start=args.evaluation_seed_start,
        seed_count=args.evaluation_seeds,
        threshold=threshold,
    )

    args_copy = argparse.Namespace(**vars(args))
    args_copy.seed = args.seed
    natural = sequence_metrics(
        args_copy,
        counts,
        long_views,
        threshold,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    calibration_path = args.output_dir / "calibration.json"
    calibration_path.write_text(
        json.dumps(calibration, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    detail_path = args.output_dir / "evaluation_runs.csv"
    with detail_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(evaluation_rows[0]))
        writer.writeheader()
        writer.writerows(evaluation_rows)
    summary_rows = []
    for scenario in SCENARIOS:
        group = [row for row in evaluation_rows if row["scenario"] == scenario]
        summary_rows.append(
            {
                "scenario": scenario,
                "runs": len(group),
                "true_high_events_mean": float(
                    np.mean([row["true_high_events"] for row in group])
                ),
                "single_window_trigger_rate": float(
                    np.mean([row["single_window_triggered"] for row in group])
                ),
                "cusum_trigger_rate": float(
                    np.mean([row["cusum_triggered"] for row in group])
                ),
                "cusum_pre_change_alarm_rate": float(
                    np.mean([row["cusum_pre_change_alarm"] for row in group])
                ),
                "mean_unresolved": float(
                    np.mean([row["mean_unresolved"] for row in group])
                ),
                "localization_precision_mean": float(
                    np.mean(
                        [
                            float(row["localization_precision"])
                            for row in group
                            if row["localization_precision"] != ""
                        ]
                    )
                )
                if any(row["localization_precision"] != "" for row in group)
                else "",
                "localization_recall_mean": float(
                    np.mean(
                        [
                            float(row["localization_recall"])
                            for row in group
                            if row["localization_recall"] != ""
                        ]
                    )
                )
                if any(row["localization_recall"] != "" for row in group)
                else "",
            }
        )
    summary_path = args.output_dir / "evaluation_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    range_start = datetime.fromisoformat(metadata["range_start"])
    action_names = [f"tag_{tag}" for tag in metadata["top_primary_tags"]]
    action_names.append("other")
    context_names = list(metadata["context_names"])
    alert_rows = []
    for index in natural["cusum_indices"]:
        point = natural["point_results"][index]
        transition = index + 1
        window_start = range_start + timedelta(
            hours=args.window_hours * (transition + 1)
        )
        changed_contexts = [
            context
            for context in range(point.reference_sets.shape[0])
            if not np.array_equal(
                point.reference_sets[context],
                point.recent_sets[context],
            )
        ]
        reference_actions = []
        recent_actions = []
        for context in changed_contexts:
            reference_action = next(
                (
                    int(action)
                    for action in point.reference_sets[context]
                    if action >= 0
                ),
                None,
            )
            recent_action = next(
                (
                    int(action)
                    for action in point.recent_sets[context]
                    if action >= 0
                ),
                None,
            )
            reference_actions.append(
                f"{context_names[context]}:"
                f"{action_names[reference_action] if reference_action is not None else 'unknown'}"
            )
            recent_actions.append(
                f"{context_names[context]}:"
                f"{action_names[recent_action] if recent_action is not None else 'unknown'}"
            )
        alert_rows.append(
            {
                "transition": transition,
                "window_start": window_start.isoformat(),
                "impact": natural["impacts"][index],
                "ci_lower": natural["lower_bounds"][index],
                "ci_upper": natural["upper_bounds"][index],
                "unresolved_mass": natural["unresolved"][index],
                "changed_contexts": "|".join(
                    context_names[context] for context in changed_contexts
                ),
                "changed_context_count": len(changed_contexts),
                "reference_top_actions": "|".join(reference_actions),
                "recent_top_actions": "|".join(recent_actions),
            }
        )
    alerts_path = args.output_dir / "natural_alerts.csv"
    if alert_rows:
        with alerts_path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(alert_rows[0]))
            writer.writeheader()
            writer.writerows(alert_rows)
    else:
        alerts_path.write_text("", encoding="utf-8")
    natural_summary = {
        "window_count": counts.shape[0],
        "alerts": len(alert_rows),
        "alert_burden": len(alert_rows) / max(1, counts.shape[0] - 1),
        "high_single_window_events": len(natural["high_indices"]),
        "mean_impact": float(np.mean(natural["impacts"])),
        "mean_unresolved": float(np.mean(natural["unresolved"])),
    }
    (args.output_dir / "natural_summary.json").write_text(
        json.dumps(natural_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(calibration, ensure_ascii=False, indent=2))
    for row in summary_rows:
        print(
            f"{row['scenario']:>20} "
            f"single={row['single_window_trigger_rate']:.2f} "
            f"cusum={row['cusum_trigger_rate']:.2f} "
            f"pre={row['cusum_pre_change_alarm_rate']:.2f}"
        )
    print(json.dumps(natural_summary, ensure_ascii=False, indent=2))
    print(f"evaluation={summary_path}")
    print(f"alerts={alerts_path}")


if __name__ == "__main__":
    main()
