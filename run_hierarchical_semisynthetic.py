"""Known-change prototype for the hierarchical decision monitor."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from hierarchical_change_monitor import (
    HierarchicalMonitorConfig,
    hierarchical_change,
)
from run_kuairand_semisynthetic import (
    SCENARIOS,
    build_scenario,
    select_contexts,
    true_impact,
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
        default=Path("results/kuairand_hierarchical_semisynthetic"),
    )
    parser.add_argument("--window-hours", type=int, default=24)
    parser.add_argument("--change-window", type=int, default=15)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--effect-size", type=float, default=0.06)
    parser.add_argument("--posterior-samples", type=int, default=1_000)
    parser.add_argument("--context-prior-strength", type=float, default=50.0)
    parser.add_argument("--window-prior-strength", type=float, default=50.0)
    parser.add_argument("--delta0", type=float, default=0.03)
    parser.add_argument("--delta1", type=float, default=0.15)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--seed-start", type=int, default=20272101)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = np.load(args.data)
    raw_counts = data["counts"]
    raw_long_views = data["long_views"]
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    blocks_per_window = args.window_hours * 60 // int(metadata["block_minutes"])
    first_full_block = blocks_per_window
    window_count = (raw_counts.shape[0] - first_full_block) // blocks_per_window
    counts = raw_counts[
        first_full_block : first_full_block + window_count * blocks_per_window
    ].reshape(
        window_count,
        blocks_per_window,
        raw_counts.shape[1],
        raw_counts.shape[2],
    )
    long_views = raw_long_views[
        first_full_block : first_full_block + window_count * blocks_per_window
    ].reshape(
        window_count,
        blocks_per_window,
        raw_long_views.shape[1],
        raw_long_views.shape[2],
    )

    total_counts = counts.sum(axis=(0, 1))
    total_long_views = long_views.sum(axis=(0, 1))
    baseline = (total_long_views + 1.0) / (total_counts + 2.0)
    occupancy = total_counts.sum(axis=1).astype(float)
    occupancy /= occupancy.sum()
    high_contexts = select_contexts(occupancy, high=True, mass=0.60)
    low_contexts = select_contexts(occupancy, high=False, mass=0.20)

    rows: list[dict[str, object]] = []
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        rng = np.random.default_rng(seed)
        for scenario in SCENARIOS:
            probabilities = build_scenario(
                scenario,
                baseline,
                high_contexts,
                low_contexts,
                window_count,
                args.change_window,
                args.top_k,
                args.effect_size,
            )
            block_probabilities = np.broadcast_to(
                probabilities[:, None, :, :],
                counts.shape,
            )
            simulated = rng.binomial(counts, block_probabilities)
            for transition in range(1, window_count):
                result = hierarchical_change(
                    counts[transition - 1].sum(axis=0),
                    simulated[transition - 1].sum(axis=0),
                    counts[transition].sum(axis=0),
                    simulated[transition].sum(axis=0),
                    HierarchicalMonitorConfig(
                        context_prior_strength=args.context_prior_strength,
                        window_prior_strength=args.window_prior_strength,
                        posterior_samples=args.posterior_samples,
                        delta0=args.delta0,
                        delta1=args.delta1,
                        random_seed=seed + transition,
                    ),
                )
                truth = true_impact(
                    probabilities[transition - 1],
                    probabilities[transition],
                    occupancy,
                    args.top_k,
                )
                rows.append(
                    {
                        "seed": seed,
                        "scenario": scenario,
                        "transition": transition,
                        "after_change": int(transition >= args.change_window),
                        "true_impact": truth,
                        "estimated_impact": result.impact,
                        "ci_lower": result.impact_ci_lower,
                        "ci_upper": result.impact_ci_upper,
                        "evidence_level": result.evidence_level,
                        "unresolved_mass": result.unresolved_mass,
                        "decision_confidence": result.decision_confidence,
                    }
                )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = args.output_dir / "runs.csv"
    with detail_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    grouped: dict[tuple[str, int], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["scenario"]), int(row["seed"]))].append(row)
    summary_rows: list[dict[str, object]] = []
    for scenario in SCENARIOS:
        for seed in range(args.seed_start, args.seed_start + args.seeds):
            events = grouped[(scenario, seed)]
            post = [event for event in events if event["after_change"]]
            true_high = [
                event for event in post if event["true_impact"] >= args.delta1
            ]
            detected = [
                event for event in post if event["evidence_level"] == "high"
            ]
            false_high = [
                event
                for event in post
                if event["evidence_level"] == "high"
                and event["true_impact"] < args.delta1
            ]
            summary_rows.append(
                {
                    "scenario": scenario,
                    "seed": seed,
                    "post_change_events": len(post),
                    "true_high_events": len(true_high),
                    "detected_high_events": len(detected),
                    "false_high_events": len(false_high),
                    "first_detection_transition": detected[0]["transition"]
                    if detected
                    else "",
                    "first_true_high_transition": true_high[0]["transition"]
                    if true_high
                    else "",
                    "mean_estimated_impact": float(
                        np.mean([event["estimated_impact"] for event in post])
                    ),
                }
            )
    summary_path = args.output_dir / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    aggregate: dict[str, dict[str, float | int]] = {}
    for scenario in SCENARIOS:
        group = [row for row in summary_rows if row["scenario"] == scenario]
        true_high = sum(int(row["true_high_events"]) for row in group)
        detected = sum(int(row["detected_high_events"]) for row in group)
        false_high = sum(int(row["false_high_events"]) for row in group)
        aggregate[scenario] = {
            "runs": len(group),
            "true_high_events": true_high,
            "detected_high_events": detected,
            "recall": detected / max(1, true_high),
            "false_high_events": false_high,
            "false_high_rate": false_high
            / max(1, sum(int(row["post_change_events"]) for row in group)),
        }
    aggregate_path = args.output_dir / "aggregate.json"
    aggregate_path.write_text(
        json.dumps(
            {
                "seeds": list(range(args.seed_start, args.seed_start + args.seeds)),
                "high_contexts": high_contexts,
                "low_contexts": low_contexts,
                "scenarios": aggregate,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(aggregate, ensure_ascii=False, indent=2))
    print(f"detail={detail_path}")


if __name__ == "__main__":
    main()
