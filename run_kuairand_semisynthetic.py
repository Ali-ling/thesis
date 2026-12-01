"""Known-change semi-synthetic experiments on real KuaiRand exposure counts."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from open_bandit_topk import empirical_topk_change


SCENARIOS = (
    "stable",
    "global_reward_shift",
    "high_exposure_local",
    "low_exposure_local",
    "global_flip",
    "gradual_flip",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/kuairand/application_v1/aggregated.npz"),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("data/kuairand/application_v1/metadata.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/kuairand_semisynthetic_v1"),
    )
    parser.add_argument("--window-hours", type=int, default=24)
    parser.add_argument("--change-window", type=int, default=15)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--min-exposures", type=int, default=100)
    parser.add_argument("--margin", type=float, default=0.005)
    parser.add_argument("--prior-strength", type=float, default=50.0)
    parser.add_argument("--delta0", type=float, default=0.03)
    parser.add_argument("--delta1", type=float, default=0.15)
    parser.add_argument("--max-unresolved", type=float, default=0.20)
    parser.add_argument("--bootstrap", type=int, default=100)
    parser.add_argument("--effect-size", type=float, default=0.06)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=20271301)
    return parser.parse_args()


def topk_sets(probabilities: np.ndarray, top_k: int) -> list[set[int]]:
    return [
        set(np.argsort(row)[::-1][:top_k].astype(int).tolist())
        for row in probabilities
    ]


def true_impact(
    reference: np.ndarray,
    recent: np.ndarray,
    occupancy: np.ndarray,
    top_k: int,
) -> float:
    reference_sets = topk_sets(reference, top_k)
    recent_sets = topk_sets(recent, top_k)
    distances = np.asarray(
        [
            1.0 - len(left & right) / max(1, len(left | right))
            for left, right in zip(reference_sets, recent_sets)
        ],
        dtype=float,
    )
    return float(np.dot(occupancy, distances))


def flip_topk_actions(
    baseline: np.ndarray,
    contexts: list[int],
    top_k: int,
    effect_size: float,
) -> np.ndarray:
    target = baseline.copy()
    for context in contexts:
        descending = np.argsort(baseline[context])[::-1]
        old_top = descending[:top_k]
        new_top = descending[top_k : 2 * top_k]
        if new_top.size < top_k:
            continue
        target[context, old_top] = np.maximum(
            0.0,
            baseline[context, old_top] - effect_size,
        )
        target[context, new_top] = baseline[context, old_top] + effect_size
    return np.clip(target, 0.0, 0.95)


def select_contexts(
    occupancy: np.ndarray,
    *,
    high: bool,
    mass: float,
) -> list[int]:
    order = np.argsort(occupancy)
    if high:
        order = order[::-1]
    selected: list[int] = []
    cumulative = 0.0
    for context in order:
        selected.append(int(context))
        cumulative += float(occupancy[context])
        if cumulative >= mass:
            break
    return selected


def build_scenario(
    scenario: str,
    baseline: np.ndarray,
    high_contexts: list[int],
    low_contexts: list[int],
    window_count: int,
    change_window: int,
    top_k: int,
    effect_size: float,
) -> np.ndarray:
    probabilities = np.repeat(baseline[None, :, :], window_count, axis=0)
    if scenario == "stable":
        return probabilities
    if scenario == "global_reward_shift":
        return np.clip(probabilities + 0.03, 0.0, 0.95)
    if scenario == "high_exposure_local":
        contexts = high_contexts
    elif scenario == "low_exposure_local":
        contexts = low_contexts
    elif scenario in {"global_flip", "gradual_flip"}:
        contexts = list(range(baseline.shape[0]))
    else:
        raise ValueError(scenario)

    target = flip_topk_actions(
        baseline,
        contexts,
        top_k,
        effect_size,
    )
    for window in range(change_window, window_count):
        if scenario == "gradual_flip":
            progress = (window - change_window + 1) / (
                window_count - change_window
            )
            probabilities[window] = baseline + progress * (target - baseline)
        else:
            probabilities[window] = target
    return np.clip(probabilities, 0.0, 0.95)


def classify(
    *,
    lower: float,
    upper: float,
    unresolved_mass: float,
    delta0: float,
    delta1: float,
    max_unresolved: float,
) -> str:
    if unresolved_mass > max_unresolved:
        return "uncertain"
    if lower >= delta1:
        return "high"
    if upper <= delta0:
        return "low"
    return "uncertain"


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
    if not 1 < args.change_window < window_count:
        raise ValueError("--change-window must be inside the analysis windows")

    total_counts = counts.sum(axis=(0, 1))
    total_long_views = long_views.sum(axis=(0, 1))
    baseline = (total_long_views + 1.0) / (total_counts + 2.0)
    occupancy = total_counts.sum(axis=1).astype(float)
    occupancy /= occupancy.sum()
    high_contexts = select_contexts(occupancy, high=True, mass=0.60)
    low_contexts = select_contexts(occupancy, high=False, mass=0.20)
    print(
        f"high_contexts={high_contexts} low_contexts={low_contexts}",
        flush=True,
    )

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
            top_k=args.top_k,
            min_exposures=args.min_exposures,
            margin=args.margin,
            prior_strength=args.prior_strength,
        )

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
            if counts.shape != block_probabilities.shape:
                raise ValueError(
                    f"shape mismatch before binomial: "
                    f"counts={counts.shape}, "
                    f"probabilities={block_probabilities.shape}"
                )
            simulated = rng.binomial(counts, block_probabilities)
            for transition in range(1, window_count):
                reference_counts = counts[transition - 1].sum(axis=0)
                recent_counts = counts[transition].sum(axis=0)
                point = estimate(
                    reference_counts,
                    simulated[transition - 1].sum(axis=0),
                    recent_counts,
                    simulated[transition].sum(axis=0),
                )
                bootstrap_values: list[float] = []
                for _ in range(args.bootstrap):
                    ref_indices = rng.integers(
                        0,
                        blocks_per_window,
                        blocks_per_window,
                    )
                    recent_indices = rng.integers(
                        0,
                        blocks_per_window,
                        blocks_per_window,
                    )
                    replicate = estimate(
                        counts[transition - 1, ref_indices].sum(axis=0),
                        simulated[transition - 1, ref_indices].sum(axis=0),
                        counts[transition, recent_indices].sum(axis=0),
                        simulated[transition, recent_indices].sum(axis=0),
                    )
                    bootstrap_values.append(replicate.impact)
                lower = float(np.quantile(bootstrap_values, 0.025))
                upper = float(np.quantile(bootstrap_values, 0.975))
                evidence = classify(
                    lower=lower,
                    upper=upper,
                    unresolved_mass=point.unresolved_mass,
                    delta0=args.delta0,
                    delta1=args.delta1,
                    max_unresolved=args.max_unresolved,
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
                        "estimated_impact": point.impact,
                        "ci_lower": lower,
                        "ci_upper": upper,
                        "unresolved_mass": point.unresolved_mass,
                        "evidence_level": evidence,
                        "changed_contexts": point.changed_contexts,
                    }
                )
            print(f"seed={seed} scenario={scenario}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = args.output_dir / "semi_synthetic_runs.csv"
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
            detected_high = [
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
                    "detected_high_events": len(detected_high),
                    "false_high_events": len(false_high),
                    "first_detection_transition": (
                        detected_high[0]["transition"] if detected_high else ""
                    ),
                    "first_true_high_transition": (
                        true_high[0]["transition"] if true_high else ""
                    ),
                    "mean_true_impact": float(
                        np.mean([event["true_impact"] for event in post])
                    ),
                    "mean_estimated_impact": float(
                        np.mean([event["estimated_impact"] for event in post])
                    ),
                }
            )
    summary_path = args.output_dir / "semi_synthetic_summary.csv"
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
            "false_high_rate": false_high / max(
                1,
                sum(int(row["post_change_events"]) for row in group),
            ),
            "mean_true_impact": float(
                np.mean([row["mean_true_impact"] for row in group])
            ),
            "mean_estimated_impact": float(
                np.mean([row["mean_estimated_impact"] for row in group])
            ),
        }
    aggregate_path = args.output_dir / "semi_synthetic_aggregate.json"
    aggregate_path.write_text(
        json.dumps(
            {
                "parameters": {
                    "window_hours": args.window_hours,
                    "change_window": args.change_window,
                    "top_k": args.top_k,
                    "min_exposures": args.min_exposures,
                    "margin": args.margin,
                    "prior_strength": args.prior_strength,
                    "delta0": args.delta0,
                    "delta1": args.delta1,
                    "max_unresolved": args.max_unresolved,
                    "bootstrap": args.bootstrap,
                    "effect_size": args.effect_size,
                    "seeds": args.seeds,
                    "seed_start": args.seed_start,
                },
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
    print(f"summary={summary_path}")


if __name__ == "__main__":
    main()
