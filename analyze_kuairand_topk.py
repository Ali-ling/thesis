"""Analyze real KuaiRand windows and estimate Top-K decision changes."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from open_bandit_topk import empirical_topk_change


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
        default=Path("results/kuairand_application_v1"),
    )
    parser.add_argument("--window-hours", type=int, default=24)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--min-exposures", type=int, default=100)
    parser.add_argument("--margin", type=float, default=0.005)
    parser.add_argument("--prior-strength", type=float, default=50.0)
    parser.add_argument("--delta0", type=float, default=0.03)
    parser.add_argument("--delta1", type=float, default=0.15)
    parser.add_argument("--max-unresolved", type=float, default=0.20)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20271301)
    return parser.parse_args()


def smoothed_rates(
    counts: np.ndarray,
    successes: np.ndarray,
    prior_strength: float,
) -> np.ndarray:
    action_counts = counts.sum(axis=0)
    action_successes = successes.sum(axis=0)
    prior = (action_successes + 1.0) / (action_counts + 2.0)
    return (successes + prior_strength * prior[None, :]) / (
        counts + prior_strength
    )


def context_change_rows(
    transition: int,
    reference_counts: np.ndarray,
    reference_successes: np.ndarray,
    recent_counts: np.ndarray,
    recent_successes: np.ndarray,
    reference_sets: np.ndarray,
    recent_sets: np.ndarray,
    context_names: list[str],
    action_names: list[str],
    prior_strength: float,
) -> list[dict[str, object]]:
    reference_rates = smoothed_rates(
        reference_counts,
        reference_successes,
        prior_strength,
    )
    recent_rates = smoothed_rates(
        recent_counts,
        recent_successes,
        prior_strength,
    )
    rows: list[dict[str, object]] = []
    for context, name in enumerate(context_names):
        ref_set = set(reference_sets[context, reference_sets[context] >= 0].tolist())
        recent_set = set(recent_sets[context, recent_sets[context] >= 0].tolist())
        changed = bool(ref_set != recent_set)
        entering = recent_set - ref_set
        leaving = ref_set - recent_set
        action_deltas = recent_rates[context] - reference_rates[context]
        if entering or leaving:
            involved = sorted(entering | leaving)
            largest_action = max(involved, key=lambda action: abs(action_deltas[action]))
        else:
            largest_action = int(np.argmax(np.abs(action_deltas)))
        rows.append(
            {
                "transition": transition,
                "context": context,
                "context_name": name,
                "reference_exposures": int(reference_counts[context].sum()),
                "recent_exposures": int(recent_counts[context].sum()),
                "changed": changed,
                "reference_topk": "|".join(
                    action_names[action] for action in sorted(ref_set)
                ),
                "recent_topk": "|".join(
                    action_names[action] for action in sorted(recent_set)
                ),
                "entering_actions": "|".join(
                    action_names[action] for action in sorted(entering)
                ),
                "leaving_actions": "|".join(
                    action_names[action] for action in sorted(leaving)
                ),
                "largest_delta_action": action_names[largest_action],
                "largest_rate_delta": float(action_deltas[largest_action]),
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    if args.window_hours <= 0:
        raise ValueError("--window-hours must be positive")
    if args.top_k <= 0:
        raise ValueError("--top-k must be positive")

    data = np.load(args.data)
    counts = data["counts"]
    long_views = data["long_views"]
    clicks = data["clicks"]
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    blocks_per_window = args.window_hours * 60 // int(metadata["block_minutes"])
    first_full_block = blocks_per_window
    window_count = (counts.shape[0] - first_full_block) // blocks_per_window
    if window_count < 3:
        raise ValueError("not enough complete windows")
    counts = counts[
        first_full_block : first_full_block + window_count * blocks_per_window
    ].reshape(
        window_count,
        blocks_per_window,
        counts.shape[1],
        counts.shape[2],
    )
    long_views = long_views[
        first_full_block : first_full_block + window_count * blocks_per_window
    ].reshape(
        window_count,
        blocks_per_window,
        long_views.shape[1],
        long_views.shape[2],
    )
    clicks = clicks[
        first_full_block : first_full_block + window_count * blocks_per_window
    ].reshape(
        window_count,
        blocks_per_window,
        clicks.shape[1],
        clicks.shape[2],
    )

    context_names = list(metadata["context_names"])
    action_names = [f"tag_{tag}" for tag in metadata["top_primary_tags"]]
    action_names.append("other")
    range_start = datetime.fromisoformat(metadata["range_start"])
    rng = np.random.default_rng(args.seed)
    rows: list[dict[str, object]] = []
    detail_rows: list[dict[str, object]] = []

    for transition in range(1, window_count):
        reference_counts = counts[transition - 1].sum(axis=0)
        reference_long_views = long_views[transition - 1].sum(axis=0)
        recent_counts = counts[transition].sum(axis=0)
        recent_long_views = long_views[transition].sum(axis=0)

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

        point = estimate(
            reference_counts,
            reference_long_views,
            recent_counts,
            recent_long_views,
        )
        bootstrap_impacts: list[float] = []
        for _ in range(args.bootstrap):
            ref_indices = rng.integers(0, blocks_per_window, blocks_per_window)
            recent_indices = rng.integers(0, blocks_per_window, blocks_per_window)
            replicate = estimate(
                counts[transition - 1, ref_indices].sum(axis=0),
                long_views[transition - 1, ref_indices].sum(axis=0),
                counts[transition, recent_indices].sum(axis=0),
                long_views[transition, recent_indices].sum(axis=0),
            )
            bootstrap_impacts.append(replicate.impact)
        lower = float(np.quantile(bootstrap_impacts, 0.025))
        upper = float(np.quantile(bootstrap_impacts, 0.975))
        if point.unresolved_mass > args.max_unresolved:
            evidence = "uncertain"
        elif lower >= args.delta1:
            evidence = "high"
        elif upper <= args.delta0:
            evidence = "low"
        else:
            evidence = "uncertain"

        reference_rate = float(
            reference_long_views.sum() / max(1, reference_counts.sum())
        )
        recent_rate = float(recent_long_views.sum() / max(1, recent_counts.sum()))
        reference_click_rate = float(
            clicks[transition - 1].sum() / max(1, reference_counts.sum())
        )
        recent_click_rate = float(
            clicks[transition].sum() / max(1, recent_counts.sum())
        )
        window_start = range_start + timedelta(
            hours=args.window_hours * (transition + 1)
        )
        rows.append(
            {
                "transition": transition,
                "window_start": window_start.isoformat(),
                "reference_long_view_rate": reference_rate,
                "recent_long_view_rate": recent_rate,
                "long_view_rate_difference": recent_rate - reference_rate,
                "reference_click_rate": reference_click_rate,
                "recent_click_rate": recent_click_rate,
                "click_rate_difference": recent_click_rate - reference_click_rate,
                "topk_impact": point.impact,
                "ci_lower": lower,
                "ci_upper": upper,
                "evidence_level": evidence,
                "unresolved_mass": point.unresolved_mass,
                "changed_contexts": point.changed_contexts,
                "unresolved_contexts": point.unresolved_contexts,
                "valid_bootstrap_runs": len(bootstrap_impacts),
            }
        )
        detail_rows.extend(
            context_change_rows(
                transition,
                reference_counts,
                reference_long_views,
                recent_counts,
                recent_long_views,
                point.reference_sets,
                point.recent_sets,
                context_names,
                action_names,
                args.prior_strength,
            )
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    windows_path = args.output_dir / "daily_long_view_windows.csv"
    with windows_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    details_path = args.output_dir / "daily_long_view_context_changes.csv"
    with details_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(detail_rows[0]))
        writer.writeheader()
        writer.writerows(detail_rows)

    evidence_counts = {
        level: sum(row["evidence_level"] == level for row in rows)
        for level in ("low", "uncertain", "high")
    }
    summary = {
        "windows": window_count,
        "transitions": len(rows),
        "total_changed_context_events": sum(
            int(row["changed_contexts"]) for row in rows
        ),
        "evidence_counts": evidence_counts,
        "mean_impact": float(np.mean([row["topk_impact"] for row in rows])),
        "max_impact": float(np.max([row["topk_impact"] for row in rows])),
        "mean_unresolved_mass": float(
            np.mean([row["unresolved_mass"] for row in rows])
        ),
        "parameters": {
            "reward": "long_view",
            "top_k": args.top_k,
            "min_exposures": args.min_exposures,
            "margin": args.margin,
            "prior_strength": args.prior_strength,
            "delta0": args.delta0,
            "delta1": args.delta1,
            "max_unresolved": args.max_unresolved,
            "bootstrap": args.bootstrap,
            "window_hours": args.window_hours,
            "seed": args.seed,
        },
    }
    (args.output_dir / "daily_long_view_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"windows={windows_path}")
    print(f"details={details_path}")


if __name__ == "__main__":
    main()
