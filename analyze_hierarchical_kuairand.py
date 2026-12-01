"""Run the hierarchical monitor on real KuaiRand daily windows."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from hierarchical_change_monitor import (
    HierarchicalMonitorConfig,
    hierarchical_change,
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
        default=Path("results/kuairand_hierarchical_prototype"),
    )
    parser.add_argument("--window-hours", type=int, default=24)
    parser.add_argument("--posterior-samples", type=int, default=1_000)
    parser.add_argument("--context-prior-strength", type=float, default=50.0)
    parser.add_argument("--window-prior-strength", type=float, default=50.0)
    parser.add_argument("--delta0", type=float, default=0.03)
    parser.add_argument("--delta1", type=float, default=0.15)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20272101)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = np.load(args.data)
    counts = data["counts"]
    long_views = data["long_views"]
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    blocks_per_window = args.window_hours * 60 // int(metadata["block_minutes"])
    first_full_block = blocks_per_window
    window_count = (counts.shape[0] - first_full_block) // blocks_per_window
    counts = counts[
        first_full_block : first_full_block + window_count * blocks_per_window
    ].reshape(
        window_count,
        blocks_per_window,
        counts.shape[1],
        counts.shape[2],
    ).sum(axis=1)
    long_views = long_views[
        first_full_block : first_full_block + window_count * blocks_per_window
    ].reshape(
        window_count,
        blocks_per_window,
        long_views.shape[1],
        long_views.shape[2],
    ).sum(axis=1)

    rows: list[dict[str, object]] = []
    range_start = datetime.fromisoformat(metadata["range_start"])
    for transition in range(1, window_count):
        config = HierarchicalMonitorConfig(
            context_prior_strength=args.context_prior_strength,
            window_prior_strength=args.window_prior_strength,
            posterior_samples=args.posterior_samples,
            delta0=args.delta0,
            delta1=args.delta1,
            confidence_level=args.confidence,
            random_seed=args.seed + transition,
        )
        result = hierarchical_change(
            counts[transition - 1],
            long_views[transition - 1],
            counts[transition],
            long_views[transition],
            config,
        )
        window_start = range_start + timedelta(
            hours=args.window_hours * (transition + 1)
        )
        rows.append(
            {
                "transition": transition,
                "window_start": window_start.isoformat(),
                "impact": result.impact,
                "ci_lower": result.impact_ci_lower,
                "ci_upper": result.impact_ci_upper,
                "evidence_level": result.evidence_level,
                "unresolved_mass": result.unresolved_mass,
                "decision_confidence": result.decision_confidence,
                "changed_contexts": int(
                    np.count_nonzero(
                        result.reference_best_actions
                        != result.recent_best_actions
                    )
                ),
                "mean_context_change_probability": float(
                    np.dot(
                        result.occupancy,
                        result.context_change_probabilities,
                    )
                ),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    windows_path = args.output_dir / "daily_windows.csv"
    with windows_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "windows": window_count,
        "transitions": len(rows),
        "evidence_counts": {
            level: sum(row["evidence_level"] == level for row in rows)
            for level in ("low", "uncertain", "high")
        },
        "mean_impact": float(np.mean([row["impact"] for row in rows])),
        "max_impact": float(np.max([row["impact"] for row in rows])),
        "mean_decision_confidence": float(
            np.mean([row["decision_confidence"] for row in rows])
        ),
        "mean_unresolved_mass": float(
            np.mean([row["unresolved_mass"] for row in rows])
        ),
        "parameters": {
            "window_hours": args.window_hours,
            "posterior_samples": args.posterior_samples,
            "context_prior_strength": args.context_prior_strength,
            "window_prior_strength": args.window_prior_strength,
            "delta0": args.delta0,
            "delta1": args.delta1,
            "confidence": args.confidence,
            "seed": args.seed,
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"windows={windows_path}")


if __name__ == "__main__":
    main()
