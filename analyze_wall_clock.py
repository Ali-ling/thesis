"""Aggregate paired wall-clock ratios from a fixed-vs-decision experiment."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=Path,
        default=Path("results/fast_monitor_confirm_v1/pilot_runs.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/fast_monitor_confirm_v1/analysis/wall_clock_aggregate.json"
        ),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20272001)
    parser.add_argument(
        "--replacement-runs",
        nargs="*",
        type=Path,
        default=[],
        help="Optional repeated runs used for a clearly labeled sensitivity analysis.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.runs.open("r", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    fixed = {
        (int(row["seed"]), str(row["scenario"])): row
        for row in rows
        if row["method"] == "fixed"
    }
    decision = {
        (int(row["seed"]), str(row["scenario"])): row
        for row in rows
        if row["method"] == "decision"
    }
    for replacement_path in args.replacement_runs:
        with replacement_path.open("r", newline="", encoding="utf-8-sig") as file:
            replacements = list(csv.DictReader(file))
        if replacements:
            replacement = replacements[0]
            decision[
                (int(replacement["seed"]), str(replacement["scenario"]))
            ] = replacement
    seeds = sorted({seed for seed, _ in fixed} & {seed for seed, _ in decision})
    scenario_names = sorted({scenario for _, scenario in fixed})
    seed_ratios: list[float] = []
    seed_total_ratios: list[float] = []
    detail: list[dict[str, object]] = []
    for seed in seeds:
        ratios = []
        fixed_total = 0.0
        decision_total = 0.0
        for scenario in scenario_names:
            fixed_row = fixed[(seed, scenario)]
            decision_row = decision[(seed, scenario)]
            fixed_time = float(fixed_row.get("total_wall_clock_seconds", 0.0) or 0.0)
            decision_time = float(
                decision_row.get("total_wall_clock_seconds", 0.0) or 0.0
            )
            if fixed_time <= 0.0:
                continue
            ratio = decision_time / fixed_time - 1.0
            ratios.append(ratio)
            fixed_total += fixed_time
            decision_total += decision_time
            detail.append(
                {
                    "seed": seed,
                    "scenario": scenario,
                    "fixed_wall_clock_seconds": fixed_time,
                    "decision_wall_clock_seconds": decision_time,
                    "relative_wall_clock_difference": ratio,
                }
            )
        if ratios:
            seed_ratios.append(float(np.mean(ratios)))
        if fixed_total > 0.0:
            seed_total_ratios.append(decision_total / fixed_total - 1.0)

    rng = np.random.default_rng(args.seed)

    def bootstrap(values: np.ndarray) -> tuple[float, float, float]:
        means = np.asarray(
            [
                np.mean(rng.choice(values, size=values.size, replace=True))
                for _ in range(args.bootstrap_samples)
            ]
        )
        return (
            float(np.mean(values)),
            float(np.quantile(means, 0.025)),
            float(np.quantile(means, 0.975)),
        )

    ratio_mean, ratio_lower, ratio_upper = bootstrap(np.asarray(seed_ratios))
    total_mean, total_lower, total_upper = bootstrap(
        np.asarray(seed_total_ratios)
    )
    output = {
        "seeds": seeds,
        "scenario_count": len(scenario_names),
        "mean_of_scenario_ratios": {
            "mean": ratio_mean,
            "ci_lower": ratio_lower,
            "ci_upper": ratio_upper,
        },
        "pooled_time_ratio": {
            "mean": total_mean,
            "ci_lower": total_lower,
            "ci_upper": total_upper,
        },
        "success_at_5_percent": int(
            ratio_mean <= -0.05 and ratio_upper < 0.0
        ),
        "details": detail,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
