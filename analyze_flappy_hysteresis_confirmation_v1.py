"""Aggregate and gate the independent 10-seed Flappy routing confirmation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


METHODS = (
    "base_only",
    "fixed_shared",
    "isolated_oracle",
    "isolated_hysteresis",
)
ADAPT_SEEDS = tuple(range(20280901, 20280911))


def interval(values: list[float]) -> dict[str, object]:
    array = np.asarray(values, dtype=np.float64)
    mean = float(array.mean())
    half_width = float(
        stats.sem(array) * stats.t.ppf(0.975, array.size - 1)
    )
    return {
        "mean": mean,
        "ci_lower": mean - half_width,
        "ci_upper": mean + half_width,
        "values": values,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(".external/flappy_v8_confirm_adapt"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/flappy_hysteresis_confirm_v1"),
    )
    parser.add_argument(
        "--adapt-seeds",
        nargs="+",
        type=int,
        default=list(ADAPT_SEEDS),
    )
    args = parser.parse_args()

    records = {}
    for seed in args.adapt_seeds:
        for method in METHODS:
            path = args.input_dir / f"adapt_{method}_seed{seed}.json"
            records[(seed, method)] = json.loads(
                path.read_text(encoding="utf-8")
            )

    rows = []
    for seed in args.adapt_seeds:
        row: dict[str, object] = {"seed": seed}
        for method in METHODS:
            record = records[(seed, method)]
            row[f"{method}_target"] = float(
                record["target_after"]["mean_score"]
            )
            row[f"{method}_retention"] = float(
                record["baseline_retention"]
            )
        hysteresis = records[(seed, "isolated_hysteresis")]
        switches = hysteresis["switch_positions"]
        row["switches"] = ",".join(str(value) for value in switches)
        row["prechange_task_blocks"] = sum(
            int(
                item["block"] < 4
                and item["route_after"] == "task"
            )
            for item in hysteresis["history"]
        )
        row["hysteresis_minus_base"] = float(
            row["isolated_hysteresis_target"]
            - row["base_only_target"]
        )
        row["hysteresis_minus_fixed"] = float(
            row["isolated_hysteresis_target"]
            - row["fixed_shared_target"]
        )
        row["hysteresis_minus_oracle"] = float(
            row["isolated_hysteresis_target"]
            - row["isolated_oracle_target"]
        )
        rows.append(row)

    fields = [
        field for field in rows[0] if field not in {"seed", "switches"}
    ]
    means = {
        field: interval([float(row[field]) for row in rows])
        for field in fields
    }
    switches_by_seed = {
        seed: records[(seed, "isolated_hysteresis")]["switch_positions"]
        for seed in args.adapt_seeds
    }
    first_at_five = sum(
        int(bool(switches) and switches[0] == 5)
        for switches in switches_by_seed.values()
    )
    second_at_nine = sum(
        int(len(switches) >= 2 and switches[1] == 9)
        for switches in switches_by_seed.values()
    )
    exactly_two = sum(
        int(len(switches) == 2) for switches in switches_by_seed.values()
    )
    positive_vs_base = sum(
        float(row["hysteresis_minus_base"]) > 0 for row in rows
    )
    nonnegative_vs_fixed = sum(
        float(row["hysteresis_minus_fixed"]) >= 0 for row in rows
    )
    checks = {
        "retention_at_least_0_99": (
            float(means["isolated_hysteresis_retention"]["mean"]) >= 0.99
        ),
        "beats_base_by_0_10": (
            float(means["hysteresis_minus_base"]["mean"]) >= 0.10
        ),
        "not_more_than_0_05_below_fixed": (
            float(means["hysteresis_minus_fixed"]["mean"]) >= -0.05
        ),
        "at_least_8_positive_vs_base": positive_vs_base >= 8,
        "at_least_8_nonnegative_vs_fixed": nonnegative_vs_fixed >= 8,
        "no_prechange_task_route": all(
            int(row["prechange_task_blocks"]) == 0 for row in rows
        ),
        "at_least_9_first_switch_at_5": first_at_five >= 9,
        "at_least_9_reversion_at_9": second_at_nine >= 9,
        "at_least_9_exactly_two_switches": exactly_two >= 9,
        "oracle_retention_at_least_0_99": (
            float(means["isolated_oracle_retention"]["mean"]) >= 0.99
        ),
    }
    summary = {
        "status": "independent 10-seed confirmation",
        "seeds": args.adapt_seeds,
        "means": means,
        "switches": switches_by_seed,
        "first_switch_at_5": first_at_five,
        "reversion_at_9": second_at_nine,
        "exactly_two_switches": exactly_two,
        "positive_vs_base": positive_vs_base,
        "nonnegative_vs_fixed": nonnegative_vs_fixed,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "boundary": (
            "Evidence uses controlled current-version teacher rules; this is "
            "a supplementary game confirmation, not an unknown-change online "
            "deployment or business-value result."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "seed_summary.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    labels = ["base", "fixed", "oracle", "hysteresis"]
    score_fields = (
        "base_only_target",
        "fixed_shared_target",
        "isolated_oracle_target",
        "isolated_hysteresis_target",
    )
    retention_fields = (
        "base_only_retention",
        "fixed_shared_retention",
        "isolated_oracle_retention",
        "isolated_hysteresis_retention",
    )
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    score_means = [float(means[field]["mean"]) for field in score_fields]
    lower = [
        score_means[index] - float(means[field]["ci_lower"])
        for index, field in enumerate(score_fields)
    ]
    upper = [
        float(means[field]["ci_upper"]) - score_means[index]
        for index, field in enumerate(score_fields)
    ]
    axes[0].bar(
        labels,
        score_means,
        color=["#94a3b8", "#6b7280", "#2563eb", "#b45309"],
    )
    axes[0].errorbar(
        labels,
        score_means,
        yerr=[lower, upper],
        fmt="none",
        color="black",
        capsize=4,
    )
    axes[0].set_ylabel("strong_a mean score")
    axes[0].set_title("Task performance")
    axes[1].bar(
        labels,
        [float(means[field]["mean"]) for field in retention_fields],
        color=["#94a3b8", "#6b7280", "#2563eb", "#b45309"],
    )
    axes[1].axhline(0.99, color="black", linestyle="--", linewidth=1)
    axes[1].set_ylabel("Baseline retention ratio")
    axes[1].set_title("Original-environment retention")
    figure.tight_layout()
    figure.savefig(
        args.output_dir / "flappy_hysteresis_confirm_v1.png",
        dpi=180,
    )
    plt.close(figure)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
