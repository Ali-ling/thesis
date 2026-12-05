"""Aggregate and gate the Flappy Bird v7 routing experiment."""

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
    "isolated_decision",
)
ADAPT_SEEDS = (20280501, 20280502, 20280503)


def interval(values: list[float]) -> dict[str, object]:
    array = np.asarray(values, dtype=np.float64)
    mean = float(array.mean())
    if array.size < 2:
        lower = upper = mean
    else:
        half_width = float(
            stats.sem(array) * stats.t.ppf(0.975, array.size - 1)
        )
        lower = mean - half_width
        upper = mean + half_width
    return {
        "mean": mean,
        "ci_lower": lower,
        "ci_upper": upper,
        "values": values,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(".external/flappy_v7_adapt"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/flappy_route_switching_v7"),
    )
    parser.add_argument(
        "--adapt-seeds",
        nargs="+",
        type=int,
        default=list(ADAPT_SEEDS),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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
        decision = records[(seed, "isolated_decision")]
        row["decision_switch_positions"] = ",".join(
            str(value) for value in decision["switch_positions"]
        )
        row["decision_prechange_task_blocks"] = sum(
            int(
                item["block"] < 4
                and item["route_after"] == "task"
            )
            for item in decision["history"]
        )
        row["oracle_task_updates"] = int(
            records[(seed, "isolated_oracle")]["update_counts"]["task"]
        )
        row["decision_task_updates"] = int(
            decision["update_counts"]["task"]
        )
        rows.append(row)

    fields = [
        field
        for field in rows[0]
        if field != "seed"
    ]
    numeric_fields = [
        field
        for field in fields
        if field != "decision_switch_positions"
    ]
    means = {
        field: interval([float(row[field]) for row in rows])
        for field in numeric_fields
    }
    decision_switches = {
        seed: records[(seed, "isolated_decision")]["switch_positions"]
        for seed in args.adapt_seeds
    }
    entry_delays = []
    reversion_delays = []
    for switches in decision_switches.values():
        entry_delays.append(
            min(
                [max(0, value - 4) for value in switches if value >= 4]
                or [99]
            )
        )
        reversion_delays.append(
            min(
                [max(0, value - 8) for value in switches if value >= 8]
                or [99]
            )
        )
    checks = {
        "fixed_retention_below_0_90": (
            float(means["fixed_shared_retention"]["mean"]) < 0.90
        ),
        "oracle_retention_at_least_0_99": (
            float(means["isolated_oracle_retention"]["mean"]) >= 0.99
        ),
        "decision_retention_at_least_0_99": (
            float(means["isolated_decision_retention"]["mean"]) >= 0.99
        ),
        "decision_within_0_10_of_oracle": (
            float(means["isolated_decision_target"]["mean"])
            - float(means["isolated_oracle_target"]["mean"])
            >= -0.10
        ),
        "decision_within_0_10_of_fixed": (
            float(means["isolated_decision_target"]["mean"])
            - float(means["fixed_shared_target"]["mean"])
            >= -0.10
        ),
        "no_prechange_task_route": all(
            int(row["decision_prechange_task_blocks"]) == 0 for row in rows
        ),
        "entry_and_reversion_delay_at_most_1": (
            max(entry_delays) <= 1 and max(reversion_delays) <= 1
        ),
    }
    summary = {
        "status": "independent three-seed v7 development experiment",
        "seeds": args.adapt_seeds,
        "means": means,
        "decision_switches": decision_switches,
        "entry_delays": entry_delays,
        "reversion_delays": reversion_delays,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "boundary": (
            "Evidence uses controlled current-version teacher rules. This is "
            "a routing mechanism test, not an unknown-change online detector."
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

    labels = ["base_only", "fixed", "oracle", "decision"]
    score_fields = (
        "base_only_target",
        "fixed_shared_target",
        "isolated_oracle_target",
        "isolated_decision_target",
    )
    retention_fields = (
        "base_only_retention",
        "fixed_shared_retention",
        "isolated_oracle_retention",
        "isolated_decision_retention",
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

    retention_means = [
        float(means[field]["mean"]) for field in retention_fields
    ]
    axes[1].bar(
        labels,
        retention_means,
        color=["#94a3b8", "#6b7280", "#2563eb", "#b45309"],
    )
    axes[1].axhline(0.99, color="black", linestyle="--", linewidth=1)
    axes[1].set_ylabel("Baseline retention ratio")
    axes[1].set_title("Original-environment retention")
    figure.tight_layout()
    figure.savefig(
        args.output_dir / "flappy_route_switching_v7.png",
        dpi=180,
    )
    plt.close(figure)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
