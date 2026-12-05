"""Aggregate and gate the Flappy Bird v8 hysteresis-routing experiment."""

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
ADAPT_SEEDS = (20280701, 20280702, 20280703)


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(".external/flappy_v8_adapt"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/flappy_hysteresis_routing_v8"),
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
        result: dict[str, object] = {"seed": seed}
        for method in METHODS:
            record = records[(seed, method)]
            result[f"{method}_target"] = float(
                record["target_after"]["mean_score"]
            )
            result[f"{method}_retention"] = float(
                record["baseline_retention"]
            )
        hysteresis = records[(seed, "isolated_hysteresis")]
        switches = hysteresis["switch_positions"]
        result["switches"] = ",".join(str(value) for value in switches)
        result["prechange_task_blocks"] = sum(
            int(
                item["block"] < 4
                and item["route_after"] == "task"
            )
            for item in hysteresis["history"]
        )
        result["hysteresis_task_updates"] = int(
            hysteresis["update_counts"]["task"]
        )
        rows.append(result)

    numeric_fields = [
        key for key in rows[0] if key not in {"seed", "switches"}
    ]
    means = {
        field: interval([float(row[field]) for row in rows])
        for field in numeric_fields
    }
    decision_switches = {
        seed: records[(seed, "isolated_hysteresis")]["switch_positions"]
        for seed in args.adapt_seeds
    }
    checks = {
        "decision_retention_at_least_0_99": (
            float(means["isolated_hysteresis_retention"]["mean"]) >= 0.99
        ),
        "decision_not_below_fixed": (
            float(means["isolated_hysteresis_target"]["mean"])
            >= float(means["fixed_shared_target"]["mean"])
        ),
        "decision_beats_base_only_by_0_10": (
            float(means["isolated_hysteresis_target"]["mean"])
            - float(means["base_only_target"]["mean"])
            >= 0.10
        ),
        "no_prechange_task_route": all(
            int(row["prechange_task_blocks"]) == 0 for row in rows
        ),
        "switch_count_exactly_two": all(
            len(switches) == 2 for switches in decision_switches.values()
        ),
        "switch_positions_within_one_block": all(
            len(switches) == 2
            and 4 <= int(switches[0]) <= 5
            and 8 <= int(switches[1]) <= 9
            for switches in decision_switches.values()
        ),
        "oracle_retention_at_least_0_99": (
            float(means["isolated_oracle_retention"]["mean"]) >= 0.99
        ),
    }
    summary = {
        "status": "independent three-seed v8 development experiment",
        "seeds": args.adapt_seeds,
        "means": means,
        "decision_switches": decision_switches,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "boundary": (
            "Evidence uses controlled current-version teacher rules; this is "
            "a routing mechanism test rather than unknown-change detection."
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

    labels = ["base_only", "fixed", "oracle", "hysteresis"]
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
        args.output_dir / "flappy_hysteresis_routing_v8.png",
        dpi=180,
    )
    plt.close(figure)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
