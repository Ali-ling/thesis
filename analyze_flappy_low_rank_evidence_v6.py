"""Aggregate and gate the Flappy Bird v6 low-rank adaptation experiment."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


METHODS = ("fixed", "isolated", "decision_lora", "random_lora")
ADAPT_SEEDS = (20279901, 20279902, 20279903)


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


def local_stats(record: dict) -> dict[str, float]:
    rows = [
        row for row in record["history"] if int(row["target_count"]) > 0
    ]
    weights = np.asarray(
        [int(row["target_count"]) for row in rows],
        dtype=np.float64,
    )
    return {
        "target_count": float(
            sum(int(row["target_count"]) for row in record["history"])
        ),
        "local_steps": float(
            sum(int(row["local_steps"]) for row in record["history"])
        ),
        "accuracy_before": (
            float(
                np.average(
                    [float(row["target_accuracy_before"]) for row in rows],
                    weights=weights,
                )
            )
            if rows
            else 0.0
        ),
        "accuracy_after": (
            float(
                np.average(
                    [float(row["target_accuracy_after"]) for row in rows],
                    weights=weights,
                )
            )
            if rows
            else 0.0
        ),
        "final_accuracy": (
            float(rows[-1]["target_accuracy_after"]) if rows else 0.0
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(".external/flappy_v6_adapt"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/flappy_low_rank_evidence_v6"),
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
        fixed = records[(seed, "fixed")]
        isolated = records[(seed, "isolated")]
        decision = records[(seed, "decision_lora")]
        random = records[(seed, "random_lora")]
        decision_local = local_stats(decision)
        random_local = local_stats(random)
        rows.append(
            {
                "seed": seed,
                "fixed_target": float(fixed["target_after"]["mean_score"]),
                "isolated_target": float(
                    isolated["target_after"]["mean_score"]
                ),
                "decision_target": float(
                    decision["target_after"]["mean_score"]
                ),
                "random_target": float(
                    random["target_after"]["mean_score"]
                ),
                "fixed_retention": float(fixed["baseline_retention"]),
                "isolated_retention": float(
                    isolated["baseline_retention"]
                ),
                "decision_retention": float(
                    decision["baseline_retention"]
                ),
                "random_retention": float(random["baseline_retention"]),
                "isolated_minus_fixed": float(
                    isolated["target_after"]["mean_score"]
                    - fixed["target_after"]["mean_score"]
                ),
                "decision_vs_fixed": float(
                    decision["target_after"]["mean_score"]
                    - fixed["target_after"]["mean_score"]
                ),
                "decision_vs_random": float(
                    decision["target_after"]["mean_score"]
                    - random["target_after"]["mean_score"]
                ),
                "decision_target_count": int(
                    decision_local["target_count"]
                ),
                "random_target_count": int(random_local["target_count"]),
                "decision_local_steps": int(
                    decision_local["local_steps"]
                ),
                "random_local_steps": int(random_local["local_steps"]),
                "decision_accuracy_before": float(
                    decision_local["accuracy_before"]
                ),
                "decision_accuracy_after": float(
                    decision_local["accuracy_after"]
                ),
                "decision_final_accuracy": float(
                    decision_local["final_accuracy"]
                ),
                "random_accuracy_after": float(
                    random_local["accuracy_after"]
                ),
            }
        )

    fields = (
        "fixed_target",
        "isolated_target",
        "decision_target",
        "random_target",
        "fixed_retention",
        "isolated_retention",
        "decision_retention",
        "random_retention",
        "isolated_minus_fixed",
        "decision_vs_fixed",
        "decision_vs_random",
        "decision_accuracy_before",
        "decision_accuracy_after",
        "decision_final_accuracy",
        "random_accuracy_after",
    )
    means = {
        field: interval([float(row[field]) for row in rows])
        for field in fields
    }
    positive_vs_random = sum(
        float(row["decision_vs_random"]) > 0.0 for row in rows
    )
    checks = {
        "isolated_matches_fixed": all(
            abs(float(row["isolated_minus_fixed"])) <= 0.01 for row in rows
        ),
        "isolated_retention_at_least_0_99": (
            float(means["isolated_retention"]["mean"]) >= 0.99
        ),
        "decision_retention_at_least_0_99": (
            float(means["decision_retention"]["mean"]) >= 0.99
        ),
        "decision_vs_random_at_least_0_10": (
            float(means["decision_vs_random"]["mean"]) >= 0.10
        ),
        "at_least_two_positive_seed_directions": positive_vs_random >= 2,
        "decision_vs_fixed_drop_at_most_0_10": (
            float(means["decision_vs_fixed"]["mean"]) >= -0.10
        ),
        "decision_accuracy_mean_at_least_0_8": (
            float(means["decision_accuracy_after"]["mean"]) >= 0.80
        ),
        "exact_equal_budget": all(
            int(row["decision_target_count"]) == 192
            and int(row["random_target_count"]) == 192
            and int(row["decision_local_steps"]) == 600
            and int(row["random_local_steps"]) == 600
            for row in rows
        ),
    }
    summary = {
        "status": "independent three-seed v6 development experiment",
        "seeds": args.adapt_seeds,
        "means": means,
        "positive_direction_seeds_vs_random": positive_vs_random,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "boundary": (
            "The isolated branch shares the same task checkpoint as fixed. "
            "The low-rank adapter is a controlled prototype and the game "
            "variant is not an official version-history dataset."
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

    labels = ["fixed", "isolated", "decision_lora", "random_lora"]
    score_fields = (
        "fixed_target",
        "isolated_target",
        "decision_target",
        "random_target",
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
        color=["#6b7280", "#2563eb", "#b45309", "#7c3aed"],
    )
    axes[0].errorbar(
        labels,
        score_means,
        yerr=[lower, upper],
        fmt="none",
        color="black",
        capsize=4,
    )
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].set_ylabel("strong_a mean score")
    axes[0].set_title("Adaptation performance")

    retention_fields = (
        "fixed_retention",
        "isolated_retention",
        "decision_retention",
        "random_retention",
    )
    axes[1].bar(
        labels,
        [float(means[field]["mean"]) for field in retention_fields],
        color=["#6b7280", "#2563eb", "#b45309", "#7c3aed"],
    )
    axes[1].axhline(0.99, color="black", linestyle="--", linewidth=1)
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].set_ylabel("Baseline retention ratio")
    axes[1].set_title("Retention versus adaptation")
    figure.tight_layout()
    figure.savefig(
        args.output_dir / "flappy_low_rank_evidence_v6.png",
        dpi=180,
    )
    plt.close(figure)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
