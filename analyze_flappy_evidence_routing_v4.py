"""Aggregate and gate the independent Flappy Bird v4 experiment."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


METHODS = ("fixed", "decision_residual", "random_residual")
ADAPT_SEEDS = (20279301, 20279302, 20279303)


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


def local_summary(record: dict) -> dict[str, float]:
    rows = [
        row
        for row in record["history"]
        if int(row["target_count"]) > 0
    ]
    target_count = sum(int(row["target_count"]) for row in rows)
    steps = sum(int(row["local_steps"]) for row in rows)
    weights = np.asarray(
        [int(row["target_count"]) for row in rows],
        dtype=np.float64,
    )
    before = (
        float(
            np.average(
                [float(row["target_accuracy_before"]) for row in rows],
                weights=weights,
            )
        )
        if rows
        else 0.0
    )
    after = (
        float(
            np.average(
                [float(row["target_accuracy_after"]) for row in rows],
                weights=weights,
            )
        )
        if rows
        else 0.0
    )
    final_after = (
        float(rows[-1]["target_accuracy_after"]) if rows else 0.0
    )
    return {
        "target_count": target_count,
        "local_steps": steps,
        "target_accuracy_before": before,
        "target_accuracy_after": after,
        "final_target_accuracy_after": final_after,
        "selected_conflict_fraction": float(
            np.mean(
                [
                    float(row["selected_conflict_fraction"])
                    for row in rows
                ]
            )
        )
        if rows
        else 0.0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(".external/flappy_v4_adapt"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/flappy_evidence_routing_v4"),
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
        decision = records[(seed, "decision_residual")]
        random = records[(seed, "random_residual")]
        decision_local = local_summary(decision)
        random_local = local_summary(random)
        rows.append(
            {
                "seed": seed,
                "fixed_target": float(fixed["target_after"]["mean_score"]),
                "decision_target": float(
                    decision["target_after"]["mean_score"]
                ),
                "random_target": float(
                    random["target_after"]["mean_score"]
                ),
                "fixed_retention": float(fixed["baseline_retention"]),
                "decision_retention": float(
                    decision["baseline_retention"]
                ),
                "random_retention": float(random["baseline_retention"]),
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
                "decision_target_accuracy_before": float(
                    decision_local["target_accuracy_before"]
                ),
                "decision_target_accuracy_after": float(
                    decision_local["target_accuracy_after"]
                ),
                "decision_final_target_accuracy": float(
                    decision_local["final_target_accuracy_after"]
                ),
                "random_target_accuracy_after": float(
                    random_local["target_accuracy_after"]
                ),
                "decision_selected_conflict_fraction": float(
                    decision_local["selected_conflict_fraction"]
                ),
                "random_selected_conflict_fraction": float(
                    random_local["selected_conflict_fraction"]
                ),
            }
        )

    fields = (
        "fixed_target",
        "decision_target",
        "random_target",
        "fixed_retention",
        "decision_retention",
        "random_retention",
        "decision_vs_fixed",
        "decision_vs_random",
        "decision_target_accuracy_before",
        "decision_target_accuracy_after",
        "decision_final_target_accuracy",
        "random_target_accuracy_after",
        "decision_selected_conflict_fraction",
        "random_selected_conflict_fraction",
    )
    means = {
        field: interval([float(row[field]) for row in rows])
        for field in fields
    }
    positive_directions = sum(
        float(row["decision_vs_random"]) > 0 for row in rows
    )
    checks = {
        "exact_equal_budget": all(
            int(row["decision_target_count"]) == 192
            and int(row["random_target_count"]) == 192
            and int(row["decision_local_steps"]) == 1200
            and int(row["random_local_steps"]) == 1200
            for row in rows
        ),
        "final_teacher_accuracy_at_least_0_8_each_seed": all(
            float(row["decision_final_target_accuracy"]) >= 0.80
            for row in rows
        ),
        "decision_vs_random_mean_at_least_0_25": (
            float(means["decision_vs_random"]["mean"]) >= 0.25
        ),
        "at_least_two_positive_seed_directions": positive_directions >= 2,
        "decision_vs_fixed_mean_not_negative": (
            float(means["decision_vs_fixed"]["mean"]) >= 0.0
        ),
        "decision_retention_at_least_0_95": (
            float(means["decision_retention"]["mean"]) >= 0.95
        ),
    }
    summary = {
        "status": "independent three-seed v4 development experiment",
        "seeds": args.adapt_seeds,
        "target_version": records[
            (args.adapt_seeds[0], "decision_residual")
        ]["target_version"],
        "means": means,
        "positive_direction_seeds_vs_random": positive_directions,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "boundary": (
            "The teacher is a 12-step action-value proxy. strong_a is a "
            "controlled open-source game variant. A pass only permits a "
            "fresh 10-seed confirmation."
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

    labels = ["fixed", "decision_residual", "random_residual"]
    score_fields = (
        "fixed_target",
        "decision_target",
        "random_target",
    )
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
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
        color=["#6b7280", "#b45309", "#7c3aed"],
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
    axes[0].set_title("Adaptation performance")

    retention_fields = (
        "fixed_retention",
        "decision_retention",
        "random_retention",
    )
    axes[1].bar(
        labels,
        [float(means[field]["mean"]) for field in retention_fields],
        color=["#6b7280", "#b45309", "#7c3aed"],
    )
    axes[1].axhline(0.95, color="black", linestyle="--", linewidth=1)
    axes[1].set_ylabel("Baseline retention ratio")
    axes[1].set_title("Retention versus adaptation")
    figure.tight_layout()
    figure.savefig(
        args.output_dir / "flappy_evidence_routing_v4.png",
        dpi=180,
    )
    plt.close(figure)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
