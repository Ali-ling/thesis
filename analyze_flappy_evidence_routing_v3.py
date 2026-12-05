"""Aggregate and gate the independent Flappy Bird v3 experiment."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


METHODS = ("fixed", "decision_residual", "random_residual")
ADAPT_SEEDS = (20278901, 20278902, 20278903)


def mean_ci(values: list[float]) -> dict[str, object]:
    array = np.asarray(values, dtype=np.float64)
    mean = float(array.mean())
    if array.size < 2:
        return {
            "mean": mean,
            "ci_lower": mean,
            "ci_upper": mean,
            "values": values,
        }
    half_width = float(
        stats.sem(array) * stats.t.ppf(0.975, array.size - 1)
    )
    return {
        "mean": mean,
        "ci_lower": mean - half_width,
        "ci_upper": mean + half_width,
        "values": values,
    }


def local_budget(record: dict) -> dict[str, int]:
    return {
        "local_steps": int(
            sum(int(row["local_steps"]) for row in record["history"])
        ),
        "target_count": int(
            sum(int(row["target_count"]) for row in record["history"])
        ),
        "blocks": len(record["history"]),
    }


def local_accuracy(record: dict) -> tuple[float, float]:
    rows = [
        row
        for row in record["history"]
        if int(row["target_count"]) > 0
    ]
    if not rows:
        return 0.0, 0.0
    weights = np.asarray(
        [int(row["target_count"]) for row in rows],
        dtype=np.float64,
    )
    before = np.asarray(
        [float(row["target_accuracy_before"]) for row in rows],
        dtype=np.float64,
    )
    after = np.asarray(
        [float(row["target_accuracy_after"]) for row in rows],
        dtype=np.float64,
    )
    return (
        float(np.average(before, weights=weights)),
        float(np.average(after, weights=weights)),
    )


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(".external/flappy_v3_evidence_adapt"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/flappy_evidence_routing_v3"),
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
    records: dict[tuple[int, str], dict] = {}
    for seed in args.adapt_seeds:
        for method in METHODS:
            path = args.input_dir / f"adapt_{method}_seed{seed}.json"
            records[(seed, method)] = json.loads(
                path.read_text(encoding="utf-8")
            )

    rows: list[dict[str, object]] = []
    for seed in args.adapt_seeds:
        fixed = records[(seed, "fixed")]
        decision = records[(seed, "decision_residual")]
        random = records[(seed, "random_residual")]
        decision_before, decision_after = local_accuracy(decision)
        random_before, random_after = local_accuracy(random)
        rows.append(
            {
                "seed": seed,
                "fixed_physics": float(fixed["physics_after"]["mean_score"]),
                "decision_physics": float(
                    decision["physics_after"]["mean_score"]
                ),
                "random_physics": float(
                    random["physics_after"]["mean_score"]
                ),
                "fixed_retention": float(fixed["baseline_retention"]),
                "decision_retention": float(decision["baseline_retention"]),
                "random_retention": float(random["baseline_retention"]),
                "decision_vs_fixed": float(
                    decision["physics_after"]["mean_score"]
                    - fixed["physics_after"]["mean_score"]
                ),
                "decision_vs_random": float(
                    decision["physics_after"]["mean_score"]
                    - random["physics_after"]["mean_score"]
                ),
                "decision_local_steps": int(
                    local_budget(decision)["local_steps"]
                ),
                "random_local_steps": int(
                    local_budget(random)["local_steps"]
                ),
                "decision_target_count": int(
                    local_budget(decision)["target_count"]
                ),
                "random_target_count": int(
                    local_budget(random)["target_count"]
                ),
                "decision_blocks": int(local_budget(decision)["blocks"]),
                "random_blocks": int(local_budget(random)["blocks"]),
                "decision_target_accuracy_before": decision_before,
                "decision_target_accuracy_after": decision_after,
                "random_target_accuracy_before": random_before,
                "random_target_accuracy_after": random_after,
            }
        )

    metric_fields = (
        "fixed_physics",
        "decision_physics",
        "random_physics",
        "fixed_retention",
        "decision_retention",
        "random_retention",
        "decision_vs_fixed",
        "decision_vs_random",
    )
    means = {
        field: mean_ci([float(row[field]) for row in rows])
        for field in metric_fields
    }
    positive_vs_random = sum(
        float(row["decision_vs_random"]) > 0.0 for row in rows
    )
    checks = {
        "decision_vs_random_mean_at_least_0_25": (
            float(means["decision_vs_random"]["mean"]) >= 0.25
        ),
        "at_least_two_positive_seed_directions": positive_vs_random >= 2,
        "decision_vs_fixed_mean_not_negative": (
            float(means["decision_vs_fixed"]["mean"]) >= 0.0
        ),
        "decision_baseline_retention_at_least_0_95": (
            float(means["decision_retention"]["mean"]) >= 0.95
        ),
        "equal_positive_budget": all(
            int(row["decision_local_steps"]) == int(row["random_local_steps"])
            and int(row["decision_target_count"])
            == int(row["random_target_count"])
            and int(row["decision_blocks"]) == int(row["random_blocks"])
            for row in rows
        ),
        "decision_target_accuracy_non_decreasing_on_every_seed": all(
            float(row["decision_target_accuracy_after"])
            >= float(row["decision_target_accuracy_before"]) - 1e-12
            for row in rows
        ),
    }
    summary = {
        "status": "independent three-seed development experiment",
        "seeds": args.adapt_seeds,
        "means": means,
        "positive_direction_seeds_vs_random": positive_vs_random,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "boundary": (
            "The teacher is a 12-step engine action-value proxy, not "
            "infinite-horizon Q*. The physics version is a controlled "
            "open-source game variant. A pass permits a fresh confirmation "
            "study; it is not itself confirmatory evidence or a business result."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "seed_summary.csv", rows)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    labels = ["fixed", "decision_residual", "random_residual"]
    fields = ["fixed_physics", "decision_physics", "random_physics"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    physics_means = [float(means[field]["mean"]) for field in fields]
    lower = [
        physics_means[index] - float(means[field]["ci_lower"])
        for index, field in enumerate(fields)
    ]
    upper = [
        float(means[field]["ci_upper"]) - physics_means[index]
        for index, field in enumerate(fields)
    ]
    axes[0].bar(
        labels,
        physics_means,
        color=["#6b7280", "#b45309", "#7c3aed"],
    )
    axes[0].errorbar(
        labels,
        physics_means,
        yerr=[lower, upper],
        fmt="none",
        color="black",
        capsize=4,
    )
    axes[0].set_ylabel("Physics mean score")
    axes[0].set_title("Adaptation performance")

    retention_fields = [
        "fixed_retention",
        "decision_retention",
        "random_retention",
    ]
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
        args.output_dir / "flappy_evidence_routing_v3.png",
        dpi=180,
    )
    plt.close(figure)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
