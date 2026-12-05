"""Aggregate the Flappy Bird decision-targeted local calibration prototype."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


METHODS = ["fixed", "decision_local", "random_local"]
ADAPT_SEEDS = [20278501, 20278502, 20278503]


def mean_ci(values: list[float]) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    mean = float(array.mean())
    if array.size < 2:
        return mean, mean, mean
    half_width = float(
        stats.sem(array) * stats.t.ppf(0.975, array.size - 1)
    )
    return mean, mean - half_width, mean + half_width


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
        default=Path(".external/flappy_v3_local_adapt"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/flappy_local_adapt_v1"),
    )
    parser.add_argument("--adapt-seeds", nargs="+", type=int, default=ADAPT_SEEDS)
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
        decision = records[(seed, "decision_local")]
        random = records[(seed, "random_local")]
        rows.append(
            {
                "seed": seed,
                "fixed_physics": float(fixed["physics_evaluation"]["mean_score"]),
                "decision_physics": float(
                    decision["physics_evaluation"]["mean_score"]
                ),
                "random_physics": float(
                    random["physics_evaluation"]["mean_score"]
                ),
                "fixed_baseline": float(
                    fixed["baseline_evaluation"]["mean_score"]
                ),
                "decision_baseline": float(
                    decision["baseline_evaluation"]["mean_score"]
                ),
                "random_baseline": float(
                    random["baseline_evaluation"]["mean_score"]
                ),
                "decision_vs_fixed": float(
                    decision["physics_evaluation"]["mean_score"]
                    - fixed["physics_evaluation"]["mean_score"]
                ),
                "decision_vs_random": float(
                    decision["physics_evaluation"]["mean_score"]
                    - random["physics_evaluation"]["mean_score"]
                ),
                "decision_local_steps": int(
                    sum(row["local_steps"] for row in decision["history"])
                ),
                "random_local_steps": int(
                    sum(row["local_steps"] for row in random["history"])
                ),
                "decision_target_count": int(
                    sum(row["target_count"] for row in decision["history"])
                ),
            }
        )

    means = {}
    for field in [
        "fixed_physics",
        "decision_physics",
        "random_physics",
        "fixed_baseline",
        "decision_baseline",
        "random_baseline",
        "decision_vs_fixed",
        "decision_vs_random",
    ]:
        values = [float(row[field]) for row in rows]
        mean, lower, upper = mean_ci(values)
        means[field] = {
            "mean": mean,
            "ci_lower": lower,
            "ci_upper": upper,
            "values": values,
        }

    positive_vs_random = sum(
        float(row["decision_vs_random"]) > 0.0 for row in rows
    )
    checks = {
        "decision_beats_random_by_0_5": (
            means["decision_vs_random"]["mean"] >= 0.5
        ),
        "decision_not_worse_than_fixed": (
            means["decision_vs_fixed"]["mean"] >= 0.0
        ),
        "at_least_two_positive_seed_directions": positive_vs_random >= 2,
        "baseline_score_at_least_1": (
            means["decision_baseline"]["mean"] >= 1.0
        ),
        "equal_local_gradient_budget": all(
            int(row["decision_local_steps"]) == int(row["random_local_steps"])
            for row in rows
        ),
    }
    summary = {
        "status": "three-seed development prototype",
        "seeds": args.adapt_seeds,
        "means": means,
        "positive_direction_seeds_vs_random": positive_vs_random,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "boundary": (
            "The local teacher is a 12-step engine action-value proxy, not "
            "infinite-horizon Q*. The physics version is a controlled "
            "open-source game variant, not an official release history."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "seed_summary.csv", rows)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    labels = ["fixed", "decision_local", "random_local"]
    fields = ["fixed_physics", "decision_physics", "random_physics"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    means_physics = [means[field]["mean"] for field in fields]
    lower = [
        means[field]["mean"] - means[field]["ci_lower"] for field in fields
    ]
    upper = [
        means[field]["ci_upper"] - means[field]["mean"] for field in fields
    ]
    axes[0].bar(labels, means_physics, color=["#6b7280", "#b45309", "#7c3aed"])
    axes[0].errorbar(
        labels,
        means_physics,
        yerr=[lower, upper],
        fmt="none",
        color="black",
        capsize=4,
    )
    axes[0].set_ylabel("Physics mean score")
    axes[0].set_title("Adaptation performance")

    for seed in args.adapt_seeds:
        axes[1].plot(
            [0, 1],
            [
                records[(seed, "decision_local")]["baseline_evaluation"]["mean_score"],
                records[(seed, "decision_local")]["physics_evaluation"]["mean_score"],
            ],
            marker="o",
            label=str(seed),
        )
    axes[1].set_xticks([0, 1], ["baseline env", "physics env"])
    axes[1].set_ylabel("Decision-local score")
    axes[1].set_title("Retention versus adaptation")
    axes[1].legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(args.output_dir / "flappy_local_adaptation_v1.png", dpi=180)
    plt.close(figure)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
