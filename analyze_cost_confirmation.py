"""Paired cost and value analysis for a fixed-versus-decision timing run."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


COMPONENTS = {
    "rollout": "total_rollout_seconds",
    "detection": "total_detection_seconds",
    "bootstrap": "total_bootstrap_seconds",
    "ppo_update": "total_ppo_update_seconds",
    "policy_evaluation": "total_policy_evaluation_seconds",
    "total": "total_wall_clock_seconds",
}


def bootstrap_ci(
    values: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    means = np.asarray(
        [
            np.mean(rng.choice(values, size=values.size, replace=True))
            for _ in range(samples)
        ]
    )
    return (
        float(np.mean(values)),
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=Path,
        default=Path("results/cost_confirm_v1/pilot_runs.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/cost_confirm_v1/analysis/cost_summary.json"),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20274901)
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
    keys = sorted(set(fixed) & set(decision))
    scenarios = sorted({scenario for _, scenario in keys})
    seeds = sorted({seed for seed, _ in keys})
    details: list[dict[str, object]] = []
    for seed, scenario in keys:
        fixed_row = fixed[(seed, scenario)]
        decision_row = decision[(seed, scenario)]
        fixed_value = float(fixed_row["final_value"])
        decision_value = float(decision_row["final_value"])
        item: dict[str, object] = {
            "seed": seed,
            "scenario": scenario,
            "fixed_final_value": fixed_value,
            "decision_final_value": decision_value,
            "relative_value_difference": decision_value / fixed_value - 1.0,
        }
        for component, field in COMPONENTS.items():
            fixed_time = float(fixed_row[field])
            decision_time = float(decision_row[field])
            item[f"fixed_{component}_seconds"] = fixed_time
            item[f"decision_{component}_seconds"] = decision_time
            item[f"{component}_ratio"] = (
                decision_time / fixed_time - 1.0
                if fixed_time > 0.0
                else None
            )
        details.append(item)

    scenario_rows = []
    for index, scenario in enumerate(scenarios):
        group = [row for row in details if row["scenario"] == scenario]
        value_values = np.asarray(
            [float(row["relative_value_difference"]) for row in group]
        )
        time_values = np.asarray(
            [float(row["total_ratio"]) for row in group]
        )
        value_mean, value_low, value_high = bootstrap_ci(
            value_values,
            samples=args.bootstrap_samples,
            seed=args.seed + index,
        )
        time_mean, time_low, time_high = bootstrap_ci(
            time_values,
            samples=args.bootstrap_samples,
            seed=args.seed + 100 + index,
        )
        scenario_rows.append(
            {
                "scenario": scenario,
                "relative_value_difference": value_mean,
                "relative_value_ci_lower": value_low,
                "relative_value_ci_upper": value_high,
                "noninferior_at_minus_2pct": bool(value_low > -0.02),
                "relative_wall_clock_difference": time_mean,
                "relative_wall_clock_ci_lower": time_low,
                "relative_wall_clock_ci_upper": time_high,
            }
        )

    seed_ratios = []
    for seed in seeds:
        seed_rows = [row for row in details if row["seed"] == seed]
        seed_ratios.append(
            float(np.mean([float(row["total_ratio"]) for row in seed_rows]))
        )
    seed_ratio_mean, seed_ratio_low, seed_ratio_high = bootstrap_ci(
        np.asarray(seed_ratios),
        samples=args.bootstrap_samples,
        seed=args.seed + 1000,
    )
    fixed_total = sum(
        float(fixed[(seed, scenario)]["total_wall_clock_seconds"])
        for seed, scenario in keys
    )
    decision_total = sum(
        float(decision[(seed, scenario)]["total_wall_clock_seconds"])
        for seed, scenario in keys
    )

    component_summary = {}
    for component in COMPONENTS:
        fixed_values = [
            float(fixed[(seed, scenario)][COMPONENTS[component]])
            for seed, scenario in keys
        ]
        decision_values = [
            float(decision[(seed, scenario)][COMPONENTS[component]])
            for seed, scenario in keys
        ]
        component_summary[component] = {
            "fixed_mean_seconds": float(np.mean(fixed_values)),
            "decision_mean_seconds": float(np.mean(decision_values)),
            "mean_difference_seconds": float(
                np.mean(decision_values) - np.mean(fixed_values)
            ),
            "ratio_of_means": float(
                np.mean(decision_values) / np.mean(fixed_values) - 1.0
            )
            if np.mean(fixed_values) > 0.0
            else None,
        }

    ppo_saving = -component_summary["ppo_update"]["mean_difference_seconds"]
    # bootstrap is a sub-interval of detection in the trainer logs.
    monitoring_overhead = component_summary["detection"][
        "mean_difference_seconds"
    ]
    net_saving = ppo_saving - monitoring_overhead
    accounted_total_difference = sum(
        component_summary[name]["mean_difference_seconds"]
        for name in ("rollout", "detection", "ppo_update", "policy_evaluation")
    )
    result = {
        "seeds": seeds,
        "scenarios": scenarios,
        "paired_runs": len(keys),
        "overall": {
            "mean_of_seed_scenario_time_ratios": seed_ratio_mean,
            "seed_ratio_ci_lower": seed_ratio_low,
            "seed_ratio_ci_upper": seed_ratio_high,
            "pooled_time_ratio": decision_total / fixed_total - 1.0,
            "fixed_total_seconds": fixed_total,
            "decision_total_seconds": decision_total,
            "success_at_5_percent": bool(
                seed_ratio_mean <= -0.05 and seed_ratio_high < 0.0
            ),
        },
        "scenario_results": scenario_rows,
        "components": component_summary,
        "break_even": {
            "mean_ppo_update_saving_seconds": ppo_saving,
            "mean_detection_overhead_seconds": monitoring_overhead,
            "mean_bootstrap_subcomponent_seconds": component_summary[
                "bootstrap"
            ]["mean_difference_seconds"],
            "mean_net_saving_seconds": net_saving,
            "monitor_overhead_exceeds_ppo_saving": bool(
                monitoring_overhead > ppo_saving
            ),
            "accounted_total_difference_seconds": accounted_total_difference,
            "residual_vs_recorded_total_seconds": component_summary["total"][
                "mean_difference_seconds"
            ]
            - accounted_total_difference,
        },
        "details": details,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (args.output.parent / "scenario_summary.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(scenario_rows[0]))
        writer.writeheader()
        writer.writerows(scenario_rows)
    with (args.output.parent / "component_summary.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        component_rows = [
            {"component": component, **values}
            for component, values in component_summary.items()
        ]
        writer = csv.DictWriter(file, fieldnames=list(component_rows[0]))
        writer.writeheader()
        writer.writerows(component_rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(len(scenario_rows))
    labels = [row["scenario"] for row in scenario_rows]
    means = np.asarray(
        [row["relative_wall_clock_difference"] for row in scenario_rows]
    )
    errors = np.vstack(
        [
            means
            - np.asarray(
                [row["relative_wall_clock_ci_lower"] for row in scenario_rows]
            ),
            np.asarray(
                [row["relative_wall_clock_ci_upper"] for row in scenario_rows]
            )
            - means,
        ]
    )
    axes[0].bar(x, means * 100.0, color="#4c72b0")
    axes[0].errorbar(x, means * 100.0, yerr=errors * 100.0, fmt="none", color="black")
    axes[0].axhline(-5.0, color="#c44e52", linestyle="--", label="-5% target")
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xticks(x, labels, rotation=25)
    axes[0].set_ylabel("Wall-clock change (%)")
    axes[0].set_title("Paired end-to-end timing")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    component_names = ["ppo_update", "detection", "rollout", "total"]
    component_values = [
        component_summary[name]["mean_difference_seconds"]
        for name in component_names
    ]
    axes[1].bar(
        np.arange(len(component_names)),
        component_values,
        color=["#55a868", "#c44e52", "#dd8452", "#4c72b0"],
    )
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_xticks(np.arange(len(component_names)), component_names, rotation=20)
    axes[1].set_ylabel("decision - fixed (seconds)")
    axes[1].set_title("Mean component difference")
    axes[1].grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(args.output.parent / "cost_confirmation.png", dpi=180)
    plt.close(figure)
    print(json.dumps({key: result[key] for key in result if key != "details"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
