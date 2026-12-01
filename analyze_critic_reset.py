"""Analyze the frozen critic-reset development experiment.

This script implements the go/no-go rules in
``实验协议_critic可塑性恢复_v1.md``. Development results are descriptive and
must not be presented as independent confirmation.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np


METHODS = ["fixed", "decision", "decision_critic_reset"]
SCENARIOS = ["stable", "reward_shift", "local_flip", "global_flip", "gradual_flip"]
CHANGE_SCENARIOS = ["global_flip", "gradual_flip"]


def read_runs(path: Path) -> list[dict[str, object]]:
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def numeric(row: dict[str, object], field: str, default: float = 0.0) -> float:
    value = row.get(field, "")
    if value in {"", None}:
        return default
    return float(value)


def bootstrap_mean_interval(
    values: np.ndarray,
    *,
    seed: int,
    samples: int = 10_000,
) -> tuple[float, float]:
    if values.size == 0:
        raise ValueError("cannot bootstrap an empty sample")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(samples, values.size))
    means = values[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def group_runs(
    rows: Iterable[dict[str, object]],
) -> dict[tuple[str, str], list[dict[str, object]]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["scenario"]), str(row["method"]))].append(row)
    return grouped


def paired_rows(
    grouped: dict[tuple[str, str], list[dict[str, object]]],
    scenario: str,
    left_method: str,
    right_method: str,
) -> list[tuple[dict[str, object], dict[str, object]]]:
    left = {int(row["seed"]): row for row in grouped[(scenario, left_method)]}
    right = {int(row["seed"]): row for row in grouped[(scenario, right_method)]}
    common = sorted(set(left) & set(right))
    if not common:
        raise ValueError(f"no paired seeds for {scenario}: {left_method} vs {right_method}")
    return [(left[seed], right[seed]) for seed in common]


def summarize_methods(
    grouped: dict[tuple[str, str], list[dict[str, object]]],
    *,
    online_timesteps: int,
    change_step: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    nonrecovered_delay = online_timesteps - change_step
    for scenario in SCENARIOS:
        for method in METHODS:
            group = grouped[(scenario, method)]
            rows.append(
                {
                    "scenario": scenario,
                    "method": method,
                    "runs": len(group),
                    "mean_pre_change_value": float(
                        np.mean([numeric(row, "pre_change_value") for row in group])
                    ),
                    "mean_post_change_min_value": float(
                        np.mean([numeric(row, "post_change_min_value") for row in group])
                    ),
                    "mean_final_value": float(
                        np.mean([numeric(row, "final_value") for row in group])
                    ),
                    "mean_recovery_delay": float(
                        np.mean(
                            [
                                numeric(row, "recovery_delay", nonrecovered_delay)
                                for row in group
                            ]
                        )
                    ),
                    "mean_epochs_post_change": float(
                        np.mean(
                            [numeric(row, "mean_epochs_post_change") for row in group]
                        )
                    ),
                    "reset_events": int(
                        sum(numeric(row, "critic_reset_events") for row in group)
                    ),
                    "total_reset_seconds": float(
                        sum(numeric(row, "total_critic_reset_seconds") for row in group)
                    ),
                    "total_wall_clock_seconds": float(
                        sum(numeric(row, "total_wall_clock_seconds") for row in group)
                    ),
                }
            )
    return rows


def paired_contrasts(
    grouped: dict[tuple[str, str], list[dict[str, object]]],
    *,
    online_timesteps: int,
    change_step: int,
    bootstrap_samples: int,
) -> list[dict[str, object]]:
    nonrecovered_delay = online_timesteps - change_step
    output: list[dict[str, object]] = []
    for contrast_index, (left_method, right_method) in enumerate(
        [
            ("fixed", "decision"),
            ("decision", "decision_critic_reset"),
            ("fixed", "decision_critic_reset"),
        ]
    ):
        for scenario_index, scenario in enumerate(SCENARIOS):
            pairs = paired_rows(grouped, scenario, left_method, right_method)
            final_differences = np.asarray(
                [
                    numeric(left, "final_value") - numeric(right, "final_value")
                    for left, right in pairs
                ],
                dtype=np.float64,
            )
            relative_differences = np.asarray(
                [
                    (
                        numeric(left, "final_value")
                        - numeric(right, "final_value")
                    )
                    / max(abs(numeric(right, "final_value")), 1e-12)
                    for left, right in pairs
                ],
                dtype=np.float64,
            )
            minimum_differences = np.asarray(
                [
                    numeric(left, "post_change_min_value")
                    - numeric(right, "post_change_min_value")
                    for left, right in pairs
                ],
                dtype=np.float64,
            )
            delay_differences = np.asarray(
                [
                    numeric(left, "recovery_delay", nonrecovered_delay)
                    - numeric(right, "recovery_delay", nonrecovered_delay)
                    for left, right in pairs
                ],
                dtype=np.float64,
            )
            interval_seed = 20275200 + contrast_index * 100 + scenario_index
            final_low, final_high = bootstrap_mean_interval(
                final_differences,
                seed=interval_seed,
                samples=bootstrap_samples,
            )
            relative_low, relative_high = bootstrap_mean_interval(
                relative_differences,
                seed=interval_seed + 1,
                samples=bootstrap_samples,
            )
            minimum_low, minimum_high = bootstrap_mean_interval(
                minimum_differences,
                seed=interval_seed + 2,
                samples=bootstrap_samples,
            )
            delay_low, delay_high = bootstrap_mean_interval(
                delay_differences,
                seed=interval_seed + 3,
                samples=bootstrap_samples,
            )
            output.append(
                {
                    "left_method": left_method,
                    "right_method": right_method,
                    "scenario": scenario,
                    "paired_seeds": len(pairs),
                    "mean_final_difference": float(final_differences.mean()),
                    "final_difference_ci_low": final_low,
                    "final_difference_ci_high": final_high,
                    "mean_relative_difference": float(relative_differences.mean()),
                    "relative_difference_ci_low": relative_low,
                    "relative_difference_ci_high": relative_high,
                    "mean_post_change_min_difference": float(
                        minimum_differences.mean()
                    ),
                    "post_change_min_difference_ci_low": minimum_low,
                    "post_change_min_difference_ci_high": minimum_high,
                    "mean_recovery_delay_difference": float(delay_differences.mean()),
                    "recovery_delay_difference_ci_low": delay_low,
                    "recovery_delay_difference_ci_high": delay_high,
                }
            )
    return output


def evaluate_gate(
    method_summary: list[dict[str, object]],
) -> dict[str, object]:
    by_key = {
        (str(row["scenario"]), str(row["method"])): row for row in method_summary
    }
    improvements = {
        scenario: (
            numeric(by_key[(scenario, "decision_critic_reset")], "mean_final_value")
            - numeric(by_key[(scenario, "decision")], "mean_final_value")
        )
        / max(
            abs(numeric(by_key[(scenario, "decision")], "mean_final_value")),
            1e-12,
        )
        for scenario in SCENARIOS
    }
    eligible_change_scenarios = [
        scenario
        for scenario in CHANGE_SCENARIOS
        if improvements[scenario] >= 0.02
    ]
    secondary_improvements = {}
    for scenario in eligible_change_scenarios:
        reset = by_key[(scenario, "decision_critic_reset")]
        decision = by_key[(scenario, "decision")]
        secondary_improvements[scenario] = {
            "post_change_min_direction_improved": numeric(
                reset, "mean_post_change_min_value"
            )
            > numeric(decision, "mean_post_change_min_value"),
            "recovery_delay_direction_improved": numeric(
                reset, "mean_recovery_delay"
            )
            < numeric(decision, "mean_recovery_delay"),
        }
    secondary_pass = any(
        values["post_change_min_direction_improved"]
        or values["recovery_delay_direction_improved"]
        for values in secondary_improvements.values()
    )
    maximum_loss = max(
        max(0.0, -improvements[scenario])
        for scenario in SCENARIOS
        if scenario not in eligible_change_scenarios
    )
    reset_counts = {
        scenario: int(
            numeric(by_key[(scenario, "decision_critic_reset")], "reset_events")
        )
        for scenario in ["stable", "reward_shift"]
    }
    timing_logged = all(
        numeric(row, "total_reset_seconds") >= 0.0 for row in method_summary
    )
    checks = {
        "change_scenario_relative_gain_at_least_2pct": bool(
            eligible_change_scenarios
        ),
        "secondary_recovery_direction_improved": secondary_pass,
        "other_scenario_loss_at_most_2pct": maximum_loss <= 0.02,
        "stable_reward_reset_events_zero": all(
            count == 0 for count in reset_counts.values()
        ),
        "reset_time_logged": timing_logged,
    }
    return {
        "relative_final_value_change_vs_decision": improvements,
        "eligible_change_scenarios": eligible_change_scenarios,
        "secondary_improvements": secondary_improvements,
        "maximum_noneligible_relative_loss": maximum_loss,
        "stable_reward_reset_events": reset_counts,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
    }


def plot_results(
    method_summary: list[dict[str, object]],
    contrast_rows: list[dict[str, object]],
    output_path: Path,
) -> None:
    by_key = {
        (str(row["scenario"]), str(row["method"])): row for row in method_summary
    }
    x = np.arange(len(SCENARIOS))
    width = 0.26
    colors = {
        "fixed": "#6b7280",
        "decision": "#0f766e",
        "decision_critic_reset": "#b45309",
    }
    labels = {
        "fixed": "Fixed PPO",
        "decision": "Decision epoch-only",
        "decision_critic_reset": "Decision + critic reset",
    }
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for offset, method in zip([-width, 0.0, width], METHODS):
        axes[0].bar(
            x + offset,
            [numeric(by_key[(scenario, method)], "mean_final_value") for scenario in SCENARIOS],
            width,
            label=labels[method],
            color=colors[method],
        )
    axes[0].set_xticks(x, SCENARIOS, rotation=18, ha="right")
    axes[0].set_ylabel("Mean final exact policy value")
    axes[0].set_title("Development final value")
    axes[0].legend(frameon=False, fontsize=9)

    reset_contrasts = [
        row
        for row in contrast_rows
        if row["left_method"] == "decision"
        and row["right_method"] == "decision_critic_reset"
    ]
    means = np.asarray(
        [-numeric(row, "mean_relative_difference") * 100.0 for row in reset_contrasts]
    )
    lows = np.asarray(
        [
            -numeric(row, "relative_difference_ci_high") * 100.0
            for row in reset_contrasts
        ]
    )
    highs = np.asarray(
        [
            -numeric(row, "relative_difference_ci_low") * 100.0
            for row in reset_contrasts
        ]
    )
    axes[1].axhline(0.0, color="#374151", linewidth=1)
    axes[1].axhline(2.0, color="#b91c1c", linewidth=1, linestyle="--", label="+2% gate")
    axes[1].errorbar(
        x,
        means,
        yerr=[means - lows, highs - means],
        fmt="o",
        capsize=4,
        color="#b45309",
        label="Critic reset - epoch-only",
    )
    axes[1].set_xticks(x, SCENARIOS, rotation=18, ha="right")
    axes[1].set_ylabel("Paired relative value difference (%)")
    axes[1].set_title("Critic-reset effect with seed bootstrap 95% CI")
    axes[1].legend(frameon=False, fontsize=9)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("cannot write empty rows")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=Path,
        default=Path("results/critic_reset_dev_v1/pilot_runs.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/critic_reset_dev_v1/analysis"),
    )
    parser.add_argument("--online-timesteps", type=int, default=60_000)
    parser.add_argument("--change-step", type=int, default=20_000)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_runs(args.runs)
    expected = len(SCENARIOS) * len(METHODS) * 5
    if len(rows) != expected:
        raise ValueError(f"expected {expected} development runs, found {len(rows)}")
    grouped = group_runs(rows)
    method_summary = summarize_methods(
        grouped,
        online_timesteps=args.online_timesteps,
        change_step=args.change_step,
    )
    contrast_rows = paired_contrasts(
        grouped,
        online_timesteps=args.online_timesteps,
        change_step=args.change_step,
        bootstrap_samples=args.bootstrap_samples,
    )
    gate = evaluate_gate(method_summary)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "method_summary.csv", method_summary)
    write_csv(output_dir / "paired_contrasts.csv", contrast_rows)
    with (output_dir / "gate_evaluation.json").open("w", encoding="utf-8") as file:
        json.dump(gate, file, ensure_ascii=False, indent=2)
    plot_results(
        method_summary,
        contrast_rows,
        output_dir / "critic_reset_development.png",
    )
    print(json.dumps(gate, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
