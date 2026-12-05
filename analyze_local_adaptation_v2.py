"""Analyze the independent state-level localized adaptation experiment."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analyze_local_adaptation import (
    bootstrap_mean_interval,
    group_runs,
    numeric,
    paired_rows,
    read_runs,
)


METHODS = ["fixed", "decision", "decision_local_state", "random_local_state"]
SCENARIOS = ["stable", "reward_shift", "local_flip", "global_flip", "gradual_flip"]
NON_TARGET_CHANGE_SCENARIOS = ["global_flip", "gradual_flip"]


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_methods(
    grouped: dict[tuple[str, str], list[dict[str, object]]],
    *,
    online_timesteps: int,
    change_step: int,
) -> list[dict[str, object]]:
    defaults = online_timesteps - change_step
    output = []
    for scenario in SCENARIOS:
        for method in METHODS:
            rows = grouped[(scenario, method)]
            output.append(
                {
                    "scenario": scenario,
                    "method": method,
                    "runs": len(rows),
                    "mean_final_value": float(
                        np.mean([numeric(row, "final_value") for row in rows])
                    ),
                    "mean_post_change_min_value": float(
                        np.mean(
                            [numeric(row, "post_change_min_value") for row in rows]
                        )
                    ),
                    "mean_recovery_delay": float(
                        np.mean(
                            [numeric(row, "recovery_delay", defaults) for row in rows]
                        )
                    ),
                    "mean_epochs_post_change": float(
                        np.mean(
                            [numeric(row, "mean_epochs_post_change") for row in rows]
                        )
                    ),
                    "local_target_updates": float(
                        np.mean(
                            [numeric(row, "local_target_updates") for row in rows]
                        )
                    ),
                    "mean_unchanged_policy_kl": float(
                        np.mean(
                            [numeric(row, "mean_unchanged_policy_kl") for row in rows]
                        )
                    ),
                }
            )
    return output


def paired_contrasts(
    grouped: dict[tuple[str, str], list[dict[str, object]]],
    *,
    online_timesteps: int,
    change_step: int,
    bootstrap_samples: int,
) -> list[dict[str, object]]:
    defaults = online_timesteps - change_step
    output = []
    comparisons = [
        ("decision_local_state", "random_local_state"),
        ("decision_local_state", "fixed"),
        ("decision_local_state", "decision"),
    ]
    for pair_index, (left_method, right_method) in enumerate(comparisons):
        for scenario_index, scenario in enumerate(SCENARIOS):
            observations = paired_rows(
                grouped,
                scenario,
                left_method,
                right_method,
            )
            final_difference = np.asarray(
                [
                    numeric(left, "final_value") - numeric(right, "final_value")
                    for left, right in observations
                ],
                dtype=np.float64,
            )
            relative_difference = np.asarray(
                [
                    (numeric(left, "final_value") - numeric(right, "final_value"))
                    / max(abs(numeric(right, "final_value")), 1e-12)
                    for left, right in observations
                ],
                dtype=np.float64,
            )
            recovery_difference = np.asarray(
                [
                    numeric(left, "recovery_delay", defaults)
                    - numeric(right, "recovery_delay", defaults)
                    for left, right in observations
                ],
                dtype=np.float64,
            )
            seed = 20277300 + pair_index * 100 + scenario_index
            final_low, final_high = bootstrap_mean_interval(
                final_difference,
                seed=seed,
                samples=bootstrap_samples,
            )
            relative_low, relative_high = bootstrap_mean_interval(
                relative_difference,
                seed=seed + 1,
                samples=bootstrap_samples,
            )
            recovery_low, recovery_high = bootstrap_mean_interval(
                recovery_difference,
                seed=seed + 2,
                samples=bootstrap_samples,
            )
            output.append(
                {
                    "left_method": left_method,
                    "right_method": right_method,
                    "scenario": scenario,
                    "paired_seeds": len(observations),
                    "mean_final_difference": float(final_difference.mean()),
                    "final_difference_ci_low": final_low,
                    "final_difference_ci_high": final_high,
                    "mean_relative_difference": float(relative_difference.mean()),
                    "relative_difference_ci_low": relative_low,
                    "relative_difference_ci_high": relative_high,
                    "mean_recovery_delay_difference": float(
                        recovery_difference.mean()
                    ),
                    "recovery_delay_difference_ci_low": recovery_low,
                    "recovery_delay_difference_ci_high": recovery_high,
                }
            )
    return output


def evaluate_gate(summary: list[dict[str, object]]) -> dict[str, object]:
    by_key = {
        (str(row["scenario"]), str(row["method"])): row for row in summary
    }
    local = by_key[("local_flip", "decision_local_state")]
    random = by_key[("local_flip", "random_local_state")]
    fixed = by_key[("local_flip", "fixed")]
    relative_gain_vs_random = (
        numeric(local, "mean_final_value") - numeric(random, "mean_final_value")
    ) / max(abs(numeric(random, "mean_final_value")), 1e-12)
    recovery_reduction_vs_random = (
        numeric(random, "mean_recovery_delay")
        - numeric(local, "mean_recovery_delay")
    ) / max(abs(numeric(random, "mean_recovery_delay")), 1e-12)
    fixed_relative_gain = (
        numeric(local, "mean_final_value") - numeric(fixed, "mean_final_value")
    ) / max(abs(numeric(fixed, "mean_final_value")), 1e-12)
    stability_losses = {
        scenario: (
            numeric(by_key[(scenario, "fixed")], "mean_final_value")
            - numeric(by_key[(scenario, "decision_local_state")], "mean_final_value")
        )
        / max(
            abs(numeric(by_key[(scenario, "fixed")], "mean_final_value")),
            1e-12,
        )
        for scenario in ["stable", "reward_shift"]
    }
    other_change_losses = {
        scenario: (
            numeric(by_key[(scenario, "fixed")], "mean_final_value")
            - numeric(by_key[(scenario, "decision_local_state")], "mean_final_value")
        )
        / max(
            abs(numeric(by_key[(scenario, "fixed")], "mean_final_value")),
            1e-12,
        )
        for scenario in NON_TARGET_CHANGE_SCENARIOS
    }
    anchor_controls = {
        scenario: {
            "local_kl": numeric(
                by_key[(scenario, "decision_local_state")],
                "mean_unchanged_policy_kl",
            ),
            "random_kl": numeric(
                by_key[(scenario, "random_local_state")],
                "mean_unchanged_policy_kl",
            ),
        }
        for scenario in SCENARIOS
    }
    local_epochs = [
        numeric(by_key[(scenario, "decision_local_state")], "mean_epochs_post_change")
        for scenario in SCENARIOS
    ]
    random_epochs = [
        numeric(by_key[(scenario, "random_local_state")], "mean_epochs_post_change")
        for scenario in SCENARIOS
    ]
    checks = {
        "localization_beats_random": bool(
            relative_gain_vs_random >= 0.02
            or recovery_reduction_vs_random >= 0.10
        ),
        "local_fixed_nonworse": fixed_relative_gain >= -0.02,
        "stable_reward_loss_at_most_2pct": max(stability_losses.values()) <= 0.02,
        "other_change_loss_at_most_2pct": max(other_change_losses.values()) <= 0.02,
        "equal_epoch_budget": bool(np.allclose(local_epochs, random_epochs)),
        "anchor_kl_not_higher_than_random": all(
            values["local_kl"] <= values["random_kl"] + 1e-12
            for values in anchor_controls.values()
        ),
    }
    return {
        "local_flip_relative_gain_vs_random": relative_gain_vs_random,
        "local_flip_recovery_reduction_vs_random": recovery_reduction_vs_random,
        "local_flip_relative_gain_vs_fixed": fixed_relative_gain,
        "stable_reward_relative_loss": stability_losses,
        "other_change_relative_loss": other_change_losses,
        "anchor_controls": anchor_controls,
        "epoch_controls": {"local": local_epochs, "random": random_epochs},
        "checks": checks,
        "all_checks_passed": all(checks.values()),
    }


def plot_results(
    summary: list[dict[str, object]],
    contrasts: list[dict[str, object]],
    output_path: Path,
) -> None:
    by_key = {
        (str(row["scenario"]), str(row["method"])): row for row in summary
    }
    x = np.arange(len(SCENARIOS))
    width = 0.2
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    colors = {
        "fixed": "#6b7280",
        "decision": "#0f766e",
        "decision_local_state": "#b45309",
        "random_local_state": "#7c3aed",
    }
    for offset, method in zip([-1.5, -0.5, 0.5, 1.5], METHODS):
        axes[0].bar(
            x + width * offset,
            [numeric(by_key[(scenario, method)], "mean_final_value") for scenario in SCENARIOS],
            width,
            color=colors[method],
            label=method,
        )
    axes[0].set_xticks(x, SCENARIOS, rotation=18, ha="right")
    axes[0].set_ylabel("Mean final exact policy value")
    axes[0].set_title("State-level localized adaptation")
    axes[0].legend(frameon=False, fontsize=8)

    local_random = [
        row
        for row in contrasts
        if row["left_method"] == "decision_local_state"
        and row["right_method"] == "random_local_state"
    ]
    means = np.asarray(
        [numeric(row, "mean_relative_difference") * 100 for row in local_random]
    )
    lows = np.asarray(
        [numeric(row, "relative_difference_ci_low") * 100 for row in local_random]
    )
    highs = np.asarray(
        [numeric(row, "relative_difference_ci_high") * 100 for row in local_random]
    )
    axes[1].axhline(0.0, color="#374151")
    axes[1].axhline(2.0, color="#b91c1c", linestyle="--", label="+2% gate")
    axes[1].errorbar(
        x,
        means,
        yerr=[means - lows, highs - means],
        fmt="o",
        capsize=4,
        color="#b45309",
        label="State local - random local",
    )
    axes[1].set_xticks(x, SCENARIOS, rotation=18, ha="right")
    axes[1].set_ylabel("Paired relative final value (%)")
    axes[1].set_title("Localization signal versus random control")
    axes[1].legend(frameon=False, fontsize=8)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=Path,
        default=Path("results/local_adaptation_dev_v2/pilot_runs.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/local_adaptation_dev_v2/analysis"),
    )
    parser.add_argument("--online-timesteps", type=int, default=16_000)
    parser.add_argument("--change-step", type=int, default=2_000)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_runs(args.runs)
    expected = len(METHODS) * len(SCENARIOS) * 5
    if len(rows) != expected:
        raise ValueError(f"expected {expected} runs, found {len(rows)}")
    grouped = group_runs(rows)
    summary = summarize_methods(
        grouped,
        online_timesteps=args.online_timesteps,
        change_step=args.change_step,
    )
    contrasts = paired_contrasts(
        grouped,
        online_timesteps=args.online_timesteps,
        change_step=args.change_step,
        bootstrap_samples=args.bootstrap_samples,
    )
    gate = evaluate_gate(summary)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "method_summary.csv", summary)
    write_csv(args.output_dir / "paired_contrasts.csv", contrasts)
    with (args.output_dir / "gate_evaluation.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(gate, file, ensure_ascii=False, indent=2)
    plot_results(
        summary,
        contrasts,
        args.output_dir / "local_adaptation_v2_development.png",
    )
    print(json.dumps(gate, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
