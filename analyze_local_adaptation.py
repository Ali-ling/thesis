"""Analyze the preregistered decision-localized adaptation experiment."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np


METHODS = [
    "fixed",
    "decision",
    "decision_local_weight",
    "random_local_weight",
]
SCENARIOS = ["stable", "reward_shift", "local_flip", "global_flip", "gradual_flip"]
CHANGE_SCENARIOS = ["local_flip", "global_flip", "gradual_flip"]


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
    samples: int,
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
        raise ValueError(f"no paired seeds for {scenario}: {left_method}/{right_method}")
    return [(left[seed], right[seed]) for seed in common]


def summarize_methods(
    grouped: dict[tuple[str, str], list[dict[str, object]]],
    *,
    online_timesteps: int,
    change_step: int,
) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    nonrecovered_delay = online_timesteps - change_step
    for scenario in SCENARIOS:
        for method in METHODS:
            group = grouped[(scenario, method)]
            summaries.append(
                {
                    "scenario": scenario,
                    "method": method,
                    "runs": len(group),
                    "mean_final_value": float(
                        np.mean([numeric(row, "final_value") for row in group])
                    ),
                    "mean_post_change_min_value": float(
                        np.mean(
                            [numeric(row, "post_change_min_value") for row in group]
                        )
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
                    "local_target_updates": float(
                        np.mean(
                            [numeric(row, "local_target_updates") for row in group]
                        )
                    ),
                    "mean_unchanged_policy_kl": float(
                        np.mean(
                            [
                                numeric(row, "mean_unchanged_policy_kl")
                                for row in group
                            ]
                        )
                    ),
                }
            )
    return summaries


def paired_contrasts(
    grouped: dict[tuple[str, str], list[dict[str, object]]],
    *,
    online_timesteps: int,
    change_step: int,
    bootstrap_samples: int,
) -> list[dict[str, object]]:
    nonrecovered_delay = online_timesteps - change_step
    contrasts: list[dict[str, object]] = []
    pairs = [
        ("decision_local_weight", "random_local_weight"),
        ("decision_local_weight", "fixed"),
        ("decision_local_weight", "decision"),
    ]
    for pair_index, (left_method, right_method) in enumerate(pairs):
        for scenario_index, scenario in enumerate(SCENARIOS):
            observations = paired_rows(grouped, scenario, left_method, right_method)
            final_differences = np.asarray(
                [
                    numeric(left, "final_value") - numeric(right, "final_value")
                    for left, right in observations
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
                    for left, right in observations
                ],
                dtype=np.float64,
            )
            recovery_differences = np.asarray(
                [
                    numeric(left, "recovery_delay", nonrecovered_delay)
                    - numeric(right, "recovery_delay", nonrecovered_delay)
                    for left, right in observations
                ],
                dtype=np.float64,
            )
            seed = 20276300 + pair_index * 100 + scenario_index
            final_low, final_high = bootstrap_mean_interval(
                final_differences,
                seed=seed,
                samples=bootstrap_samples,
            )
            relative_low, relative_high = bootstrap_mean_interval(
                relative_differences,
                seed=seed + 1,
                samples=bootstrap_samples,
            )
            recovery_low, recovery_high = bootstrap_mean_interval(
                recovery_differences,
                seed=seed + 2,
                samples=bootstrap_samples,
            )
            contrasts.append(
                {
                    "left_method": left_method,
                    "right_method": right_method,
                    "scenario": scenario,
                    "paired_seeds": len(observations),
                    "mean_final_difference": float(final_differences.mean()),
                    "final_difference_ci_low": final_low,
                    "final_difference_ci_high": final_high,
                    "mean_relative_difference": float(relative_differences.mean()),
                    "relative_difference_ci_low": relative_low,
                    "relative_difference_ci_high": relative_high,
                    "mean_recovery_delay_difference": float(
                        recovery_differences.mean()
                    ),
                    "recovery_delay_difference_ci_low": recovery_low,
                    "recovery_delay_difference_ci_high": recovery_high,
                }
            )
    return contrasts


def evaluate_gate(
    method_summary: list[dict[str, object]],
) -> dict[str, object]:
    by_key = {
        (str(row["scenario"]), str(row["method"])): row for row in method_summary
    }
    candidate_evidence: dict[str, dict[str, float | bool]] = {}
    passing_change_scenarios: list[str] = []
    for scenario in CHANGE_SCENARIOS:
        local = by_key[(scenario, "decision_local_weight")]
        random = by_key[(scenario, "random_local_weight")]
        fixed = by_key[(scenario, "fixed")]
        relative_gain = (
            numeric(local, "mean_final_value") - numeric(random, "mean_final_value")
        ) / max(abs(numeric(random, "mean_final_value")), 1e-12)
        recovery_reduction = (
            numeric(random, "mean_recovery_delay")
            - numeric(local, "mean_recovery_delay")
        ) / max(abs(numeric(random, "mean_recovery_delay")), 1e-12)
        fixed_relative_gain = (
            numeric(local, "mean_final_value") - numeric(fixed, "mean_final_value")
        ) / max(abs(numeric(fixed, "mean_final_value")), 1e-12)
        beats_random = relative_gain >= 0.02 or recovery_reduction >= 0.10
        fixed_nonworse = fixed_relative_gain >= -0.02
        candidate_evidence[scenario] = {
            "relative_final_gain_vs_random": relative_gain,
            "recovery_reduction_vs_random": recovery_reduction,
            "relative_final_gain_vs_fixed": fixed_relative_gain,
            "beats_random": beats_random,
            "fixed_nonworse": fixed_nonworse,
        }
        if beats_random and fixed_nonworse:
            passing_change_scenarios.append(scenario)
    stability_losses = {
        scenario: (
            numeric(by_key[(scenario, "fixed")], "mean_final_value")
            - numeric(
                by_key[(scenario, "decision_local_weight")],
                "mean_final_value",
            )
        )
        / max(
            abs(numeric(by_key[(scenario, "fixed")], "mean_final_value")),
            1e-12,
        )
        for scenario in ["stable", "reward_shift"]
    }
    anchor_controls = {
        scenario: {
            "local_kl": numeric(
                by_key[(scenario, "decision_local_weight")],
                "mean_unchanged_policy_kl",
            ),
            "random_kl": numeric(
                by_key[(scenario, "random_local_weight")],
                "mean_unchanged_policy_kl",
            ),
        }
        for scenario in SCENARIOS
    }
    anchor_pass = all(
        values["local_kl"] <= values["random_kl"] + 1e-12
        for values in anchor_controls.values()
    )
    local_epochs = np.asarray(
        [
            numeric(by_key[(scenario, "decision_local_weight")], "mean_epochs_post_change")
            for scenario in SCENARIOS
        ]
    )
    random_epochs = np.asarray(
        [
            numeric(by_key[(scenario, "random_local_weight")], "mean_epochs_post_change")
            for scenario in SCENARIOS
        ]
    )
    checks = {
        "at_least_one_change_scenario_passes": bool(passing_change_scenarios),
        "stable_reward_loss_at_most_2pct": max(stability_losses.values()) <= 0.02,
        "anchor_kl_not_higher_than_random": anchor_pass,
        "local_random_equal_epoch_budget": bool(
            np.allclose(local_epochs, random_epochs)
        ),
    }
    return {
        "candidate_evidence": candidate_evidence,
        "passing_change_scenarios": passing_change_scenarios,
        "stable_reward_relative_loss": stability_losses,
        "anchor_controls": anchor_controls,
        "epoch_controls": {
            "local": local_epochs.tolist(),
            "random": random_epochs.tolist(),
        },
        "checks": checks,
        "all_checks_passed": all(checks.values()),
    }


def plot_results(
    method_summary: list[dict[str, object]],
    contrasts: list[dict[str, object]],
    output_path: Path,
) -> None:
    by_key = {
        (str(row["scenario"]), str(row["method"])): row for row in method_summary
    }
    x = np.arange(len(SCENARIOS))
    width = 0.2
    colors = {
        "fixed": "#6b7280",
        "decision": "#0f766e",
        "decision_local_weight": "#b45309",
        "random_local_weight": "#7c3aed",
    }
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.5))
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
    axes[0].set_title("Decision-localized adaptation")
    axes[0].legend(frameon=False, fontsize=8)

    local_random = [
        row
        for row in contrasts
        if row["left_method"] == "decision_local_weight"
        and row["right_method"] == "random_local_weight"
    ]
    means = np.asarray(
        [numeric(row, "mean_relative_difference") * 100.0 for row in local_random]
    )
    lows = np.asarray(
        [numeric(row, "relative_difference_ci_low") * 100.0 for row in local_random]
    )
    highs = np.asarray(
        [numeric(row, "relative_difference_ci_high") * 100.0 for row in local_random]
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
        label="Decision local - random local",
    )
    axes[1].set_xticks(x, SCENARIOS, rotation=18, ha="right")
    axes[1].set_ylabel("Paired relative final value (%)")
    axes[1].set_title("Localization signal versus random targeting")
    axes[1].legend(frameon=False, fontsize=8)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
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
        default=Path("results/local_adaptation_dev_v1/pilot_runs.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/local_adaptation_dev_v1/analysis"),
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
        raise ValueError(f"expected {expected} development runs, found {len(rows)}")
    grouped = group_runs(rows)
    summaries = summarize_methods(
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
    gate = evaluate_gate(summaries)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "method_summary.csv", summaries)
    write_csv(args.output_dir / "paired_contrasts.csv", contrasts)
    with (args.output_dir / "gate_evaluation.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(gate, file, ensure_ascii=False, indent=2)
    plot_results(
        summaries,
        contrasts,
        args.output_dir / "local_adaptation_development.png",
    )
    print(json.dumps(gate, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
