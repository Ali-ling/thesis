"""Create thesis-ready summaries for the formal matched PPO experiment."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from run_arena_experiments import write_csv


NUMERIC_FIELDS = [
    "pre_change_value",
    "post_change_min_value",
    "final_value",
    "final_minus_pre_change",
    "drop_from_pre_change",
    "trigger_latency",
    "recovery_delay",
    "trigger_events",
    "strong_updates",
    "hold_updates",
    "mean_epochs_post_change",
    "total_wall_clock_seconds",
    "total_rollout_seconds",
    "total_detection_seconds",
    "total_bootstrap_seconds",
    "total_ppo_update_seconds",
    "total_policy_evaluation_seconds",
]


def read_rows(path: Path) -> list[dict[str, object]]:
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def optional_float(value: object) -> float | None:
    if value in {"", None}:
        return None
    return float(value)


def group_summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault((str(row["scenario"]), str(row["method"])), []).append(row)

    output: list[dict[str, object]] = []
    for (scenario, method), group in sorted(groups.items()):
        summary: dict[str, object] = {
            "scenario": scenario,
            "method": method,
            "runs": len(group),
        }
        for field in NUMERIC_FIELDS:
            values = [
                value
                for row in group
                if (value := optional_float(row.get(field))) is not None
            ]
            summary[f"{field}_mean"] = float(np.mean(values)) if values else ""
            summary[f"{field}_std"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            ) if values else ""

        recovery_values = [
            value
            for row in group
            if (value := optional_float(row["recovery_timesteps"])) is not None
        ]
        summary["recovery_count"] = len(recovery_values)
        summary["recovery_rate"] = len(recovery_values) / len(group)
        summary["trigger_count"] = sum(
            optional_float(row["trigger_events"]) not in {None, 0.0}
            for row in group
        )
        summary["trigger_rate"] = summary["trigger_count"] / len(group)
        output.append(summary)
    return output


def paired_comparison(
    rows: list[dict[str, object]],
    *,
    scenario: str,
    left: str,
    right: str,
    samples: int = 10_000,
    seed: int = 20271101,
    noninferiority_margin: float = 0.02,
) -> dict[str, object]:
    left_rows = {
        int(row["seed"]): row
        for row in rows
        if row["scenario"] == scenario and row["method"] == left
    }
    right_rows = {
        int(row["seed"]): row
        for row in rows
        if row["scenario"] == scenario and row["method"] == right
    }
    seeds = sorted(set(left_rows) & set(right_rows))
    final_differences = np.asarray(
        [
            float(left_rows[item]["final_value"])
            - float(right_rows[item]["final_value"])
            for item in seeds
        ],
        dtype=np.float64,
    )
    right_final_values = np.asarray(
        [float(right_rows[item]["final_value"]) for item in seeds],
        dtype=np.float64,
    )
    relative_final_differences = np.divide(
        final_differences,
        np.abs(right_final_values),
        out=np.zeros_like(final_differences),
        where=np.abs(right_final_values) > 1e-12,
    )
    recovery_differences = np.asarray(
        [
            float(left_rows[item]["recovery_delay"])
            - float(right_rows[item]["recovery_delay"])
            for item in seeds
            if left_rows[item]["recovery_delay"] not in {"", None}
            and right_rows[item]["recovery_delay"] not in {"", None}
        ],
        dtype=np.float64,
    )
    epoch_differences = np.asarray(
        [
            float(left_rows[item]["mean_epochs_post_change"])
            - float(right_rows[item]["mean_epochs_post_change"])
            for item in seeds
        ],
        dtype=np.float64,
    )
    right_wall_clock = np.asarray(
        [
            float(right_rows[item].get("total_wall_clock_seconds", 0.0) or 0.0)
            for item in seeds
        ],
        dtype=np.float64,
    )
    wall_clock_differences = np.asarray(
        [
            float(left_rows[item].get("total_wall_clock_seconds", 0.0) or 0.0)
            - float(right_rows[item].get("total_wall_clock_seconds", 0.0) or 0.0)
            for item in seeds
        ],
        dtype=np.float64,
    )
    relative_wall_clock_differences = np.divide(
        wall_clock_differences,
        np.abs(right_wall_clock),
        out=np.zeros_like(wall_clock_differences),
        where=np.abs(right_wall_clock) > 1e-12,
    )
    rng = np.random.default_rng(seed)
    if final_differences.size:
        bootstrap_means = np.asarray(
            [
                np.mean(
                    rng.choice(
                        final_differences,
                        size=final_differences.size,
                        replace=True,
                    )
                )
                for _ in range(samples)
            ]
        )
        lower = float(np.quantile(bootstrap_means, 0.025))
        upper = float(np.quantile(bootstrap_means, 0.975))
        relative_bootstrap_means = np.asarray(
            [
                np.mean(
                    rng.choice(
                        relative_final_differences,
                        size=relative_final_differences.size,
                        replace=True,
                    )
                )
                for _ in range(samples)
            ]
        )
        relative_lower = float(np.quantile(relative_bootstrap_means, 0.025))
        relative_upper = float(np.quantile(relative_bootstrap_means, 0.975))
    else:
        lower = upper = float("nan")
        relative_lower = relative_upper = float("nan")
    epoch_lower = epoch_upper = float("nan")
    if epoch_differences.size:
        epoch_bootstrap_means = np.asarray(
            [
                np.mean(
                    rng.choice(
                        epoch_differences,
                        size=epoch_differences.size,
                        replace=True,
                    )
                )
                for _ in range(samples)
            ]
        )
        epoch_lower = float(np.quantile(epoch_bootstrap_means, 0.025))
        epoch_upper = float(np.quantile(epoch_bootstrap_means, 0.975))
        relative_epoch_differences = np.asarray(
            [
                float(left_rows[item]["mean_epochs_post_change"])
                / max(float(right_rows[item]["mean_epochs_post_change"]), 1e-12)
                - 1.0
                for item in seeds
            ],
            dtype=np.float64,
        )
        relative_epoch_bootstrap_means = np.asarray(
            [
                np.mean(
                    rng.choice(
                        relative_epoch_differences,
                        size=relative_epoch_differences.size,
                        replace=True,
                    )
                )
                for _ in range(samples)
            ]
        )
        relative_epoch_lower = float(
            np.quantile(relative_epoch_bootstrap_means, 0.025)
        )
        relative_epoch_upper = float(
            np.quantile(relative_epoch_bootstrap_means, 0.975)
        )
    else:
        relative_epoch_lower = relative_epoch_upper = float("nan")
        relative_epoch_differences = np.empty(0, dtype=np.float64)
    wall_clock_lower = wall_clock_upper = float("nan")
    relative_wall_clock_lower = relative_wall_clock_upper = float("nan")
    if wall_clock_differences.size:
        wall_clock_bootstrap_means = np.asarray(
            [
                np.mean(
                    rng.choice(
                        wall_clock_differences,
                        size=wall_clock_differences.size,
                        replace=True,
                    )
                )
                for _ in range(samples)
            ]
        )
        wall_clock_lower = float(np.quantile(wall_clock_bootstrap_means, 0.025))
        wall_clock_upper = float(np.quantile(wall_clock_bootstrap_means, 0.975))
        relative_wall_clock_bootstrap_means = np.asarray(
            [
                np.mean(
                    rng.choice(
                        relative_wall_clock_differences,
                        size=relative_wall_clock_differences.size,
                        replace=True,
                    )
                )
                for _ in range(samples)
            ]
        )
        relative_wall_clock_lower = float(
            np.quantile(relative_wall_clock_bootstrap_means, 0.025)
        )
        relative_wall_clock_upper = float(
            np.quantile(relative_wall_clock_bootstrap_means, 0.975)
        )
    return {
        "scenario": scenario,
        "comparison": f"{left}_minus_{right}",
        "paired_runs": len(seeds),
        "final_difference_mean": float(np.mean(final_differences))
        if final_differences.size
        else "",
        "final_difference_std": float(np.std(final_differences, ddof=1))
        if final_differences.size > 1
        else 0.0,
        "final_difference_ci_lower": lower,
        "final_difference_ci_upper": upper,
        "relative_final_difference_mean": float(
            np.mean(relative_final_differences)
        )
        if relative_final_differences.size
        else "",
        "relative_final_difference_ci_lower": relative_lower,
        "relative_final_difference_ci_upper": relative_upper,
        "noninferiority_margin": noninferiority_margin,
        "noninferior_at_margin": int(
            np.isfinite(relative_lower)
            and relative_lower >= -noninferiority_margin
        ),
        "paired_recovery_runs": int(recovery_differences.size),
        "recovery_delay_difference_mean": float(np.mean(recovery_differences))
        if recovery_differences.size
        else "",
        "mean_epochs_difference_mean": float(np.mean(epoch_differences))
        if epoch_differences.size
        else "",
        "mean_epochs_difference_ci_lower": epoch_lower,
        "mean_epochs_difference_ci_upper": epoch_upper,
        "relative_epoch_difference_ci_lower": relative_epoch_lower,
        "relative_epoch_difference_ci_upper": relative_epoch_upper,
        "relative_epoch_difference_mean": float(
            np.mean(relative_epoch_differences)
        )
        if relative_epoch_differences.size
        else "",
        "total_wall_clock_difference_mean": float(
            np.mean(wall_clock_differences)
        )
        if wall_clock_differences.size
        else "",
        "total_wall_clock_difference_ci_lower": wall_clock_lower,
        "total_wall_clock_difference_ci_upper": wall_clock_upper,
        "relative_wall_clock_difference_mean": float(
            np.mean(relative_wall_clock_differences)
        )
        if relative_wall_clock_differences.size
        else "",
        "relative_wall_clock_difference_ci_lower": relative_wall_clock_lower,
        "relative_wall_clock_difference_ci_upper": relative_wall_clock_upper,
        "total_detection_difference_mean": float(
            np.mean(
                [
                    float(left_rows[item].get("total_detection_seconds", 0.0) or 0.0)
                    - float(
                        right_rows[item].get("total_detection_seconds", 0.0)
                        or 0.0
                    )
                    for item in seeds
                ]
            )
        )
        if seeds
        else "",
        "total_bootstrap_difference_mean": float(
            np.mean(
                [
                    float(left_rows[item].get("total_bootstrap_seconds", 0.0) or 0.0)
                    - float(
                        right_rows[item].get("total_bootstrap_seconds", 0.0)
                        or 0.0
                    )
                    for item in seeds
                ]
            )
        )
        if seeds
        else "",
        "total_ppo_update_difference_mean": float(
            np.mean(
                [
                    float(left_rows[item].get("total_ppo_update_seconds", 0.0) or 0.0)
                    - float(
                        right_rows[item].get("total_ppo_update_seconds", 0.0)
                        or 0.0
                    )
                    for item in seeds
                ]
            )
        )
        if seeds
        else "",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize formal experiment results.")
    parser.add_argument(
        "--runs",
        type=Path,
        default=Path("results/formal_v3/pilot_runs.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/formal_v3/analysis"),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--noninferiority-margin", type=float, default=0.02)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_rows(args.runs)
    scenarios = sorted({str(row["scenario"]) for row in rows})
    comparison_specs = [
        ("decision", "fixed", "decision_vs_fixed.csv"),
        ("fixed_base", "fixed", "fixed_base_vs_fixed.csv"),
        ("budgeted", "fixed_base", "budgeted_vs_fixed_base.csv"),
        ("budgeted", "fixed", "budgeted_vs_fixed.csv"),
        ("budgeted", "decision", "budgeted_vs_decision.csv"),
        ("decision_hold", "fixed", "decision_hold_vs_fixed.csv"),
        ("decision_hold", "decision", "decision_hold_vs_decision.csv"),
        ("decision_hold_bounded", "fixed", "decision_hold_bounded_vs_fixed.csv"),
        (
            "decision_hold_bounded",
            "decision",
            "decision_hold_bounded_vs_decision.csv",
        ),
    ]
    available_methods = {str(row["method"]) for row in rows}
    comparison_outputs: list[Path] = []
    for left, right, filename in comparison_specs:
        if left not in available_methods or right not in available_methods:
            continue
        comparisons = [
            paired_comparison(
                rows,
                scenario=scenario,
                left=left,
                right=right,
                samples=args.bootstrap_samples,
                noninferiority_margin=args.noninferiority_margin,
            )
            for scenario in scenarios
        ]
        output_path = args.output_dir / filename
        write_csv(output_path, comparisons)
        comparison_outputs.append(output_path)
    summaries = group_summary(rows)
    write_csv(args.output_dir / "group_summary.csv", summaries)
    print("scenario method final_mean final_std recovery_rate trigger_rate strong_updates")
    for row in summaries:
        print(
            f"{row['scenario']:>16} {row['method']:>10} "
            f"{row['final_value_mean']:>10.3f} {row['final_value_std']:>9.3f} "
            f"{row['recovery_rate']:>13.2f} {row['trigger_rate']:>12.2f} "
            f"{row['strong_updates_mean']:>14.2f}"
        )
    print(f"\nsummary={args.output_dir / 'group_summary.csv'}")
    for path in comparison_outputs:
        print(f"paired={path}")


if __name__ == "__main__":
    main()
