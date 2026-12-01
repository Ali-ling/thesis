"""Replay decision-monitor logs through a calibrated sequential CUSUM."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from sequential_decision_cusum import (
    DecisionCusum,
    DecisionCusumConfig,
    calibrate_threshold,
)


SCENARIOS = (
    "stable",
    "reward_shift",
    "transition_shift",
    "global_flip",
    "local_flip",
    "gradual_flip",
)
NULL_SCENARIOS = {"stable", "reward_shift", "transition_shift", "local_flip"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        nargs="+",
        type=Path,
        default=[Path("results/formal_v3")],
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/decision_cusum_dev"),
    )
    parser.add_argument("--allowance", type=float, default=0.09)
    parser.add_argument(
        "--score",
        choices=["impact", "ci_lower"],
        default="ci_lower",
    )
    parser.add_argument("--target-arl0", type=float, default=200.0)
    parser.add_argument("--change-step", type=int, default=2_000)
    parser.add_argument("--calibration-trials", type=int, default=5_000)
    parser.add_argument("--calibration-length", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20272601)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Use a frozen threshold instead of recalibrating.",
    )
    return parser.parse_args()


def read_log(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def impact_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        row
        for row in rows
        if int(row["detection_ran"]) == 1 and row["impact"] not in {"", None}
    ]


def trigger_indices(
    rows: list[dict[str, str]],
    config: DecisionCusumConfig,
    score_column: str,
) -> list[int]:
    monitor = DecisionCusum(config)
    return [
        index
        for index, row in enumerate(rows)
        if monitor.update(float(row[score_column]))
    ]


def main() -> None:
    args = parse_args()
    paths = sorted(
        {
            path
            for root in args.root
            for pattern in (
                "seed_*/seed_*_decision.csv",
                "seed_*_decision.csv",
            )
            for path in root.glob(pattern)
        }
    )
    if not paths:
        raise FileNotFoundError("no decision logs found")
    logs = [(path, impact_rows(read_log(path))) for path in paths]
    stable_sequences = [
        [float(row[args.score]) for row in rows]
        for path, rows in logs
        if "_stable_decision.csv" in path.name
    ]
    if args.threshold is None:
        calibration = calibrate_threshold(
            stable_sequences,
            allowance=args.allowance,
            target_arl0=args.target_arl0,
            threshold_grid=np.linspace(0.03, 1.50, 100),
            random_seed=args.seed,
            calibration_trials=args.calibration_trials,
            sequence_length=args.calibration_length,
        )
    else:
        calibration = {
            "allowance": float(args.allowance),
            "threshold": float(args.threshold),
            "estimated_arl0": "",
            "target_arl0": float(args.target_arl0),
            "null_sequences": len(stable_sequences),
            "calibration_trials": 0,
            "sequence_length": 0,
            "frozen": True,
        }
    config = DecisionCusumConfig(
        allowance=args.allowance,
        threshold=float(calibration["threshold"]),
        reset_after_trigger=True,
    )

    detail_rows: list[dict[str, object]] = []
    for path, rows in logs:
        parts = path.stem.split("_")
        seed = int(parts[1])
        scenario = next(value for value in SCENARIOS if f"_{value}_" in path.stem)
        high_indices = [
            index
            for index, row in enumerate(rows)
            if row["evidence_level"] == "high"
        ]
        cusum_indices = trigger_indices(rows, config, args.score)
        high_post_indices = [
            index
            for index in high_indices
            if int(rows[index]["timesteps"]) >= args.change_step
        ]
        cusum_post_indices = [
            index
            for index in cusum_indices
            if int(rows[index]["timesteps"]) >= args.change_step
        ]
        true_change_scenario = scenario in {"global_flip", "gradual_flip"}
        selected_high_index = (
            high_post_indices[0]
            if true_change_scenario and high_post_indices
            else high_indices[0]
            if high_indices
            else None
        )
        selected_cusum_index = (
            cusum_post_indices[0]
            if true_change_scenario and cusum_post_indices
            else cusum_indices[0]
            if cusum_indices
            else None
        )
        high_step = (
            int(rows[selected_high_index]["timesteps"])
            if selected_high_index is not None
            else None
        )
        cusum_step = (
            int(rows[selected_cusum_index]["timesteps"])
            if selected_cusum_index is not None
            else None
        )
        detail_rows.append(
            {
                "seed": seed,
                "scenario": scenario,
                "detections": len(rows),
                "single_window_triggered": int(selected_high_index is not None),
                "single_window_step": high_step if high_step is not None else "",
                "single_window_delay": high_step - args.change_step
                if high_step is not None and high_step >= args.change_step
                else "",
                "single_window_pre_change_alarm": int(
                    any(
                        int(rows[index]["timesteps"]) < args.change_step
                        for index in high_indices
                    )
                ),
                "cusum_triggered": int(selected_cusum_index is not None),
                "cusum_step": cusum_step if cusum_step is not None else "",
                "cusum_delay": cusum_step - args.change_step
                if cusum_step is not None and cusum_step >= args.change_step
                else "",
                "pre_change_cusum_alarm": int(
                    any(
                        int(rows[index]["timesteps"]) < args.change_step
                        for index in cusum_indices
                    )
                ),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = args.output_dir / "runs.csv"
    with detail_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(detail_rows[0]))
        writer.writeheader()
        writer.writerows(detail_rows)
    summary_rows = []
    for scenario in SCENARIOS:
        group = [row for row in detail_rows if row["scenario"] == scenario]
        summary_rows.append(
            {
                "scenario": scenario,
                "runs": len(group),
                "single_window_trigger_rate": float(
                    np.mean([row["single_window_triggered"] for row in group])
                ),
                "single_window_pre_change_alarm_rate": float(
                    np.mean(
                        [row["single_window_pre_change_alarm"] for row in group]
                    )
                ),
                "cusum_trigger_rate": float(
                    np.mean([row["cusum_triggered"] for row in group])
                ),
                "cusum_pre_change_alarm_rate": float(
                    np.mean([row["pre_change_cusum_alarm"] for row in group])
                ),
                "single_window_mean_delay": float(
                    np.mean(
                        [
                            float(row["single_window_delay"])
                            for row in group
                            if row["single_window_delay"] != ""
                        ]
                    )
                )
                if any(row["single_window_delay"] != "" for row in group)
                else "",
                "cusum_mean_delay": float(
                    np.mean(
                        [
                            float(row["cusum_delay"])
                            for row in group
                            if row["cusum_delay"] != ""
                        ]
                    )
                )
                if any(row["cusum_delay"] != "" for row in group)
                else "",
            }
        )
    summary_path = args.output_dir / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    (args.output_dir / "calibration.json").write_text(
        json.dumps(calibration, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(calibration, ensure_ascii=False, indent=2))
    for row in summary_rows:
        print(
            f"{row['scenario']:>16} "
            f"single={row['single_window_trigger_rate']:.2f} "
            f"cusum={row['cusum_trigger_rate']:.2f} "
            f"pre_alarm={row['cusum_pre_change_alarm_rate']:.2f}"
        )
    print(f"detail={detail_path}")


if __name__ == "__main__":
    main()
