"""Plot the independent KuaiRand real-data and semi-synthetic results."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--real",
        type=Path,
        default=Path(
            "results/kuairand_top1_block1/daily_long_view_windows.csv"
        ),
    )
    parser.add_argument(
        "--semi",
        type=Path,
        default=Path(
            "results/kuairand_semisynthetic_top1_block1/"
            "semi_synthetic_aggregate.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/kuairand_summary_figures"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.real.open("r", newline="", encoding="utf-8-sig") as file:
        real_rows = list(csv.DictReader(file))
    semi = json.loads(args.semi.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    transitions = np.asarray(
        [int(row["transition"]) for row in real_rows],
        dtype=int,
    )
    impacts = np.asarray(
        [float(row["topk_impact"]) for row in real_rows],
        dtype=float,
    )
    lower = np.asarray([float(row["ci_lower"]) for row in real_rows], dtype=float)
    upper = np.asarray([float(row["ci_upper"]) for row in real_rows], dtype=float)
    dates = [
        datetime.fromisoformat(row["window_start"]).strftime("%m-%d")
        for row in real_rows
    ]

    figure, axis = plt.subplots(figsize=(9, 4.5))
    axis.plot(transitions, impacts, color="#1f5f99", marker="o", markersize=3)
    axis.fill_between(
        transitions,
        lower,
        upper,
        color="#8db8dc",
        alpha=0.35,
        label="95% block-bootstrap interval",
    )
    axis.axhline(0.15, color="#a33a2b", linestyle="--", linewidth=1)
    axis.set_xlabel("Adjacent 24-hour window transition")
    axis.set_ylabel("Occupancy-weighted Top-1 impact")
    axis.set_ylim(0.0, max(0.45, float(upper.max()) * 1.05))
    tick_positions = transitions[::4]
    axis.set_xticks(tick_positions)
    axis.set_xticklabels([dates[index - 1] for index in tick_positions])
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    figure.tight_layout()
    real_path = args.output_dir / "kuairand_real_top1_impact.png"
    figure.savefig(real_path, dpi=220)
    plt.close(figure)

    scenarios = list(semi["scenarios"])
    short_names = {
        "stable": "stable",
        "global_reward_shift": "reward shift",
        "high_exposure_local": "high local",
        "low_exposure_local": "low local",
        "global_flip": "global flip",
        "gradual_flip": "gradual",
    }
    recalls = [
        float(semi["scenarios"][scenario]["recall"]) for scenario in scenarios
    ]
    false_rates = [
        float(semi["scenarios"][scenario]["false_high_rate"])
        for scenario in scenarios
    ]
    positions = np.arange(len(scenarios))
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].bar(
        positions,
        recalls,
        color=["#8a8a8a", "#8a8a8a", "#2f7d54", "#ad5f2d", "#1f5f99", "#ad5f2d"],
    )
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("High-impact recall")
    axes[0].set_title("Known-change recall")
    axes[1].bar(positions, false_rates, color="#6b7f91")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_ylabel("High-impact false-positive rate")
    axes[1].set_title("False-positive control")
    for axis in axes:
        axis.set_xticks(positions)
        axis.set_xticklabels(
            [short_names[scenario] for scenario in scenarios],
            rotation=30,
            ha="right",
        )
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    semi_path = args.output_dir / "kuairand_semisynthetic_top1.png"
    figure.savefig(semi_path, dpi=220)
    plt.close(figure)
    print(f"real={real_path}")
    print(f"semisynthetic={semi_path}")


if __name__ == "__main__":
    main()
