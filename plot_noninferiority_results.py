"""Plot the preregistered decision-vs-fixed noninferiority experiment."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis",
        type=Path,
        default=Path(
            "results/noninferiority_confirm_v1/analysis/decision_vs_fixed.csv"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/noninferiority_confirm_v1/analysis/"
            "noninferiority_confirmation.png"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.analysis.open("r", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    labels = [str(row["scenario"]).replace("_", " ") for row in rows]
    value_lower = np.asarray(
        [float(row["relative_final_difference_ci_lower"]) for row in rows]
    )
    value_upper = np.asarray(
        [float(row["relative_final_difference_ci_upper"]) for row in rows]
    )
    value_mean = np.asarray(
        [float(row["relative_final_difference_mean"]) for row in rows]
    )
    epoch_lower = np.asarray(
        [float(row["relative_epoch_difference_ci_lower"]) for row in rows]
    )
    epoch_upper = np.asarray(
        [float(row["relative_epoch_difference_ci_upper"]) for row in rows]
    )
    epoch_relative_mean = np.asarray(
        [float(row["relative_epoch_difference_mean"]) for row in rows]
    )

    positions = np.arange(len(rows))
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].axvline(-0.02, color="#a33a2b", linestyle="--", label="-2% margin")
    axes[0].errorbar(
        value_mean,
        positions,
        xerr=np.vstack([value_mean - value_lower, value_upper - value_mean]),
        fmt="o",
        color="#1f5f99",
        capsize=4,
    )
    axes[0].axvline(0.0, color="black", linewidth=0.8)
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels(labels)
    axes[0].set_xlabel("Relative final-value difference")
    axes[0].set_title("Policy-value noninferiority")
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].errorbar(
        epoch_relative_mean,
        positions,
        xerr=np.vstack(
            [
                epoch_relative_mean - epoch_lower,
                epoch_upper - epoch_relative_mean,
            ]
        ),
        fmt="o",
        color="#2f7d54",
        capsize=4,
    )
    axes[1].axvline(-0.20, color="#a33a2b", linestyle="--", label="-20% target")
    axes[1].axvline(0.0, color="black", linewidth=0.8)
    axes[1].set_yticks(positions)
    axes[1].set_yticklabels(labels)
    axes[1].set_xlabel("Relative change in mean PPO epochs")
    axes[1].set_title("Update-cost reduction")
    axes[1].legend(frameon=False, loc="lower right")
    axes[1].grid(axis="x", alpha=0.25)

    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=240)
    plt.close(figure)
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
