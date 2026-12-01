"""Create a compact three-panel overview of the final thesis results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--finite-cusum",
        type=Path,
        default=Path("results/decision_cusum_confirm_v1/summary.csv"),
    )
    parser.add_argument(
        "--real-cusum",
        type=Path,
        default=Path(
            "results/kuairand_cusum_application_block2_confirm/"
            "evaluation_summary.csv"
        ),
    )
    parser.add_argument(
        "--pure-effect",
        type=Path,
        default=Path("results/kuairand_pure_intervention_effect/summary.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/thesis_summary_figures/results_overview.png"),
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def main() -> None:
    args = parse_args()
    finite = read_csv(args.finite_cusum)
    real = read_csv(args.real_cusum)
    pure = json.loads(args.pure_effect.read_text(encoding="utf-8"))

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.7))

    finite_labels = [row["scenario"].replace("_", " ") for row in finite]
    finite_values = [float(row["cusum_trigger_rate"]) for row in finite]
    positions = np.arange(len(finite_labels))
    axes[0].barh(positions, finite_values, color="#1f5f99")
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels(finite_labels)
    axes[0].set_xlim(0.0, 1.05)
    axes[0].set_xlabel("CUSUM trigger rate")
    axes[0].set_title("Finite-state confirmation")
    axes[0].grid(axis="x", alpha=0.25)

    selected = [
        row
        for row in real
        if row["localization_precision_mean"]
    ]
    real_labels = [row["scenario"].replace("_", " ") for row in selected]
    trigger = [float(row["cusum_trigger_rate"]) for row in selected]
    precision = [float(row["localization_precision_mean"]) for row in selected]
    recall = [float(row["localization_recall_mean"]) for row in selected]
    positions = np.arange(len(real_labels))
    width = 0.25
    axes[1].bar(positions - width, trigger, width, label="trigger")
    axes[1].bar(positions, precision, width, label="localization precision")
    axes[1].bar(positions + width, recall, width, label="localization recall")
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(real_labels, rotation=25, ha="right")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Real-exposure CUSUM")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    periods = ["full", "early", "late"]
    impacts = [float(pure[period]["impact"]) for period in periods]
    axes[2].bar(periods, impacts, color=["#2f7d54", "#4f9d69", "#77b68c"])
    axes[2].axhline(0.15, color="#a33a2b", linestyle="--", label="high threshold")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].set_ylabel("Occupancy-weighted intervention impact")
    axes[2].set_title("Official Pure random exposure")
    axes[2].legend(frameon=False)
    axes[2].grid(axis="y", alpha=0.25)

    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=240)
    plt.close(figure)
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
