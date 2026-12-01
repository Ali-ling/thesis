"""Compare support and ranking margins between KuaiRand development blocks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--block0-data",
        type=Path,
        default=Path("data/kuairand/application_v2/aggregated.npz"),
    )
    parser.add_argument(
        "--block0-metadata",
        type=Path,
        default=Path("data/kuairand/application_v2/metadata.json"),
    )
    parser.add_argument(
        "--block1-data",
        type=Path,
        default=Path("data/kuairand/application_v2_block1/aggregated.npz"),
    )
    parser.add_argument(
        "--block1-metadata",
        type=Path,
        default=Path("data/kuairand/application_v2_block1/metadata.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/kuairand_block_diagnostics.json"),
    )
    parser.add_argument("--window-hours", type=int, default=24)
    parser.add_argument("--ranking-margin", type=float, default=0.005)
    return parser.parse_args()


def load_windows(data_path: Path, metadata_path: Path, window_hours: int):
    data = np.load(data_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    blocks_per_window = window_hours * 60 // int(metadata["block_minutes"])
    first_full = blocks_per_window
    window_count = (data["counts"].shape[0] - first_full) // blocks_per_window
    counts = data["counts"][
        first_full : first_full + window_count * blocks_per_window
    ].reshape(
        window_count,
        blocks_per_window,
        data["counts"].shape[1],
        data["counts"].shape[2],
    ).sum(axis=1)
    successes = data["long_views"][
        first_full : first_full + window_count * blocks_per_window
    ].reshape(
        window_count,
        blocks_per_window,
        data["long_views"].shape[1],
        data["long_views"].shape[2],
    ).sum(axis=1)
    return counts, successes, metadata


def diagnose(
    counts: np.ndarray,
    successes: np.ndarray,
    metadata: dict[str, object],
    ranking_margin: float,
) -> dict[str, object]:
    total_counts = counts.sum(axis=0)
    total_successes = successes.sum(axis=0)
    action_counts = total_counts.sum(axis=0)
    action_successes = total_successes.sum(axis=0)
    action_prior = (action_successes + 1.0) / (action_counts + 2.0)
    context_rates = (
        total_successes + 50.0 * action_prior[None, :]
    ) / (total_counts + 50.0)
    window_rates = (successes + 50.0 * context_rates[None, :, :]) / (
        counts + 50.0
    )
    order = np.argsort(window_rates, axis=2)
    top_gap = (
        np.take_along_axis(window_rates, order[:, :, -1:], axis=2)
        - np.take_along_axis(window_rates, order[:, :, -2:-1], axis=2)
    )[:, :, 0]
    comparable = top_gap > ranking_margin
    occupancy = total_counts.sum(axis=1).astype(float)
    occupancy /= occupancy.sum()
    context_rows = []
    for context, name in enumerate(metadata["context_names"]):
        context_rows.append(
            {
                "context": context,
                "name": name,
                "occupancy": float(occupancy[context]),
                "mean_window_exposures": float(counts[:, context].sum(axis=1).mean()),
                "comparable_fraction": float(comparable[:, context].mean()),
                "median_top_gap": float(np.median(top_gap[:, context])),
                "p25_top_gap": float(np.quantile(top_gap[:, context], 0.25)),
                "top_actions": np.argmax(
                    np.mean(window_rates[:, context], axis=0)
                ).item(),
            }
        )
    return {
        "top_primary_tags": metadata["top_primary_tags"],
        "windows": counts.shape[0],
        "occupancy": occupancy.tolist(),
        "mean_comparable_mass": float(
            np.mean(comparable.astype(float) @ occupancy)
        ),
        "median_top_gap": float(np.median(top_gap)),
        "p25_top_gap": float(np.quantile(top_gap, 0.25)),
        "top_gap_quantiles": {
            str(q): float(np.quantile(top_gap, q))
            for q in (0.1, 0.25, 0.5, 0.75, 0.9)
        },
        "contexts": context_rows,
    }


def main() -> None:
    args = parse_args()
    block0 = load_windows(
        args.block0_data,
        args.block0_metadata,
        args.window_hours,
    )
    block1 = load_windows(
        args.block1_data,
        args.block1_metadata,
        args.window_hours,
    )
    output = {
        "ranking_margin": args.ranking_margin,
        "block0": diagnose(*block0, args.ranking_margin),
        "block1": diagnose(*block1, args.ranking_margin),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
