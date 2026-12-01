"""Inspect per-context support in a KuaiRand application aggregate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/kuairand/application_v2/aggregated.npz"),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("data/kuairand/application_v2/metadata.json"),
    )
    parser.add_argument("--window-hours", type=int, default=24)
    parser.add_argument("--min-exposures", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = np.load(args.data)
    counts = data["counts"]
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    blocks_per_window = args.window_hours * 60 // int(metadata["block_minutes"])
    first_full = blocks_per_window
    window_count = (counts.shape[0] - first_full) // blocks_per_window
    counts = counts[first_full : first_full + window_count * blocks_per_window]
    counts = counts.reshape(
        window_count,
        blocks_per_window,
        counts.shape[1],
        counts.shape[2],
    ).sum(axis=1)
    support = counts >= args.min_exposures
    context_names = metadata["context_names"]
    action_names = [f"tag_{tag}" for tag in metadata["top_primary_tags"]]
    action_names.append("other")
    context_totals = counts.sum(axis=(0, 2))
    occupancy = context_totals / context_totals.sum()
    rows = []
    for context, name in enumerate(context_names):
        supported_per_window = support[:, context].sum(axis=1)
        rows.append(
            {
                "context": context,
                "context_name": name,
                "occupancy": float(occupancy[context]),
                "mean_window_exposures": float(counts[:, context].sum(axis=1).mean()),
                "min_window_exposures": int(counts[:, context].sum(axis=1).min()),
                "mean_action_exposures": float(
                    counts[:, context].mean(axis=0).mean()
                ),
                "min_supported_actions": int(supported_per_window.min()),
                "median_supported_actions": float(
                    np.median(supported_per_window)
                ),
                "max_supported_actions": int(supported_per_window.max()),
                "window_action_exposures": {
                    action_name: {
                        "min": int(counts[:, context, action].min()),
                        "median": float(np.median(counts[:, context, action])),
                        "max": int(counts[:, context, action].max()),
                    }
                    for action, action_name in enumerate(action_names)
                },
            }
        )
    print(
        json.dumps(
            {
                "windows": window_count,
                "min_exposures": args.min_exposures,
                "contexts": rows,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
