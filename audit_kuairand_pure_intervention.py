"""Audit context/action coverage for KuaiRand-Pure random exposures."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


POST_STANDARD_START_BLOCK = 672


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/kuairand/pure/application_v1/aggregated.npz"),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("data/kuairand/pure/application_v1/metadata.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/kuairand_pure_intervention_audit"),
    )
    return parser.parse_args()


def distribution_distance(left: np.ndarray, right: np.ndarray) -> float:
    left_probability = left / max(float(left.sum()), 1.0)
    right_probability = right / max(float(right.sum()), 1.0)
    return float(0.5 * np.abs(left_probability - right_probability).sum())


def main() -> None:
    args = parse_args()
    data = np.load(args.data)
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    standard_counts = data["standard_counts"][POST_STANDARD_START_BLOCK:]
    standard_clicks = data["standard_clicks"][POST_STANDARD_START_BLOCK:]
    standard_long = data["standard_long_views"][POST_STANDARD_START_BLOCK:]
    random_counts = data["random_counts"][POST_STANDARD_START_BLOCK:]
    random_clicks = data["random_clicks"][POST_STANDARD_START_BLOCK:]
    random_long = data["random_long_views"][POST_STANDARD_START_BLOCK:]

    standard_total = standard_counts.sum(axis=0)
    random_total = random_counts.sum(axis=0)
    standard_clicks_context = standard_clicks.sum(axis=0)
    random_clicks_context = random_clicks.sum(axis=0)
    standard_long_context = standard_long.sum(axis=0)
    random_long_context = random_long.sum(axis=0)
    context_names = list(metadata["context_names"])
    action_names = list(metadata["action_names"])

    context_rows = []
    for context, name in enumerate(context_names):
        context_rows.append(
            {
                "context": context,
                "context_name": name,
                "standard_exposures": int(standard_total[context].sum()),
                "random_exposures": int(random_total[context].sum()),
                "standard_click_rate": float(
                    standard_clicks_context[context].sum()
                    / max(standard_total[context].sum(), 1)
                ),
                "random_click_rate": float(
                    random_clicks_context[context].sum()
                    / max(random_total[context].sum(), 1)
                ),
                "standard_long_view_rate": float(
                    standard_long_context[context].sum()
                    / max(standard_total[context].sum(), 1)
                ),
                "random_long_view_rate": float(
                    random_long_context[context].sum()
                    / max(random_total[context].sum(), 1)
                ),
            }
        )
    action_rows = []
    standard_action_total = standard_total.sum(axis=0)
    random_action_total = random_total.sum(axis=0)
    standard_action_clicks = standard_clicks.sum(axis=(0, 1))
    random_action_clicks = random_clicks.sum(axis=(0, 1))
    standard_action_long = standard_long.sum(axis=(0, 1))
    random_action_long = random_long.sum(axis=(0, 1))
    for action, name in enumerate(action_names):
        action_rows.append(
            {
                "action": action,
                "action_name": name,
                "standard_exposures": int(standard_action_total[action]),
                "random_exposures": int(random_action_total[action]),
                "standard_click_rate": float(
                    standard_action_clicks[action]
                    / max(standard_action_total[action], 1)
                ),
                "random_click_rate": float(
                    random_action_clicks[action]
                    / max(random_action_total[action], 1)
                ),
                "standard_long_view_rate": float(
                    standard_action_long[action]
                    / max(standard_action_total[action], 1)
                ),
                "random_long_view_rate": float(
                    random_action_long[action]
                    / max(random_action_total[action], 1)
                ),
            }
        )

    summary = {
        "post_period_start_block": POST_STANDARD_START_BLOCK,
        "standard_exposures": int(standard_counts.sum()),
        "random_exposures": int(random_counts.sum()),
        "standard_clicks": int(standard_clicks.sum()),
        "random_clicks": int(random_clicks.sum()),
        "standard_long_views": int(standard_long.sum()),
        "random_long_views": int(random_long.sum()),
        "standard_click_rate": float(
            standard_clicks.sum() / max(standard_counts.sum(), 1)
        ),
        "random_click_rate": float(
            random_clicks.sum() / max(random_counts.sum(), 1)
        ),
        "standard_long_view_rate": float(
            standard_long.sum() / max(standard_counts.sum(), 1)
        ),
        "random_long_view_rate": float(
            random_long.sum() / max(random_counts.sum(), 1)
        ),
        "context_exposure_total_variation": distribution_distance(
            standard_total.sum(axis=1),
            random_total.sum(axis=1),
        ),
        "action_exposure_total_variation": distribution_distance(
            standard_action_total,
            random_action_total,
        ),
        "context_rows": context_rows,
        "action_rows": action_rows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for filename, rows in (
        ("contexts.csv", context_rows),
        ("actions.csv", action_rows),
    ):
        with (args.output_dir / filename).open(
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(
        json.dumps(
            {
                key: value
                for key, value in summary.items()
                if key not in {"context_rows", "action_rows"}
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
