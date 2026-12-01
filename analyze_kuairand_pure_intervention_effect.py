"""Estimate the official KuaiRand-Pure random-exposure intervention effect."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from hierarchical_change_monitor import (
    HierarchicalMonitorConfig,
    hierarchical_change,
)


POST_START_BLOCK = 672
EARLY_END_BLOCK = 1104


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
        default=Path("results/kuairand_pure_intervention_effect"),
    )
    parser.add_argument("--posterior-samples", type=int, default=1_000)
    parser.add_argument("--placebo-replicates", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20273101)
    return parser.parse_args()


def period_arrays(
    data,
    start_block: int,
    end_block: int,
    context_indices: np.ndarray,
):
    return {
        "standard_counts": data["standard_counts"][start_block:end_block][
            :, context_indices
        ].sum(axis=0),
        "standard_long_views": data["standard_long_views"][start_block:end_block][
            :, context_indices
        ].sum(axis=0),
        "standard_clicks": data["standard_clicks"][start_block:end_block][
            :, context_indices
        ].sum(axis=0),
        "random_counts": data["random_counts"][start_block:end_block][
            :, context_indices
        ].sum(axis=0),
        "random_long_views": data["random_long_views"][start_block:end_block][
            :, context_indices
        ].sum(axis=0),
        "random_clicks": data["random_clicks"][start_block:end_block][
            :, context_indices
        ].sum(axis=0),
    }


def contrast(
    arrays: dict[str, np.ndarray],
    *,
    context_indices: np.ndarray,
    context_names: list[str],
    action_names: list[str],
    posterior_samples: int,
    seed: int,
):
    result = hierarchical_change(
        arrays["standard_counts"],
        arrays["standard_long_views"],
        arrays["random_counts"],
        arrays["random_long_views"],
        HierarchicalMonitorConfig(
            posterior_samples=posterior_samples,
            random_seed=seed,
        ),
    )
    rows = []
    for local_context, global_context in enumerate(context_indices):
        reference_action = int(result.reference_best_actions[local_context])
        recent_action = int(result.recent_best_actions[local_context])
        standard_count = float(arrays["standard_counts"][local_context].sum())
        random_count = float(arrays["random_counts"][local_context].sum())
        standard_click = float(arrays["standard_clicks"][local_context].sum())
        random_click = float(arrays["random_clicks"][local_context].sum())
        rows.append(
            {
                "context": int(global_context),
                "context_name": context_names[global_context],
                "standard_exposures": int(standard_count),
                "random_exposures": int(random_count),
                "reference_action": action_names[reference_action],
                "random_action": action_names[recent_action],
                "action_changed": int(reference_action != recent_action),
                "change_probability": float(
                    result.context_change_probabilities[local_context]
                ),
                "standard_long_view_rate": float(
                    arrays["standard_long_views"][local_context].sum()
                    / max(standard_count, 1.0)
                ),
                "random_long_view_rate": float(
                    arrays["random_long_views"][local_context].sum()
                    / max(random_count, 1.0)
                ),
                "standard_click_rate": standard_click / max(standard_count, 1.0),
                "random_click_rate": random_click / max(random_count, 1.0),
            }
        )
    return result, rows


def main() -> None:
    args = parse_args()
    data = np.load(args.data)
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    context_names = list(metadata["context_names"])
    action_names = list(metadata["action_names"])
    context_indices = np.asarray(
        [
            index
            for index, name in enumerate(context_names)
            if name.endswith("|tab_1")
        ],
        dtype=np.int64,
    )
    if context_indices.size != 4:
        raise ValueError("expected four tab=1 contexts")

    full_arrays = period_arrays(
        data,
        POST_START_BLOCK,
        data["standard_counts"].shape[0],
        context_indices,
    )
    full_result, full_rows = contrast(
        full_arrays,
        context_indices=context_indices,
        context_names=context_names,
        action_names=action_names,
        posterior_samples=args.posterior_samples,
        seed=args.seed,
    )
    early_arrays = period_arrays(
        data,
        POST_START_BLOCK,
        EARLY_END_BLOCK,
        context_indices,
    )
    late_arrays = period_arrays(
        data,
        EARLY_END_BLOCK,
        data["standard_counts"].shape[0],
        context_indices,
    )
    early_result, early_rows = contrast(
        early_arrays,
        context_indices=context_indices,
        context_names=context_names,
        action_names=action_names,
        posterior_samples=args.posterior_samples,
        seed=args.seed + 1,
    )
    late_result, late_rows = contrast(
        late_arrays,
        context_indices=context_indices,
        context_names=context_names,
        action_names=action_names,
        posterior_samples=args.posterior_samples,
        seed=args.seed + 2,
    )

    total_counts = (
        full_arrays["standard_counts"] + full_arrays["random_counts"]
    )
    total_successes = (
        full_arrays["standard_long_views"] + full_arrays["random_long_views"]
    )
    total_failures = total_counts - total_successes
    rng = np.random.default_rng(args.seed + 10)
    placebo_high = 0
    for replicate in range(args.placebo_replicates):
        ref_successes = rng.binomial(total_successes.astype(np.int64), 0.5)
        ref_failures = rng.binomial(total_failures.astype(np.int64), 0.5)
        ref_counts = ref_successes + ref_failures
        recent_counts = total_counts - ref_counts
        recent_successes = total_successes - ref_successes
        result = hierarchical_change(
            ref_counts,
            ref_successes,
            recent_counts,
            recent_successes,
            HierarchicalMonitorConfig(
                posterior_samples=args.posterior_samples,
                random_seed=args.seed + 100 + replicate,
            ),
        )
        placebo_high += int(result.evidence_level == "high")

    summary = {
        "period": "2022-04-22..2022-05-08",
        "contexts": [
            context_names[index] for index in context_indices
        ],
        "full": {
            "impact": full_result.impact,
            "ci_lower": full_result.impact_ci_lower,
            "ci_upper": full_result.impact_ci_upper,
            "evidence": full_result.evidence_level,
            "unresolved_mass": full_result.unresolved_mass,
            "changed_contexts": int(sum(row["action_changed"] for row in full_rows)),
        },
        "early": {
            "impact": early_result.impact,
            "ci_lower": early_result.impact_ci_lower,
            "ci_upper": early_result.impact_ci_upper,
            "evidence": early_result.evidence_level,
            "changed_contexts": int(sum(row["action_changed"] for row in early_rows)),
        },
        "late": {
            "impact": late_result.impact,
            "ci_lower": late_result.impact_ci_lower,
            "ci_upper": late_result.impact_ci_upper,
            "evidence": late_result.evidence_level,
            "changed_contexts": int(sum(row["action_changed"] for row in late_rows)),
        },
        "placebo": {
            "replicates": args.placebo_replicates,
            "high_impact_rate": placebo_high / max(1, args.placebo_replicates),
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for filename, rows in (
        ("full_contexts.csv", full_rows),
        ("early_contexts.csv", early_rows),
        ("late_contexts.csv", late_rows),
    ):
        with (args.output_dir / filename).open(
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
