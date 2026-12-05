"""Calibrate candidate Flappy Bird difficulty changes for v4.

This script selects an environment variant before the v4 method comparison.
It measures decision-impact density and the unadapted policy score.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from stable_baselines3 import PPO

from flappy_game_v2 import (
    RuleVersion,
    VERSIONS,
    collect_snapshots,
    decision_impact,
    evaluate,
)


CANDIDATES = {
    "baseline": VERSIONS["baseline"],
    "physics": VERSIONS["physics"],
    "strong_a": RuleVersion(
        "strong_a",
        pipe_gap=85,
        gravity_scale=1.12,
        flap_scale=0.95,
    ),
    "strong_b": RuleVersion(
        "strong_b",
        pipe_gap=80,
        gravity_scale=1.15,
        flap_scale=0.92,
    ),
    "severe": VERSIONS["severe"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(
            ".external/flappy_v3_evidence_models/baseline_seed20278801"
        ),
    )
    parser.add_argument("--seed", type=int, default=20278801)
    parser.add_argument("--snapshot-episodes", type=int, default=30)
    parser.add_argument("--record-interval", type=int, default=16)
    parser.add_argument("--max-snapshots", type=int, default=256)
    parser.add_argument("--eval-episodes", type=int, default=50)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--q-margin", type=float, default=0.02)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/flappy_v4_environment_calibration.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = PPO.load(args.model, device="cpu")
    snapshots = collect_snapshots(
        model,
        VERSIONS["baseline"],
        seed=args.seed + 20_000,
        episodes=args.snapshot_episodes,
        record_interval=args.record_interval,
        max_snapshots=args.max_snapshots,
        use_lidar=False,
    )
    baseline = CANDIDATES["baseline"]
    results = {}
    for index, (name, version) in enumerate(CANDIDATES.items()):
        impact = decision_impact(
            snapshots,
            baseline,
            version,
            horizon=args.horizon,
            q_margin=args.q_margin,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed + 30_000 + index,
        )
        evaluation = evaluate(
            model,
            version,
            seed=args.seed + 40_000,
            episodes=args.eval_episodes,
            use_lidar=False,
            score_limit=None,
        )
        results[name] = {
            "version": version.__dict__,
            "decision_impact": impact,
            "unadapted_policy_evaluation": evaluation,
        }
    summary = {
        "model": str(args.model),
        "seed": args.seed,
        "snapshot_count": len(snapshots),
        "candidates": results,
        "boundary": (
            "Environment selection uses a previously trained baseline model; "
            "it is not a v4 method outcome."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
