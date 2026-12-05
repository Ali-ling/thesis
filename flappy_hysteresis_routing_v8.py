"""Flappy v8: hysteresis-controlled routing between base and task policies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from stable_baselines3 import PPO

from flappy_evidence_routing_v4 import TARGET_VERSION, train_base
from flappy_game_v2 import VERSIONS, evaluate, make_env
from flappy_local_calibration_v3 import ObservationRecorder
from flappy_route_switching_v7 import (
    BLOCK_VERSIONS,
    block_evidence,
    policy_rollout,
    train_block,
)


def next_hysteresis_route(
    route: str,
    *,
    evidence: float,
    dwell_blocks: int,
    entry_threshold: float,
    exit_threshold: float,
    minimum_dwell_blocks: int,
) -> tuple[str, int]:
    """Apply one route update and return the new route and dwell count."""
    if exit_threshold > entry_threshold:
        raise ValueError("exit threshold must not exceed entry threshold")
    if route == "base" and evidence >= entry_threshold:
        return "task", 0
    if (
        route == "task"
        and evidence < exit_threshold
        and dwell_blocks >= minimum_dwell_blocks
    ):
        return "base", 0
    return route, dwell_blocks


def run(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_path = Path(args.model_dir) / f"baseline_seed{args.base_seed}"
    base_model = PPO.load(base_path, device="cpu")
    base_model.policy.set_training_mode(False)
    shared_or_task = PPO.load(base_path, device="cpu")
    task_model = shared_or_task
    if args.method in {"isolated_oracle", "isolated_hysteresis"}:
        task_model = PPO.load(base_path, device="cpu")
        task_model.set_random_seed(args.adapt_seed)
    baseline_before = evaluate(
        base_model,
        VERSIONS["baseline"],
        seed=args.adapt_seed + 400,
        episodes=args.eval_episodes,
        use_lidar=False,
        score_limit=None,
    )

    route = "base"
    dwell_blocks = 0
    last_evidence = 0.0
    truth_transitions = [
        index
        for index in range(1, len(BLOCK_VERSIONS))
        if BLOCK_VERSIONS[index] != BLOCK_VERSIONS[index - 1]
    ]
    switch_positions: list[int] = []
    active_counts = {"base": 0, "task": 0, "shared": 0}
    update_counts = {"base": 0, "task": 0, "shared": 0}
    history: list[dict[str, Any]] = []

    for block, version_name in enumerate(BLOCK_VERSIONS):
        previous_route = route
        if args.method == "fixed_shared":
            route = "shared"
        elif args.method == "base_only":
            route = "base"
        elif args.method == "isolated_oracle":
            route = "base" if version_name == "baseline" else "task"
        elif args.method == "isolated_hysteresis":
            if block > 0:
                route, dwell_blocks = next_hysteresis_route(
                    route,
                    evidence=last_evidence,
                    dwell_blocks=dwell_blocks,
                    entry_threshold=args.entry_threshold,
                    exit_threshold=args.exit_threshold,
                    minimum_dwell_blocks=args.minimum_dwell_blocks,
                )
        if route != previous_route:
            switch_positions.append(block)

        version = (
            VERSIONS["baseline"]
            if version_name == "baseline"
            else TARGET_VERSION
        )
        env = make_env(version, args.adapt_seed + 10_000 + block, use_lidar=False)
        recorder = ObservationRecorder(
            env,
            record_interval=args.record_interval,
            max_snapshots=args.max_snapshots,
        )
        try:
            active_model = (
                shared_or_task
                if route == "shared"
                else task_model
                if route == "task"
                else base_model
            )
            should_train = route == "shared" or (
                route == "task" and version_name == "strong_a"
            )
            if should_train:
                observed = train_block(
                    active_model,
                    recorder,
                    steps=args.block_steps,
                    seed=args.adapt_seed + 20_000 + block,
                )
                update_counts[route] += 1
            else:
                observed = policy_rollout(
                    active_model,
                    recorder,
                    steps=args.block_steps,
                    seed=args.adapt_seed + 20_000 + block,
                )
            evidence = block_evidence(
                observed,
                actual_version=version_name,
                seed=args.adapt_seed + 30_000 + block,
                horizon=args.horizon,
                margin=args.q_margin,
                bootstrap_samples=args.bootstrap_samples,
            )
        finally:
            env.close()
        active_counts[route] += 1
        if route == "task":
            dwell_blocks += 1
        last_evidence = float(evidence["impact"])
        history.append(
            {
                "block": block,
                "actual_version": version_name,
                "route_after": route,
                "dwell_after": dwell_blocks,
                "snapshots": len(observed),
                "evidence": evidence,
            }
        )

    baseline_model_after = (
        shared_or_task if args.method == "fixed_shared" else base_model
    )
    baseline_after = evaluate(
        baseline_model_after,
        VERSIONS["baseline"],
        seed=args.adapt_seed + 400,
        episodes=args.eval_episodes,
        use_lidar=False,
        score_limit=None,
    )
    target_model_after = (
        shared_or_task
        if args.method == "fixed_shared"
        else task_model
        if args.method in {"isolated_oracle", "isolated_hysteresis"}
        else base_model
    )
    target_after = evaluate(
        target_model_after,
        TARGET_VERSION,
        seed=args.adapt_seed + 500,
        episodes=args.eval_episodes,
        use_lidar=False,
        score_limit=None,
    )
    result = {
        "base_seed": args.base_seed,
        "adapt_seed": args.adapt_seed,
        "method": args.method,
        "target_version": TARGET_VERSION.__dict__,
        "schedule": BLOCK_VERSIONS,
        "truth_transitions": truth_transitions,
        "switch_positions": switch_positions,
        "history": history,
        "baseline_before": baseline_before,
        "baseline_after": baseline_after,
        "baseline_retention": (
            baseline_after["mean_score"] / baseline_before["mean_score"]
            if baseline_before["mean_score"] > 0.0
            else 0.0
        ),
        "target_after": target_after,
        "active_counts": active_counts,
        "update_counts": update_counts,
        "parameters": {
            "blocks": len(BLOCK_VERSIONS),
            "block_steps": args.block_steps,
            "entry_threshold": args.entry_threshold,
            "exit_threshold": args.exit_threshold,
            "minimum_dwell_blocks": args.minimum_dwell_blocks,
            "eval_episodes": args.eval_episodes,
        },
    }
    (output_dir / f"adapt_{args.method}_seed{args.adapt_seed}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train-base")
    train_parser.add_argument("--seed", type=int, required=True)
    train_parser.add_argument("--base-timesteps", type=int, default=200_000)
    train_parser.add_argument("--eval-episodes", type=int, default=50)
    train_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".external/flappy_v8_models"),
    )
    train_parser.set_defaults(handler=train_base)

    run_parser = subparsers.add_parser("run")
    run_parser.add_argument(
        "--method",
        choices=(
            "base_only",
            "fixed_shared",
            "isolated_oracle",
            "isolated_hysteresis",
        ),
        required=True,
    )
    run_parser.add_argument("--base-seed", type=int, required=True)
    run_parser.add_argument("--adapt-seed", type=int, required=True)
    run_parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(".external/flappy_v8_models"),
    )
    run_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".external/flappy_v8_adapt"),
    )
    run_parser.add_argument("--block-steps", type=int, default=2048)
    run_parser.add_argument("--record-interval", type=int, default=16)
    run_parser.add_argument("--max-snapshots", type=int, default=128)
    run_parser.add_argument("--horizon", type=int, default=12)
    run_parser.add_argument("--q-margin", type=float, default=0.02)
    run_parser.add_argument("--bootstrap-samples", type=int, default=500)
    run_parser.add_argument("--entry-threshold", type=float, default=0.025)
    run_parser.add_argument("--exit-threshold", type=float, default=0.015)
    run_parser.add_argument("--minimum-dwell-blocks", type=int, default=2)
    run_parser.add_argument("--eval-episodes", type=int, default=50)
    run_parser.set_defaults(handler=run)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
