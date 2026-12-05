"""Flappy v7: evidence-controlled switching between frozen base and task policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from stable_baselines3 import PPO

from flappy_evidence_routing_v4 import TARGET_VERSION, train_base
from flappy_game_v2 import VERSIONS, decision_impact, evaluate, make_env
from flappy_local_calibration_v3 import (
    ObservationRecorder,
    ObservedSnapshot,
    collect_baseline_snapshots,
)


BLOCK_VERSIONS = ["baseline"] * 4 + ["strong_a"] * 4 + ["baseline"] * 4


def policy_rollout(
    model: PPO,
    recorder: ObservationRecorder,
    *,
    steps: int,
    seed: int,
) -> list[ObservedSnapshot]:
    observation, _ = recorder.reset(seed=seed)
    output: list[ObservedSnapshot] = []
    for _ in range(steps):
        action, _ = model.predict(observation, deterministic=False)
        observation, _, terminated, truncated, _ = recorder.step(int(action))
        if terminated or truncated:
            observation, _ = recorder.reset(seed=seed + len(output) + 1)
        observed = recorder.drain_observed_snapshots()
        if observed:
            output.extend(observed)
    return output


def train_block(
    model: PPO,
    recorder: ObservationRecorder,
    *,
    steps: int,
    seed: int,
) -> list[ObservedSnapshot]:
    recorder.reset(seed=seed)
    model.set_env(recorder)
    model.rollout_buffer.reset()
    model.learn(
        total_timesteps=steps,
        reset_num_timesteps=False,
        progress_bar=False,
    )
    return recorder.drain_observed_snapshots()


def block_evidence(
    snapshots: list[ObservedSnapshot],
    *,
    actual_version: str,
    seed: int,
    horizon: int,
    margin: float,
    bootstrap_samples: int,
) -> dict[str, Any]:
    current = (
        TARGET_VERSION
        if actual_version == "strong_a"
        else VERSIONS["baseline"]
    )
    if not snapshots:
        return {
            "actual_version": actual_version,
            "impact": 0.0,
            "impact_ci_lower": 0.0,
            "impact_ci_upper": 0.0,
            "unresolved_mass": 0.0,
        }
    result = decision_impact(
        [item.snapshot for item in snapshots],
        VERSIONS["baseline"],
        current,
        horizon=horizon,
        q_margin=margin,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )
    return {
        "actual_version": actual_version,
        **result,
    }


def run(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_path = Path(args.model_dir) / f"baseline_seed{args.base_seed}"
    base_model = PPO.load(base_path, device="cpu")
    base_model.policy.set_training_mode(False)
    shared_or_task = PPO.load(base_path, device="cpu")
    task_model = shared_or_task
    if args.method in {"isolated_oracle", "isolated_decision"}:
        # The task model starts as an independent copy of the frozen base model.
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
    last_evidence = 0.0
    transition_truth = [
        index
        for index in range(1, len(BLOCK_VERSIONS))
        if BLOCK_VERSIONS[index] != BLOCK_VERSIONS[index - 1]
    ]
    switch_positions: list[int] = []
    active_counts = {"base": 0, "task": 0, "shared": 0}
    update_counts = {"base": 0, "task": 0, "shared": 0}
    history: list[dict[str, Any]] = []

    for block, version_name in enumerate(BLOCK_VERSIONS):
        if args.method == "fixed_shared":
            route = "shared"
        elif args.method == "base_only":
            route = "base"
        elif args.method == "isolated_oracle":
            previous_route = route
            route = "base" if version_name == "baseline" else "task"
            if route != previous_route:
                switch_positions.append(block)
        elif args.method == "isolated_decision":
            if block > 0:
                previous_route = route
                route = "task" if last_evidence >= args.evidence_threshold else "base"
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
            should_train = route == "shared" or route == "task"
            active_model = (
                shared_or_task
                if route == "shared"
                else task_model
                if route == "task"
                else base_model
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
        last_evidence = float(evidence["impact"])
        history.append(
            {
                "block": block,
                "actual_version": version_name,
                "route_after": route,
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
        if args.method in {"isolated_oracle", "isolated_decision"}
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
        "truth_transitions": transition_truth,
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
            "evidence_threshold": args.evidence_threshold,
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
        default=Path(".external/flappy_v7_models"),
    )
    train_parser.set_defaults(handler=train_base)

    run_parser = subparsers.add_parser("run")
    run_parser.add_argument(
        "--method",
        choices=(
            "base_only",
            "fixed_shared",
            "isolated_oracle",
            "isolated_decision",
        ),
        required=True,
    )
    run_parser.add_argument("--base-seed", type=int, required=True)
    run_parser.add_argument("--adapt-seed", type=int, required=True)
    run_parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(".external/flappy_v7_models"),
    )
    run_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".external/flappy_v7_adapt"),
    )
    run_parser.add_argument("--block-steps", type=int, default=2048)
    run_parser.add_argument("--record-interval", type=int, default=16)
    run_parser.add_argument("--max-snapshots", type=int, default=128)
    run_parser.add_argument("--horizon", type=int, default=12)
    run_parser.add_argument("--q-margin", type=float, default=0.02)
    run_parser.add_argument("--bootstrap-samples", type=int, default=500)
    run_parser.add_argument("--evidence-threshold", type=float, default=0.025)
    run_parser.add_argument("--eval-episodes", type=int, default=50)
    run_parser.set_defaults(handler=run)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
