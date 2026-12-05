"""Flappy Bird v4: fixed-budget decision-targeted residual adaptation.

Unlike v3, every residual block receives exactly the same number of local
teacher targets and local gradient steps in the decision and random arms.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO

from flappy_evidence_routing_v3 import (
    calibrate_residual,
    policy_action,
    replace_with_residual_head,
    set_route,
)
from flappy_game_v2 import (
    RuleVersion,
    VERSIONS,
    decision_impact,
    evaluate,
    make_env,
    short_horizon_value,
)
from flappy_local_calibration_v3 import (
    ObservationRecorder,
    ObservedSnapshot,
    collect_baseline_snapshots,
)


TARGET_VERSION = RuleVersion(
    "strong_a",
    pipe_gap=85,
    gravity_scale=1.12,
    flap_scale=0.95,
)


def teacher_target(
    snapshot,
    version: RuleVersion,
    *,
    horizon: int,
    margin: float,
) -> tuple[int, float] | None:
    values = [
        short_horizon_value(
            snapshot,
            version,
            action,
            horizon=horizon,
        )
        for action in (0, 1)
    ]
    gap = abs(float(values[0] - values[1]))
    if gap < margin:
        return None
    return int(np.argmax(values)), gap


def exact_target_pairs(
    model: PPO,
    observed: list[ObservedSnapshot],
    *,
    method: str,
    target_count: int,
    horizon: int,
    margin: float,
    rng: np.random.Generator,
) -> tuple[list[tuple[ObservedSnapshot, int]], dict[str, float]]:
    resolved: list[tuple[ObservedSnapshot, int, float, bool]] = []
    for item in observed:
        teacher = teacher_target(
            item.snapshot,
            TARGET_VERSION,
            horizon=horizon,
            margin=margin,
        )
        if teacher is None:
            continue
        target_action, gap = teacher
        conflict = target_action != policy_action(model, item.observation)
        resolved.append((item, target_action, gap, conflict))
    if not resolved:
        raise RuntimeError("No teacher-resolved snapshots in this block")

    if method == "decision_residual":
        ordered = sorted(
            resolved,
            key=lambda item: (item[3], item[2]),
            reverse=True,
        )
        selected = [
            ordered[index % len(ordered)]
            for index in range(target_count)
        ]
    elif method == "random_residual":
        indices = rng.choice(
            len(resolved),
            size=target_count,
            replace=target_count > len(resolved),
        )
        selected = [resolved[int(index)] for index in indices]
    else:
        raise ValueError(f"Unsupported residual method: {method}")

    pairs = [(item, target_action) for item, target_action, _, _ in selected]
    metrics = {
        "resolved_snapshot_count": len(resolved),
        "resolved_fraction": len(resolved) / max(1, len(observed)),
        "conflict_snapshot_count": int(
            sum(item[3] for item in resolved)
        ),
        "selected_conflict_fraction": float(
            np.mean([item[3] for item in selected])
        ),
        "selected_mean_teacher_gap": float(
            np.mean([item[2] for item in selected])
        ),
    }
    return pairs, metrics


def train_base(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    env = make_env(VERSIONS["baseline"], args.seed, use_lidar=False)
    try:
        model = PPO(
            "MlpPolicy",
            env,
            seed=args.seed,
            n_steps=1024,
            batch_size=256,
            n_epochs=6,
            learning_rate=3e-4,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.01,
            clip_range=0.20,
            verbose=0,
            device="cpu",
        )
        model.learn(total_timesteps=args.base_timesteps, progress_bar=False)
        stem = f"baseline_seed{args.seed}"
        model.save(output_dir / stem)
        metrics = evaluate(
            model,
            VERSIONS["baseline"],
            seed=args.seed + 10_000,
            episodes=args.eval_episodes,
            use_lidar=False,
            score_limit=None,
        )
        result = {
            "seed": args.seed,
            "timesteps": args.base_timesteps,
            "evaluation": metrics,
            "gate": {
                "mean_score_at_least_1": metrics["mean_score"] >= 1.0,
                "score_at_least_one_rate_at_least_0_6": (
                    metrics["score_at_least_one_rate"] >= 0.60
                ),
            },
        }
        (output_dir / f"{stem}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        env.close()


def adapt(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_path = Path(args.model_dir) / f"baseline_seed{args.base_seed}"
    base_model = PPO.load(base_path, device="cpu")
    baseline_before = evaluate(
        base_model,
        VERSIONS["baseline"],
        seed=args.adapt_seed + 400,
        episodes=args.eval_episodes,
        use_lidar=False,
        score_limit=None,
    )
    baseline_snapshots = collect_baseline_snapshots(
        base_model,
        seed=args.adapt_seed + 100,
        episodes=args.snapshot_episodes,
        record_interval=args.record_interval,
        max_snapshots=args.max_snapshots,
    )

    env = make_env(TARGET_VERSION, args.adapt_seed, use_lidar=False)
    recorder = ObservationRecorder(
        env,
        record_interval=args.record_interval,
        max_snapshots=args.max_snapshots,
    )
    model = PPO.load(base_path, env=recorder, device="cpu")
    model.set_random_seed(args.adapt_seed)
    model.rollout_buffer.reset()
    if args.method in {"decision_residual", "random_residual"}:
        replace_with_residual_head(model, hidden_width=args.residual_hidden)
        set_route(model, "task")
    rng = np.random.default_rng(args.adapt_seed + 200)
    history: list[dict[str, Any]] = []
    try:
        for block in range(args.blocks):
            set_route(model, "task")
            model.learn(
                total_timesteps=args.block_steps,
                reset_num_timesteps=False,
                progress_bar=False,
            )
            observed = recorder.drain_observed_snapshots()
            snapshots = [item.snapshot for item in observed]
            impact = decision_impact(
                snapshots,
                VERSIONS["baseline"],
                TARGET_VERSION,
                horizon=args.horizon,
                q_margin=args.q_margin,
                bootstrap_samples=args.bootstrap_samples,
                seed=args.adapt_seed + 300 + block,
            )
            local_metrics: dict[str, Any] = {
                "local_steps": 0,
                "target_count": 0,
                "target_accuracy_before": 0.0,
                "target_accuracy_after": 0.0,
                "anchor_kl": 0.0,
                "resolved_snapshot_count": 0,
                "resolved_fraction": 0.0,
                "conflict_snapshot_count": 0,
                "selected_conflict_fraction": 0.0,
                "selected_mean_teacher_gap": 0.0,
            }
            if args.method in {"decision_residual", "random_residual"}:
                set_route(model, "task")
                target_pairs, selection_metrics = exact_target_pairs(
                    model,
                    observed,
                    method=args.method,
                    target_count=args.targets_per_block,
                    horizon=args.horizon,
                    margin=args.q_margin,
                    rng=rng,
                )
                local_metrics.update(selection_metrics)
                anchor = baseline_snapshots[
                    : min(args.anchor_samples, len(baseline_snapshots))
                ]
                calibrated = calibrate_residual(
                    model,
                    target_pairs,
                    anchor,
                    steps=args.local_steps,
                    learning_rate=args.local_learning_rate,
                    anchor_coef=args.anchor_coef,
                    label_smoothing=args.label_smoothing,
                )
                local_metrics.update(calibrated)
            history.append(
                {
                    "block": block,
                    "snapshots": len(snapshots),
                    "decision_impact": impact,
                    **local_metrics,
                }
            )

        set_route(model, "baseline")
        baseline_after = evaluate(
            model,
            VERSIONS["baseline"],
            seed=args.adapt_seed + 400,
            episodes=args.eval_episodes,
            use_lidar=False,
            score_limit=None,
        )
        set_route(model, "task")
        target_after = evaluate(
            model,
            TARGET_VERSION,
            seed=args.adapt_seed + 500,
            episodes=args.eval_episodes,
            use_lidar=False,
            score_limit=None,
        )
        model.save(output_dir / f"adapt_{args.method}_seed{args.adapt_seed}")
        result = {
            "base_seed": args.base_seed,
            "adapt_seed": args.adapt_seed,
            "method": args.method,
            "target_version": TARGET_VERSION.__dict__,
            "history": history,
            "baseline_before": baseline_before,
            "baseline_after": baseline_after,
            "baseline_retention": (
                baseline_after["mean_score"] / baseline_before["mean_score"]
                if baseline_before["mean_score"] > 0.0
                else 0.0
            ),
            "target_after": target_after,
            "parameters": {
                "blocks": args.blocks,
                "block_steps": args.block_steps,
                "targets_per_block": args.targets_per_block,
                "local_steps": args.local_steps,
                "local_learning_rate": args.local_learning_rate,
                "residual_hidden": args.residual_hidden,
                "anchor_coef": args.anchor_coef,
                "label_smoothing": args.label_smoothing,
                "eval_episodes": args.eval_episodes,
            },
        }
        (output_dir / f"adapt_{args.method}_seed{args.adapt_seed}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        env.close()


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
        default=Path(".external/flappy_v4_models"),
    )
    train_parser.set_defaults(handler=train_base)

    adapt_parser = subparsers.add_parser("adapt")
    adapt_parser.add_argument(
        "--method",
        choices=("fixed", "decision_residual", "random_residual"),
        required=True,
    )
    adapt_parser.add_argument("--base-seed", type=int, required=True)
    adapt_parser.add_argument("--adapt-seed", type=int, required=True)
    adapt_parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(".external/flappy_v4_models"),
    )
    adapt_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".external/flappy_v4_adapt"),
    )
    adapt_parser.add_argument("--blocks", type=int, default=6)
    adapt_parser.add_argument("--block-steps", type=int, default=2048)
    adapt_parser.add_argument("--record-interval", type=int, default=16)
    adapt_parser.add_argument("--max-snapshots", type=int, default=128)
    adapt_parser.add_argument("--snapshot-episodes", type=int, default=20)
    adapt_parser.add_argument("--horizon", type=int, default=12)
    adapt_parser.add_argument("--q-margin", type=float, default=0.02)
    adapt_parser.add_argument("--bootstrap-samples", type=int, default=500)
    adapt_parser.add_argument("--targets-per-block", type=int, default=32)
    adapt_parser.add_argument("--local-steps", type=int, default=200)
    adapt_parser.add_argument("--local-learning-rate", type=float, default=5e-4)
    adapt_parser.add_argument("--residual-hidden", type=int, default=64)
    adapt_parser.add_argument("--anchor-samples", type=int, default=16)
    adapt_parser.add_argument("--anchor-coef", type=float, default=1.0)
    adapt_parser.add_argument("--label-smoothing", type=float, default=0.05)
    adapt_parser.add_argument("--eval-episodes", type=int, default=50)
    adapt_parser.set_defaults(handler=adapt)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
