"""Flappy v5: isolated full-capacity task policy with evidence calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import PPO

from flappy_evidence_routing_v4 import (
    TARGET_VERSION,
    exact_target_pairs,
    train_base,
)
from flappy_game_v2 import (
    VERSIONS,
    decision_impact,
    evaluate,
    make_env,
)
from flappy_local_calibration_v3 import (
    ObservationRecorder,
    ObservedSnapshot,
    collect_baseline_snapshots,
    policy_logits,
)


def calibrate_task_actor(
    model: PPO,
    reference_model: PPO,
    target_pairs: list[tuple[ObservedSnapshot, int]],
    anchor_snapshots: list[ObservedSnapshot],
    *,
    steps: int,
    learning_rate: float,
    anchor_coef: float,
    label_smoothing: float,
) -> dict[str, float]:
    if not target_pairs:
        return {
            "local_steps": 0,
            "target_count": 0,
            "target_accuracy_before": 0.0,
            "target_accuracy_after": 0.0,
            "anchor_kl": 0.0,
        }
    target_observations = np.asarray(
        [item.observation for item, _ in target_pairs],
        dtype=np.float32,
    )
    target_actions = torch.as_tensor(
        [action for _, action in target_pairs],
        dtype=torch.long,
        device=model.device,
    )
    anchor_observations = (
        np.asarray(
            [item.observation for item in anchor_snapshots],
            dtype=np.float32,
        )
        if anchor_snapshots
        else target_observations
    )
    with torch.no_grad():
        before = torch.argmax(policy_logits(model, target_observations), dim=-1)
        before_accuracy = float((before == target_actions).float().mean().cpu())
        reference_probabilities = torch.softmax(
            policy_logits(reference_model, anchor_observations),
            dim=-1,
        )
    parameters = (
        list(model.policy.mlp_extractor.policy_net.parameters())
        + list(model.policy.action_net.parameters())
    )
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    model.policy.set_training_mode(True)
    anchor_kl_value = 0.0
    for _ in range(steps):
        logits = policy_logits(model, target_observations)
        imitation_loss = F.cross_entropy(
            logits,
            target_actions,
            label_smoothing=label_smoothing,
        )
        anchor_logits = policy_logits(model, anchor_observations)
        anchor_log_probabilities = F.log_softmax(anchor_logits, dim=-1)
        anchor_kl = F.kl_div(
            anchor_log_probabilities,
            reference_probabilities,
            reduction="batchmean",
        )
        loss = imitation_loss + anchor_coef * anchor_kl
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 0.5)
        optimizer.step()
        anchor_kl_value = float(anchor_kl.detach().cpu())
    with torch.no_grad():
        after = torch.argmax(policy_logits(model, target_observations), dim=-1)
        after_accuracy = float((after == target_actions).float().mean().cpu())
    model.policy.set_training_mode(False)
    return {
        "local_steps": steps,
        "target_count": len(target_pairs),
        "target_accuracy_before": before_accuracy,
        "target_accuracy_after": after_accuracy,
        "anchor_kl": anchor_kl_value,
    }


def adapt(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_path = Path(args.model_dir) / f"baseline_seed{args.base_seed}"
    baseline_model = PPO.load(base_path, device="cpu")
    baseline_before = evaluate(
        baseline_model,
        VERSIONS["baseline"],
        seed=args.adapt_seed + 400,
        episodes=args.eval_episodes,
        use_lidar=False,
        score_limit=None,
    )
    baseline_snapshots = collect_baseline_snapshots(
        baseline_model,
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
    task_model = PPO.load(base_path, env=recorder, device="cpu")
    task_model.set_random_seed(args.adapt_seed)
    task_model.rollout_buffer.reset()
    rng = np.random.default_rng(args.adapt_seed + 200)
    history: list[dict[str, Any]] = []
    try:
        for block in range(args.blocks):
            task_model.learn(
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
            if args.method in {"decision_isolated", "random_isolated"}:
                selection_method = (
                    "decision_residual"
                    if args.method == "decision_isolated"
                    else "random_residual"
                )
                target_pairs, selection_metrics = exact_target_pairs(
                    task_model,
                    observed,
                    method=selection_method,
                    target_count=args.targets_per_block,
                    horizon=args.horizon,
                    margin=args.q_margin,
                    rng=rng,
                )
                local_metrics.update(selection_metrics)
                anchor = baseline_snapshots[
                    : min(args.anchor_samples, len(baseline_snapshots))
                ]
                calibrated = calibrate_task_actor(
                    task_model,
                    baseline_model,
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

        if args.method == "fixed":
            baseline_evaluation = evaluate(
                task_model,
                VERSIONS["baseline"],
                seed=args.adapt_seed + 400,
                episodes=args.eval_episodes,
                use_lidar=False,
                score_limit=None,
            )
        else:
            baseline_evaluation = evaluate(
                baseline_model,
                VERSIONS["baseline"],
                seed=args.adapt_seed + 400,
                episodes=args.eval_episodes,
                use_lidar=False,
                score_limit=None,
            )
        target_evaluation = evaluate(
            task_model,
            TARGET_VERSION,
            seed=args.adapt_seed + 500,
            episodes=args.eval_episodes,
            use_lidar=False,
            score_limit=None,
        )
        task_model.save(output_dir / f"adapt_{args.method}_seed{args.adapt_seed}")
        result = {
            "base_seed": args.base_seed,
            "adapt_seed": args.adapt_seed,
            "method": args.method,
            "target_version": TARGET_VERSION.__dict__,
            "history": history,
            "baseline_before": baseline_before,
            "baseline_after": baseline_evaluation,
            "baseline_retention": (
                baseline_evaluation["mean_score"]
                / baseline_before["mean_score"]
                if baseline_before["mean_score"] > 0.0
                else 0.0
            ),
            "target_after": target_evaluation,
            "parameters": {
                "blocks": args.blocks,
                "block_steps": args.block_steps,
                "targets_per_block": args.targets_per_block,
                "local_steps": args.local_steps,
                "local_learning_rate": args.local_learning_rate,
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
        default=Path(".external/flappy_v5_models"),
    )
    train_parser.set_defaults(handler=train_base)

    adapt_parser = subparsers.add_parser("adapt")
    adapt_parser.add_argument(
        "--method",
        choices=("fixed", "decision_isolated", "random_isolated"),
        required=True,
    )
    adapt_parser.add_argument("--base-seed", type=int, required=True)
    adapt_parser.add_argument("--adapt-seed", type=int, required=True)
    adapt_parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(".external/flappy_v5_models"),
    )
    adapt_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".external/flappy_v5_adapt"),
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
    adapt_parser.add_argument("--local-learning-rate", type=float, default=1e-4)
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
