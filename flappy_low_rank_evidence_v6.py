"""Flappy v6: isolated task policy with rank-4 evidence calibration."""

from __future__ import annotations

import argparse
import copy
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
from flappy_game_v2 import VERSIONS, evaluate, make_env
from flappy_local_calibration_v3 import (
    ObservationRecorder,
    ObservedSnapshot,
    collect_baseline_snapshots,
    policy_logits,
)


class LowRankResidualLinear(torch.nn.Module):
    """Frozen actor feature module plus a rank-limited output adapter."""

    def __init__(self, base: torch.nn.Module, *, rank: int) -> None:
        super().__init__()
        self.base = copy.deepcopy(base)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        if isinstance(base, torch.nn.Linear):
            input_width = int(base.in_features)
            output_width = int(base.out_features)
        elif isinstance(base, torch.nn.Sequential):
            linear_layers = [
                module
                for module in base.modules()
                if isinstance(module, torch.nn.Linear)
            ]
            if not linear_layers:
                raise TypeError("Expected at least one Linear layer")
            input_width = int(linear_layers[0].in_features)
            output_width = int(linear_layers[-1].out_features)
        else:
            raise TypeError("Low-rank adapter requires a Linear or Sequential")
        self.down = torch.nn.Linear(input_width, rank, bias=False)
        self.up = torch.nn.Linear(rank, output_width, bias=False)
        torch.nn.init.zeros_(self.up.weight)
        self.adapter_enabled = True

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        output = self.base(values)
        if self.adapter_enabled:
            output = output + self.up(self.down(values))
        return output

    def adapter_parameters(self):
        return list(self.down.parameters()) + list(self.up.parameters())

    def set_adapter_enabled(self, enabled: bool) -> None:
        self.adapter_enabled = bool(enabled)


def install_low_rank_adapter(
    model: PPO,
    *,
    rank: int,
) -> LowRankResidualLinear:
    policy_net = model.policy.mlp_extractor.policy_net
    adapted = LowRankResidualLinear(policy_net, rank=rank)
    model.policy.mlp_extractor.policy_net = adapted
    for parameter in model.policy.parameters():
        parameter.requires_grad_(False)
    for parameter in adapted.adapter_parameters():
        parameter.requires_grad_(True)
    return adapted


def calibrate_adapter(
    model: PPO,
    adapter: LowRankResidualLinear,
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
    adapter.set_adapter_enabled(True)
    with torch.no_grad():
        before = torch.argmax(policy_logits(model, target_observations), dim=-1)
        before_accuracy = float((before == target_actions).float().mean().cpu())
        adapter.set_adapter_enabled(False)
        reference_probabilities = torch.softmax(
            policy_logits(model, anchor_observations),
            dim=-1,
        )
        adapter.set_adapter_enabled(True)

    parameters = adapter.adapter_parameters()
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
        anchor_kl = F.kl_div(
            F.log_softmax(anchor_logits, dim=-1),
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


def train_task(args: argparse.Namespace) -> None:
    task_dir = Path(args.task_dir)
    task_dir.mkdir(parents=True, exist_ok=True)
    base_path = Path(args.model_dir) / f"baseline_seed{args.base_seed}"
    env = make_env(TARGET_VERSION, args.adapt_seed, use_lidar=False)
    try:
        model = PPO.load(base_path, env=env, device="cpu")
        model.set_random_seed(args.adapt_seed)
        model.rollout_buffer.reset()
        for _ in range(args.blocks):
            model.learn(
                total_timesteps=args.block_steps,
                reset_num_timesteps=False,
                progress_bar=False,
            )
        task_path = task_dir / f"task_seed{args.adapt_seed}"
        model.save(task_path)
        result = {
            "base_seed": args.base_seed,
            "adapt_seed": args.adapt_seed,
            "task_path": str(task_path),
            "target_version": TARGET_VERSION.__dict__,
            "blocks": args.blocks,
            "block_steps": args.block_steps,
        }
        (task_dir / f"task_seed{args.adapt_seed}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        env.close()


def evaluate_method(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_path = Path(args.model_dir) / f"baseline_seed{args.base_seed}"
    task_path = Path(args.task_dir) / f"task_seed{args.adapt_seed}"
    baseline_model = PPO.load(base_path, device="cpu")
    task_model = PPO.load(task_path, device="cpu")
    baseline_before = evaluate(
        baseline_model,
        VERSIONS["baseline"],
        seed=args.adapt_seed + 400,
        episodes=args.eval_episodes,
        use_lidar=False,
        score_limit=None,
    )
    baseline_model_for_evaluation = (
        task_model if args.method == "fixed" else baseline_model
    )
    baseline_after = evaluate(
        baseline_model_for_evaluation,
        VERSIONS["baseline"],
        seed=args.adapt_seed + 400,
        episodes=args.eval_episodes,
        use_lidar=False,
        score_limit=None,
    )
    target_after = evaluate(
        task_model,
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
        "history": [],
        "baseline_before": baseline_before,
        "baseline_after": baseline_after,
        "baseline_retention": (
            baseline_after["mean_score"] / baseline_before["mean_score"]
            if baseline_before["mean_score"] > 0.0
            else 0.0
        ),
        "target_after": target_after,
    }
    (output_dir / f"adapt_{args.method}_seed{args.adapt_seed}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def collect_rollout(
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


def calibrate_method(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_path = Path(args.model_dir) / f"baseline_seed{args.base_seed}"
    task_path = Path(args.task_dir) / f"task_seed{args.adapt_seed}"
    baseline_model = PPO.load(base_path, device="cpu")
    baseline_before = evaluate(
        baseline_model,
        VERSIONS["baseline"],
        seed=args.adapt_seed + 400,
        episodes=args.eval_episodes,
        use_lidar=False,
        score_limit=None,
    )
    env = make_env(TARGET_VERSION, args.adapt_seed + 1000, use_lidar=False)
    recorder = ObservationRecorder(
        env,
        record_interval=args.record_interval,
        max_snapshots=args.max_snapshots,
    )
    task_model = PPO.load(task_path, env=recorder, device="cpu")
    task_model.set_random_seed(args.adapt_seed)
    adapter = install_low_rank_adapter(task_model, rank=args.rank)
    rng = np.random.default_rng(args.adapt_seed + 2000)
    history: list[dict[str, Any]] = []
    try:
        for round_index in range(args.rounds):
            observed = collect_rollout(
                task_model,
                recorder,
                steps=args.rollout_steps,
                seed=args.adapt_seed + 3000 + round_index,
            )
            selection_method = (
                "decision_residual"
                if args.method == "decision_lora"
                else "random_residual"
            )
            target_pairs, selection_metrics = exact_target_pairs(
                task_model,
                observed,
                method=selection_method,
                target_count=args.targets_per_round,
                horizon=args.horizon,
                margin=args.q_margin,
                rng=rng,
            )
            anchor = observed[: min(args.anchor_samples, len(observed))]
            calibrated = calibrate_adapter(
                task_model,
                adapter,
                target_pairs,
                anchor,
                steps=args.local_steps,
                learning_rate=args.local_learning_rate,
                anchor_coef=args.anchor_coef,
                label_smoothing=args.label_smoothing,
            )
            history.append(
                {
                    "round": round_index,
                    "snapshots": len(observed),
                    **selection_metrics,
                    **calibrated,
                }
            )

        baseline_after = evaluate(
            baseline_model,
            VERSIONS["baseline"],
            seed=args.adapt_seed + 400,
            episodes=args.eval_episodes,
            use_lidar=False,
            score_limit=None,
        )
        target_after = evaluate(
            task_model,
            TARGET_VERSION,
            seed=args.adapt_seed + 500,
            episodes=args.eval_episodes,
            use_lidar=False,
            score_limit=None,
        )
        task_model.save(
            output_dir / f"adapt_{args.method}_seed{args.adapt_seed}"
        )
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
                "rounds": args.rounds,
                "rollout_steps": args.rollout_steps,
                "targets_per_round": args.targets_per_round,
                "local_steps": args.local_steps,
                "local_learning_rate": args.local_learning_rate,
                "rank": args.rank,
                "anchor_coef": args.anchor_coef,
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
        default=Path(".external/flappy_v6_models"),
    )
    train_parser.set_defaults(handler=train_base)

    task_parser = subparsers.add_parser("train-task")
    task_parser.add_argument("--base-seed", type=int, required=True)
    task_parser.add_argument("--adapt-seed", type=int, required=True)
    task_parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(".external/flappy_v6_models"),
    )
    task_parser.add_argument(
        "--task-dir",
        type=Path,
        default=Path(".external/flappy_v6_tasks"),
    )
    task_parser.add_argument("--blocks", type=int, default=6)
    task_parser.add_argument("--block-steps", type=int, default=2048)
    task_parser.set_defaults(handler=train_task)

    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument(
        "--method",
        choices=("fixed", "isolated"),
        required=True,
    )
    evaluate_parser.add_argument("--base-seed", type=int, required=True)
    evaluate_parser.add_argument("--adapt-seed", type=int, required=True)
    evaluate_parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(".external/flappy_v6_models"),
    )
    evaluate_parser.add_argument(
        "--task-dir",
        type=Path,
        default=Path(".external/flappy_v6_tasks"),
    )
    evaluate_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".external/flappy_v6_adapt"),
    )
    evaluate_parser.add_argument("--eval-episodes", type=int, default=50)
    evaluate_parser.set_defaults(handler=evaluate_method)

    calibrate_parser = subparsers.add_parser("calibrate")
    calibrate_parser.add_argument(
        "--method",
        choices=("decision_lora", "random_lora"),
        required=True,
    )
    calibrate_parser.add_argument("--base-seed", type=int, required=True)
    calibrate_parser.add_argument("--adapt-seed", type=int, required=True)
    calibrate_parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(".external/flappy_v6_models"),
    )
    calibrate_parser.add_argument(
        "--task-dir",
        type=Path,
        default=Path(".external/flappy_v6_tasks"),
    )
    calibrate_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".external/flappy_v6_adapt"),
    )
    calibrate_parser.add_argument("--rounds", type=int, default=6)
    calibrate_parser.add_argument("--rollout-steps", type=int, default=2048)
    calibrate_parser.add_argument("--record-interval", type=int, default=16)
    calibrate_parser.add_argument("--max-snapshots", type=int, default=128)
    calibrate_parser.add_argument("--targets-per-round", type=int, default=32)
    calibrate_parser.add_argument("--local-steps", type=int, default=100)
    calibrate_parser.add_argument(
        "--local-learning-rate",
        type=float,
        default=5e-4,
    )
    calibrate_parser.add_argument("--rank", type=int, default=4)
    calibrate_parser.add_argument("--anchor-samples", type=int, default=16)
    calibrate_parser.add_argument("--anchor-coef", type=float, default=1.0)
    calibrate_parser.add_argument("--label-smoothing", type=float, default=0.05)
    calibrate_parser.add_argument("--horizon", type=int, default=12)
    calibrate_parser.add_argument("--q-margin", type=float, default=0.02)
    calibrate_parser.add_argument("--eval-episodes", type=int, default=50)
    calibrate_parser.set_defaults(handler=calibrate_method)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
