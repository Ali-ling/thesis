"""Independent Flappy Bird v3 experiment: routed residual adaptation.

The base policy is preserved as a frozen action head. Task adaptation is
carried by a zero-initialized residual adapter, so the baseline route remains
exactly unchanged while the task route can learn physics-version decisions.
"""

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

from flappy_game_v2 import (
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
    policy_action,
    policy_logits,
)


class RoutedResidualHead(torch.nn.Module):
    """Keep a frozen base action head and add a zero-initialized adapter."""

    def __init__(
        self,
        base_head: torch.nn.Linear,
        *,
        hidden_width: int,
    ) -> None:
        super().__init__()
        self.base_head = copy.deepcopy(base_head)
        for parameter in self.base_head.parameters():
            parameter.requires_grad_(False)
        input_width = int(base_head.in_features)
        output_width = int(base_head.out_features)
        self.adapter = torch.nn.Sequential(
            torch.nn.Linear(input_width, hidden_width),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden_width, output_width),
        )
        final_layer = self.adapter[-1]
        assert isinstance(final_layer, torch.nn.Linear)
        torch.nn.init.zeros_(final_layer.weight)
        torch.nn.init.zeros_(final_layer.bias)
        self.route = "baseline"

    def set_route(self, route: str) -> None:
        if route not in {"baseline", "task"}:
            raise ValueError(f"Unknown route: {route}")
        self.route = route

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        base_logits = self.base_head(features)
        if self.route == "baseline":
            return base_logits
        return base_logits + self.adapter(features)

    def adapter_parameters(self):
        return self.adapter.parameters()


def replace_with_residual_head(
    model: PPO,
    *,
    hidden_width: int,
) -> RoutedResidualHead:
    if not isinstance(model.policy.action_net, torch.nn.Linear):
        raise TypeError("Expected a linear action head for Flappy Bird MlpPolicy")
    head = RoutedResidualHead(
        model.policy.action_net,
        hidden_width=hidden_width,
    )
    model.policy.action_net = head
    for parameter in model.policy.parameters():
        parameter.requires_grad_(False)
    for parameter in head.adapter_parameters():
        parameter.requires_grad_(True)
    model.policy.optimizer = torch.optim.Adam(
        [parameter for parameter in model.policy.parameters() if parameter.requires_grad],
        lr=float(model.learning_rate),
        eps=1e-5,
    )
    head.set_route("task")
    return head


def routed_head(model: PPO) -> RoutedResidualHead | None:
    head = model.policy.action_net
    return head if isinstance(head, RoutedResidualHead) else None


def set_route(model: PPO, route: str) -> None:
    head = routed_head(model)
    if head is not None:
        head.set_route(route)


def teacher_target(
    snapshot,
    version,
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


def decision_target_pairs(
    model: PPO,
    observed: list[ObservedSnapshot],
    version,
    *,
    horizon: int,
    margin: float,
    max_pairs: int,
) -> list[tuple[ObservedSnapshot, int]]:
    selected: list[tuple[ObservedSnapshot, int]] = []
    for item in observed:
        teacher = teacher_target(
            item.snapshot,
            version,
            horizon=horizon,
            margin=margin,
        )
        if teacher is None:
            continue
        target_action, _ = teacher
        if target_action != policy_action(model, item.observation):
            selected.append((item, target_action))
        if len(selected) >= max_pairs:
            break
    return selected


def random_target_pairs_exact(
    model: PPO,
    pool: list[ObservedSnapshot],
    version,
    *,
    count: int,
    horizon: int,
    margin: float,
    rng: np.random.Generator,
) -> list[tuple[ObservedSnapshot, int]]:
    if count <= 0:
        return []
    if not pool:
        raise ValueError("Random residual control requires a non-empty snapshot pool")
    replace = count > len(pool)
    indices = rng.choice(len(pool), size=count, replace=replace)
    selected: list[tuple[ObservedSnapshot, int]] = []
    for index in indices:
        item = pool[int(index)]
        teacher = teacher_target(
            item.snapshot,
            version,
            horizon=horizon,
            margin=margin,
        )
        target_action = (
            teacher[0]
            if teacher is not None
            else policy_action(model, item.observation)
        )
        selected.append((item, target_action))
    return selected


def calibrate_residual(
    model: PPO,
    target_pairs: list[tuple[ObservedSnapshot, int]],
    anchor_snapshots: list[ObservedSnapshot],
    *,
    steps: int,
    learning_rate: float,
    anchor_coef: float,
    label_smoothing: float,
) -> dict[str, float]:
    head = routed_head(model)
    if head is None:
        raise TypeError("Residual calibration requires a routed action head")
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
        head.set_route("task")
        before = torch.argmax(policy_logits(model, target_observations), dim=-1)
        before_accuracy = float((before == target_actions).float().mean().cpu())
        head.set_route("baseline")
        reference_probabilities = torch.softmax(
            policy_logits(model, anchor_observations),
            dim=-1,
        )
    parameters = list(head.adapter_parameters())
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    head.set_route("task")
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
    model = PPO.load(base_path, device="cpu")
    baseline_before = evaluate(
        model,
        VERSIONS["baseline"],
        seed=args.adapt_seed + 400,
        episodes=args.eval_episodes,
        use_lidar=False,
        score_limit=None,
    )
    baseline_snapshots = collect_baseline_snapshots(
        model,
        seed=args.adapt_seed + 100,
        episodes=args.snapshot_episodes,
        record_interval=args.record_interval,
        max_snapshots=args.max_snapshots,
    )

    env = make_env(VERSIONS["physics"], args.adapt_seed, use_lidar=False)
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
                VERSIONS["physics"],
                horizon=args.horizon,
                q_margin=args.q_margin,
                bootstrap_samples=args.bootstrap_samples,
                seed=args.adapt_seed + 300 + block,
            )
            local_metrics = {
                "local_steps": 0,
                "target_count": 0,
                "target_accuracy_before": 0.0,
                "target_accuracy_after": 0.0,
                "anchor_kl": 0.0,
            }
            if args.method in {"decision_residual", "random_residual"}:
                set_route(model, "task")
                decision_pairs = decision_target_pairs(
                    model,
                    observed,
                    VERSIONS["physics"],
                    horizon=args.horizon,
                    margin=args.q_margin,
                    max_pairs=args.max_local_pairs,
                )
                if args.method == "decision_residual":
                    target_pairs = decision_pairs
                else:
                    target_pairs = random_target_pairs_exact(
                        model,
                        observed + baseline_snapshots,
                        VERSIONS["physics"],
                        count=len(decision_pairs),
                        horizon=args.horizon,
                        margin=args.q_margin,
                        rng=rng,
                    )
                anchor = baseline_snapshots[
                    : min(args.anchor_samples, len(baseline_snapshots))
                ]
                local_metrics = calibrate_residual(
                    model,
                    target_pairs,
                    anchor,
                    steps=args.local_steps,
                    learning_rate=args.local_learning_rate,
                    anchor_coef=args.anchor_coef,
                    label_smoothing=args.label_smoothing,
                )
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
        physics_after = evaluate(
            model,
            VERSIONS["physics"],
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
            "history": history,
            "baseline_before": baseline_before,
            "baseline_after": baseline_after,
            "baseline_retention": (
                baseline_after["mean_score"] / baseline_before["mean_score"]
                if baseline_before["mean_score"] > 0.0
                else 0.0
            ),
            "physics_after": physics_after,
            "parameters": {
                "blocks": args.blocks,
                "block_steps": args.block_steps,
                "horizon": args.horizon,
                "q_margin": args.q_margin,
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
    train_parser.add_argument("--eval-episodes", type=int, default=30)
    train_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".external/flappy_v3_evidence_models"),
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
        default=Path(".external/flappy_v3_evidence_models"),
    )
    adapt_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".external/flappy_v3_evidence_adapt"),
    )
    adapt_parser.add_argument("--blocks", type=int, default=6)
    adapt_parser.add_argument("--block-steps", type=int, default=2048)
    adapt_parser.add_argument("--record-interval", type=int, default=16)
    adapt_parser.add_argument("--max-snapshots", type=int, default=128)
    adapt_parser.add_argument("--snapshot-episodes", type=int, default=20)
    adapt_parser.add_argument("--horizon", type=int, default=12)
    adapt_parser.add_argument("--q-margin", type=float, default=0.02)
    adapt_parser.add_argument("--bootstrap-samples", type=int, default=500)
    adapt_parser.add_argument("--max-local-pairs", type=int, default=32)
    adapt_parser.add_argument("--local-steps", type=int, default=20)
    adapt_parser.add_argument("--local-learning-rate", type=float, default=1e-4)
    adapt_parser.add_argument("--residual-hidden", type=int, default=64)
    adapt_parser.add_argument("--anchor-samples", type=int, default=16)
    adapt_parser.add_argument("--anchor-coef", type=float, default=1.0)
    adapt_parser.add_argument("--label-smoothing", type=float, default=0.05)
    adapt_parser.add_argument("--eval-episodes", type=int, default=30)
    adapt_parser.set_defaults(handler=adapt)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
