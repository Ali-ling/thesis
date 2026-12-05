"""Decision-targeted local actor calibration on an open-source Flappy Bird game.

The experiment starts from a fresh baseline PPO checkpoint, continues PPO in
the physics version, and compares standard adaptation with the same local actor
calibration applied to either decision-relevant or random snapshots.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import PPO

from flappy_game_v2 import (
    GameSnapshot,
    SnapshotRecorder,
    VERSIONS,
    decision_impact,
    evaluate,
    short_horizon_value,
)


@dataclass(frozen=True)
class ObservedSnapshot:
    observation: np.ndarray
    snapshot: GameSnapshot


class ObservationRecorder(SnapshotRecorder):
    def __init__(
        self,
        env,
        *,
        record_interval: int,
        max_snapshots: int,
    ) -> None:
        super().__init__(
            env,
            record_interval=record_interval,
            max_snapshots=max_snapshots,
        )
        self.observed_snapshots: list[ObservedSnapshot] = []
        self.last_observation: np.ndarray | None = None

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.last_observation = np.asarray(observation, dtype=np.float32).copy()
        return observation, info

    def step(self, action):
        result = self.env.step(action)
        observation = np.asarray(result[0], dtype=np.float32).copy()
        self.last_observation = observation
        self.step_count += 1
        if (
            self.step_count % self.record_interval == 0
            and len(self.observed_snapshots) < self.max_snapshots
        ):
            self.observed_snapshots.append(
                ObservedSnapshot(
                    observation=observation,
                    snapshot=self._capture_snapshot(),
                )
            )
        return result

    def _capture_snapshot(self) -> GameSnapshot:
        raw = self.env.unwrapped
        return GameSnapshot(
            player_x=float(raw._player_x),
            player_y=float(raw._player_y),
            player_vel_y=float(raw._player_vel_y),
            ground_y=float(raw._ground["y"]),
            upper_pipes=tuple(
                (float(pipe["x"]), float(pipe["y"]))
                for pipe in raw._upper_pipes
            ),
            lower_pipes=tuple(
                (float(pipe["x"]), float(pipe["y"]))
                for pipe in raw._lower_pipes
            ),
        )

    def drain_observed_snapshots(self) -> list[ObservedSnapshot]:
        snapshots = self.observed_snapshots
        self.observed_snapshots = []
        return snapshots


def policy_logits(model: PPO, observations: np.ndarray) -> torch.Tensor:
    observation_tensor, _ = model.policy.obs_to_tensor(observations)
    features = model.policy.extract_features(
        observation_tensor,
        model.policy.pi_features_extractor,
    )
    actor_features = model.policy.mlp_extractor.forward_actor(features)
    return model.policy.action_net(actor_features)


def policy_action(model: PPO, observation: np.ndarray) -> int:
    with torch.no_grad():
        logits = policy_logits(model, observation)
        return int(torch.argmax(logits, dim=-1).item())


def teacher_target(
    snapshot: GameSnapshot,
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
    selected = []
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


def random_target_pairs(
    model: PPO,
    observed: list[ObservedSnapshot],
    version,
    *,
    count: int,
    horizon: int,
    margin: float,
    rng: np.random.Generator,
) -> list[tuple[ObservedSnapshot, int]]:
    if count <= 0 or not observed:
        return []
    selected: list[tuple[ObservedSnapshot, int]] = []
    indices = rng.permutation(len(observed))
    for index in indices:
        item = observed[int(index)]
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
        if len(selected) >= count:
            break
    return selected


def calibrate_actor(
    model: PPO,
    reference_model: PPO,
    target_pairs: list[tuple[ObservedSnapshot, int]],
    anchor_snapshots: list[ObservedSnapshot],
    *,
    steps: int,
    learning_rate: float,
    anchor_coef: float,
    label_smoothing: float,
    freeze_policy_net: bool,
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
        reference_anchor_logits = policy_logits(reference_model, anchor_observations)
        reference_anchor_probabilities = torch.softmax(
            reference_anchor_logits,
            dim=-1,
        )
    parameters = list(model.policy.action_net.parameters())
    if not freeze_policy_net:
        parameters = (
            list(model.policy.mlp_extractor.policy_net.parameters())
            + parameters
        )
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    anchor_kl_value = 0.0
    model.policy.set_training_mode(True)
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
            reference_anchor_probabilities,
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
    model.policy.set_training_mode(True)
    return {
        "local_steps": steps,
        "target_count": len(target_pairs),
        "target_accuracy_before": before_accuracy,
        "target_accuracy_after": after_accuracy,
        "anchor_kl": anchor_kl_value,
    }


def collect_baseline_snapshots(
    model: PPO,
    *,
    seed: int,
    episodes: int,
    record_interval: int,
    max_snapshots: int,
) -> list[ObservedSnapshot]:
    from flappy_game_v2 import make_env

    env = make_env(VERSIONS["baseline"], seed, use_lidar=False)
    recorder = ObservationRecorder(
        env,
        record_interval=record_interval,
        max_snapshots=max_snapshots,
    )
    output: list[ObservedSnapshot] = []
    try:
        for episode in range(episodes):
            observation, _ = recorder.reset(seed=seed + episode)
            terminated = truncated = False
            while not (terminated or truncated):
                action, _ = model.predict(observation, deterministic=True)
                observation, _, terminated, truncated, _ = recorder.step(
                    int(action)
                )
                if recorder.observed_snapshots:
                    output.extend(recorder.observed_snapshots)
                    recorder.observed_snapshots = []
                    if len(output) >= max_snapshots:
                        return output[:max_snapshots]
    finally:
        env.close()
    return output


def run(args: argparse.Namespace) -> None:
    from flappy_game_v2 import make_env

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_path = Path(args.model_dir) / f"baseline_seed{args.base_seed}"
    reference_model = PPO.load(base_path, device="cpu")
    baseline_snapshots = collect_baseline_snapshots(
        reference_model,
        seed=args.adapt_seed + 100,
        episodes=args.snapshot_episodes,
        record_interval=args.record_interval,
        max_snapshots=args.max_snapshots,
    )

    env = make_env(
        VERSIONS["physics"],
        args.adapt_seed,
        use_lidar=False,
    )
    recorder = ObservationRecorder(
        env,
        record_interval=args.record_interval,
        max_snapshots=args.max_snapshots,
    )
    model = PPO.load(
        base_path,
        env=recorder,
        device="cpu",
    )
    model.set_random_seed(args.adapt_seed)
    model.rollout_buffer.reset()
    rng = np.random.default_rng(args.adapt_seed + 200)
    history = []
    for block in range(args.blocks):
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
        if args.method in {"decision_local", "random_local"}:
            target_pairs = decision_target_pairs(
                model,
                observed,
                VERSIONS["physics"],
                horizon=args.horizon,
                margin=args.q_margin,
                max_pairs=args.max_local_pairs,
            )
            if args.method == "random_local":
                pool = observed + baseline_snapshots
                target_pairs = random_target_pairs(
                    model,
                    pool,
                    VERSIONS["physics"],
                    count=len(target_pairs),
                    horizon=args.horizon,
                    margin=args.q_margin,
                    rng=rng,
                )
            anchor = baseline_snapshots[: min(args.anchor_samples, len(baseline_snapshots))]
            local_metrics = calibrate_actor(
                model,
                reference_model,
                target_pairs,
                anchor,
                steps=args.local_steps,
                learning_rate=args.local_learning_rate,
                anchor_coef=args.anchor_coef,
                label_smoothing=args.label_smoothing,
                freeze_policy_net=args.freeze_policy_net,
            )
        history.append(
            {
                "block": block,
                "snapshots": len(snapshots),
                "decision_impact": impact,
                **local_metrics,
            }
        )

    baseline_eval = evaluate(
        model,
        VERSIONS["baseline"],
        seed=args.adapt_seed + 400,
        episodes=args.eval_episodes,
        use_lidar=False,
        score_limit=None,
    )
    physics_eval = evaluate(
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
        "baseline_evaluation": baseline_eval,
        "physics_evaluation": physics_eval,
        "parameters": {
            "blocks": args.blocks,
            "block_steps": args.block_steps,
            "horizon": args.horizon,
            "q_margin": args.q_margin,
            "local_steps": args.local_steps,
            "local_learning_rate": args.local_learning_rate,
            "anchor_coef": args.anchor_coef,
            "label_smoothing": args.label_smoothing,
        },
    }
    (output_dir / f"adapt_{args.method}_seed{args.adapt_seed}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    env.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=("fixed", "decision_local", "random_local"),
        required=True,
    )
    parser.add_argument("--base-seed", type=int, required=True)
    parser.add_argument("--adapt-seed", type=int, required=True)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(".external/flappy_v3_local_models"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".external/flappy_v3_local_adapt"),
    )
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--block-steps", type=int, default=2048)
    parser.add_argument("--record-interval", type=int, default=16)
    parser.add_argument("--max-snapshots", type=int, default=128)
    parser.add_argument("--snapshot-episodes", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--q-margin", type=float, default=0.02)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--max-local-pairs", type=int, default=32)
    parser.add_argument("--local-steps", type=int, default=20)
    parser.add_argument("--local-learning-rate", type=float, default=1e-4)
    parser.add_argument("--anchor-samples", type=int, default=16)
    parser.add_argument("--anchor-coef", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--freeze-policy-net", action="store_true")
    parser.add_argument("--eval-episodes", type=int, default=10)
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
