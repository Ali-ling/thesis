"""Game-based supplementary quasi-experiment.

The experiment uses the MIT-licensed ``flappy-bird-gymnasium==0.4.0``
environment with its 12-dimensional structured observation. Game versions are
implemented through the package's supported ``pipe_gap`` and rendering
parameters, while all code/dependencies remain pinned.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import flappy_bird_gymnasium  # noqa: E402,F401
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402


@dataclass(frozen=True)
class GameVersion:
    name: str
    pipe_gap: int
    bird_color: str
    pipe_color: str
    intended_level: str


VERSIONS = {
    "baseline": GameVersion("baseline", 100, "yellow", "green", "reference"),
    "cosmetic": GameVersion("cosmetic", 100, "blue", "red", "low"),
    "gap95": GameVersion("gap95", 95, "yellow", "green", "uncertain"),
    "gap75": GameVersion("gap75", 75, "yellow", "green", "high"),
}


def make_env(version: GameVersion, seed: int) -> Monitor:
    env = gym.make(
        "FlappyBird-v0",
        audio_on=False,
        use_lidar=False,
        normalize_obs=True,
        pipe_gap=version.pipe_gap,
        bird_color=version.bird_color,
        pipe_color=version.pipe_color,
        render_mode=None,
    )
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return Monitor(env)


def train(args: argparse.Namespace) -> None:
    version = VERSIONS[args.version]
    env = make_env(version, args.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / f"{version.name}_seed{args.seed}"
    try:
        model = PPO(
            "MlpPolicy",
            env,
            seed=args.seed,
            n_steps=1024,
            batch_size=256,
            n_epochs=args.ppo_epochs,
            learning_rate=3e-4,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.01,
            verbose=args.verbose,
            device="auto",
        )
        model.learn(total_timesteps=args.timesteps, progress_bar=False)
        model.save(model_path)
        evaluation = evaluate_model(model, version, args.seed + 10_000, args.eval_episodes)
        metadata = {
            "version": version.__dict__,
            "seed": args.seed,
            "timesteps": args.timesteps,
            "ppo_epochs": args.ppo_epochs,
            "evaluation": evaluation,
        }
        (output / f"{version.name}_seed{args.seed}.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(metadata, ensure_ascii=False, indent=2))
    finally:
        env.close()


def evaluate_model(
    model: PPO,
    version: GameVersion,
    seed: int,
    episodes: int,
) -> dict[str, Any]:
    env = make_env(version, seed)
    returns: list[float] = []
    lengths: list[int] = []
    scores: list[float] = []
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            terminated = truncated = False
            episode_return = 0.0
            episode_length = 0
            while not (terminated or truncated):
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, info = env.step(int(action))
                episode_return += float(reward)
                episode_length += 1
            returns.append(episode_return)
            lengths.append(episode_length)
            scores.append(float(episode_length > 0) * float(episode_return))
    finally:
        env.close()
    return {
        "episodes": episodes,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0,
        "mean_length": float(np.mean(lengths)),
        "std_length": float(np.std(lengths, ddof=1)) if len(lengths) > 1 else 0.0,
        "returns": returns,
        "lengths": lengths,
    }


def collect_state_bank(
    model: PPO,
    version: GameVersion,
    seed: int,
    episodes: int,
) -> np.ndarray:
    env = make_env(version, seed)
    states: list[np.ndarray] = []
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            terminated = truncated = False
            while not (terminated or truncated):
                states.append(np.asarray(observation, dtype=np.float64).copy())
                action, _ = model.predict(observation, deterministic=True)
                observation, _, terminated, truncated, _ = env.step(int(action))
    finally:
        env.close()
    return np.asarray(states)


def compare(args: argparse.Namespace) -> None:
    model_dir = Path(args.model_dir)
    baseline_path = model_dir / f"baseline_seed{args.seed}"
    baseline = PPO.load(baseline_path, device="cpu")
    reference_version = VERSIONS["baseline"]
    state_bank = collect_state_bank(
        baseline,
        reference_version,
        args.seed + 20_000,
        args.state_episodes,
    )
    reference_actions = np.asarray(
        [baseline.predict(state, deterministic=True)[0] for state in state_bank],
        dtype=np.int64,
    ).reshape(-1)

    rng = np.random.default_rng(args.seed)
    comparisons: dict[str, Any] = {}
    evaluator_seed = args.seed + 30_000
    reference_eval = evaluate_model(
        baseline,
        reference_version,
        evaluator_seed,
        args.eval_episodes,
    )
    for name, version in VERSIONS.items():
        model = PPO.load(model_dir / f"{name}_seed{args.seed}", device="cpu")
        actions = np.asarray(
            [model.predict(state, deterministic=True)[0] for state in state_bank],
            dtype=np.int64,
        ).reshape(-1)
        disagreement = actions != reference_actions
        bootstrap = []
        for _ in range(args.bootstrap_samples):
            indices = rng.integers(0, disagreement.size, disagreement.size)
            bootstrap.append(float(np.mean(disagreement[indices])))
        evaluation = evaluate_model(
            baseline,
            version,
            evaluator_seed,
            args.eval_episodes,
        )
        comparisons[name] = {
            "version": version.__dict__,
            "state_bank_size": int(disagreement.size),
            "behavioral_action_flip": float(np.mean(disagreement)),
            "behavioral_action_flip_ci_lower": float(
                np.quantile(bootstrap, 0.025)
            ),
            "behavioral_action_flip_ci_upper": float(
                np.quantile(bootstrap, 0.975)
            ),
            "baseline_policy_evaluation_on_version": evaluation,
            "baseline_policy_return_drop_vs_reference": float(
                reference_eval["mean_return"] - evaluation["mean_return"]
            ),
        }

    summary = {
        "game": "flappy-bird-gymnasium==0.4.0",
        "observation": "12-dimensional structured state",
        "reference_version": reference_version.__dict__,
        "reference_evaluation": reference_eval,
        "comparisons": comparisons,
        "interpretation_boundary": (
            "behavioral_action_flip is a policy-level proxy measured on a shared "
            "baseline state bank; it is not a full Q-value or online PPO result."
        ),
    }
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / f"game_version_comparison_seed{args.seed}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def mean_ci(values: np.ndarray) -> tuple[float, float, float]:
    mean = float(np.mean(values))
    if values.size < 2:
        return mean, mean, mean
    half_width = float(
        stats.sem(values, ddof=1) * stats.t.ppf(0.975, values.size - 1)
    )
    return mean, mean - half_width, mean + half_width


def aggregate(args: argparse.Namespace) -> None:
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for version in VERSIONS:
        flips: list[float] = []
        drops: list[float] = []
        for seed in args.seeds:
            path = input_dir / f"game_version_comparison_seed{seed}.json"
            result = json.loads(path.read_text(encoding="utf-8"))
            comparison = result["comparisons"][version]
            flips.append(float(comparison["behavioral_action_flip"]))
            drops.append(float(comparison["baseline_policy_return_drop_vs_reference"]))
        flip_mean, flip_low, flip_high = mean_ci(np.asarray(flips))
        drop_mean, drop_low, drop_high = mean_ci(np.asarray(drops))
        rows.append(
            {
                "version": version,
                "seeds": len(args.seeds),
                "behavioral_action_flip_mean": flip_mean,
                "behavioral_action_flip_ci_lower": flip_low,
                "behavioral_action_flip_ci_upper": flip_high,
                "return_drop_mean": drop_mean,
                "return_drop_ci_lower": drop_low,
                "return_drop_ci_upper": drop_high,
                "per_seed_action_flip": flips,
                "per_seed_return_drop": drops,
            }
        )

    import csv
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    csv_path = output_dir / "version_aggregate.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        flattened = []
        for row in rows:
            flattened.append(
                {
                    key: value
                    for key, value in row.items()
                    if not key.startswith("per_seed_")
                }
            )
        writer = csv.DictWriter(file, fieldnames=list(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)

    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    labels = [row["version"] for row in rows]
    x = np.arange(len(labels))
    for axis, mean_key, low_key, high_key, title in (
        (
            axes[0],
            "behavioral_action_flip_mean",
            "behavioral_action_flip_ci_lower",
            "behavioral_action_flip_ci_upper",
            "Behavioral action flip",
        ),
        (
            axes[1],
            "return_drop_mean",
            "return_drop_ci_lower",
            "return_drop_ci_upper",
            "Baseline-policy return drop",
        ),
    ):
        means = np.asarray([row[mean_key] for row in rows])
        lower = means - np.asarray([row[low_key] for row in rows])
        upper = np.asarray([row[high_key] for row in rows]) - means
        axis.bar(x, means, color=["#8c8c8c", "#4c9f70", "#d5a021", "#c44e52"])
        axis.errorbar(x, means, yerr=np.vstack([lower, upper]), fmt="none", color="black")
        axis.set_xticks(x, labels, rotation=20)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "game_version_effects.png", dpi=180)
    plt.close(figure)

    summary = {
        "game": "flappy-bird-gymnasium==0.4.0",
        "status": "three-seed supplementary pilot",
        "seeds": args.seeds,
        "rows": rows,
        "boundary": (
            "Behavioral action flip is a policy-level proxy on a shared state "
            "bank. The experiment is an external game case study, not a CUSUM "
            "confirmation or an online PPO business result."
        ),
    }
    (output_dir / "aggregate_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def finetune(args: argparse.Namespace) -> None:
    version = VERSIONS[args.version]
    model_dir = Path(args.model_dir)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    baseline_path = model_dir / f"baseline_seed{args.seed}"
    env = make_env(version, args.seed + 40_000)
    try:
        model = PPO.load(baseline_path, device="cpu")
        model.set_env(env)
        model.n_epochs = args.epochs
        updates_before = int(model._n_updates)
        model.learn(
            total_timesteps=args.timesteps,
            reset_num_timesteps=True,
            progress_bar=False,
        )
        updates_after = int(model._n_updates)
        model_path = output / (
            f"finetune_{version.name}_epochs{args.epochs}_seed{args.seed}"
        )
        model.save(model_path)
        evaluation = evaluate_model(model, version, args.seed + 50_000, args.eval_episodes)
        metadata = {
            "version": version.__dict__,
            "seed": args.seed,
            "epochs_per_update": args.epochs,
            "finetune_timesteps": args.timesteps,
            "optimizer_epoch_passes": updates_after - updates_before,
            "evaluation": evaluation,
        }
        (output / (
            f"finetune_{version.name}_epochs{args.epochs}_seed{args.seed}.json"
        )).write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(metadata, ensure_ascii=False, indent=2))
    finally:
        env.close()


def aggregate_finetune(args: argparse.Namespace) -> None:
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    comparisons = (
        ("cosmetic", 6, 3),
        ("gap75", 6, 9),
    )
    rows: list[dict[str, Any]] = []
    for version, low_epochs, high_epochs in comparisons:
        low_values: list[float] = []
        high_values: list[float] = []
        for seed in args.seeds:
            low = json.loads(
                (
                    input_dir
                    / f"finetune_{version}_epochs{low_epochs}_seed{seed}.json"
                ).read_text(encoding="utf-8")
            )
            high = json.loads(
                (
                    input_dir
                    / f"finetune_{version}_epochs{high_epochs}_seed{seed}.json"
                ).read_text(encoding="utf-8")
            )
            low_values.append(float(low["evaluation"]["mean_return"]))
            high_values.append(float(high["evaluation"]["mean_return"]))
        differences = np.asarray(high_values) - np.asarray(low_values)
        difference_mean, difference_low, difference_high = mean_ci(differences)
        rows.append(
            {
                "version": version,
                "baseline_epochs": low_epochs,
                "comparison_epochs": high_epochs,
                "baseline_mean_return": float(np.mean(low_values)),
                "comparison_mean_return": float(np.mean(high_values)),
                "return_difference_mean": difference_mean,
                "return_difference_ci_lower": difference_low,
                "return_difference_ci_upper": difference_high,
                "relative_optimizer_epoch_change": (
                    high_epochs / low_epochs - 1.0
                ),
                "per_seed_baseline": low_values,
                "per_seed_comparison": high_values,
                "per_seed_differences": differences.tolist(),
            }
        )

    import csv

    with (output_dir / "finetune_aggregate.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        flattened = [
            {
                key: value
                for key, value in row.items()
                if not key.startswith("per_seed_")
            }
            for row in rows
        ]
        writer = csv.DictWriter(file, fieldnames=list(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)

    summary = {
        "game": "flappy-bird-gymnasium==0.4.0",
        "status": "three-seed oracle update-budget pilot",
        "seeds": args.seeds,
        "rows": rows,
        "boundary": (
            "Update levels are assigned from the known version design. This is "
            "an oracle update-budget stress test, not a detector confirmation."
        ),
    }
    (output_dir / "finetune_aggregate.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--version", choices=sorted(VERSIONS), required=True)
    train_parser.add_argument("--seed", type=int, default=20273301)
    train_parser.add_argument("--timesteps", type=int, default=100_000)
    train_parser.add_argument("--ppo-epochs", type=int, default=6)
    train_parser.add_argument("--eval-episodes", type=int, default=20)
    train_parser.add_argument("--verbose", type=int, choices=(0, 1), default=0)
    train_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".external/flappy_game_models"),
    )
    train_parser.set_defaults(handler=train)

    compare_parser = subparsers.add_parser("compare")
    compare_parser.add_argument("--seed", type=int, default=20273301)
    compare_parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(".external/flappy_game_models"),
    )
    compare_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/flappy_game_quasi"),
    )
    compare_parser.add_argument("--state-episodes", type=int, default=20)
    compare_parser.add_argument("--eval-episodes", type=int, default=20)
    compare_parser.add_argument("--bootstrap-samples", type=int, default=2000)
    compare_parser.set_defaults(handler=compare)

    aggregate_parser = subparsers.add_parser("aggregate")
    aggregate_parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[20273301, 20273302, 20273303],
    )
    aggregate_parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("results/flappy_game_quasi"),
    )
    aggregate_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/flappy_game_quasi"),
    )
    aggregate_parser.set_defaults(handler=aggregate)

    finetune_parser = subparsers.add_parser("finetune")
    finetune_parser.add_argument("--version", choices=sorted(VERSIONS), required=True)
    finetune_parser.add_argument("--seed", type=int, required=True)
    finetune_parser.add_argument("--epochs", type=int, required=True)
    finetune_parser.add_argument("--timesteps", type=int, default=20_000)
    finetune_parser.add_argument("--eval-episodes", type=int, default=20)
    finetune_parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(".external/flappy_game_models"),
    )
    finetune_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".external/flappy_game_finetune"),
    )
    finetune_parser.set_defaults(handler=finetune)

    finetune_aggregate_parser = subparsers.add_parser("aggregate-finetune")
    finetune_aggregate_parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[20273301, 20273302, 20273303],
    )
    finetune_aggregate_parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(".external/flappy_game_finetune"),
    )
    finetune_aggregate_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/flappy_game_quasi"),
    )
    finetune_aggregate_parser.set_defaults(handler=aggregate_finetune)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
