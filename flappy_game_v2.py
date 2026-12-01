"""Second-stage Flappy Bird supplementary experiment.

This script improves the first-stage game pilot by:
* training a more competent reference PPO policy;
* evaluating stronger and mechanistically different version changes;
* estimating short-horizon action values from actual game-engine snapshots;
* exposing decision-impact intervals for a later CUSUM/scheduler integration.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from dataclasses import asdict, dataclass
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

from flappy_bird_gymnasium.envs import flappy_bird_env as engine  # noqa: E402
from flappy_bird_gymnasium.envs import constants as engine_constants  # noqa: E402


BASE_ACC_Y = float(engine_constants.PLAYER_ACC_Y)
BASE_FLAP_ACC = float(engine_constants.PLAYER_FLAP_ACC)


@dataclass(frozen=True)
class RuleVersion:
    name: str
    pipe_gap: int
    gravity_scale: float = 1.0
    flap_scale: float = 1.0
    bird_color: str = "yellow"
    pipe_color: str = "green"

    @property
    def gravity(self) -> float:
        return BASE_ACC_Y * self.gravity_scale

    @property
    def flap_acc(self) -> float:
        return BASE_FLAP_ACC * self.flap_scale


VERSIONS: dict[str, RuleVersion] = {
    "baseline": RuleVersion("baseline", 100),
    "cosmetic": RuleVersion(
        "cosmetic",
        100,
        bird_color="blue",
        pipe_color="red",
    ),
    "gap92": RuleVersion("gap92", 92),
    "physics": RuleVersion(
        "physics",
        90,
        gravity_scale=1.10,
        flap_scale=0.95,
    ),
    "severe": RuleVersion(
        "severe",
        70,
        gravity_scale=1.25,
        flap_scale=0.80,
    ),
}


ADAPTATION_SCHEDULE = [
    (VERSIONS["baseline"], 4),
    (VERSIONS["cosmetic"], 2),
    (VERSIONS["baseline"], 2),
    (VERSIONS["gap92"], 3),
    (VERSIONS["baseline"], 2),
    (VERSIONS["physics"], 5),
]


@dataclass(frozen=True)
class SchedulerConfig:
    name: str
    epochs: int
    learning_rate: float
    entropy_coefficient: float
    clip_range: float


MID_SCHEDULER = SchedulerConfig("mid", 6, 3e-4, 0.01, 0.20)
LOW_SCHEDULER = SchedulerConfig("low", 3, 3e-4, 0.01, 0.20)
HIGH_SCHEDULER = SchedulerConfig("high", 9, 4e-4, 0.015, 0.22)


@dataclass
class GameSnapshot:
    player_x: float
    player_y: float
    player_vel_y: float
    ground_y: float
    upper_pipes: tuple[tuple[float, float], ...]
    lower_pipes: tuple[tuple[float, float], ...]


class SnapshotRecorder(gym.Wrapper):
    """Record lightweight game states while preserving normal Gymnasium stepping."""

    def __init__(
        self,
        env: gym.Env,
        *,
        record_interval: int,
        max_snapshots: int,
    ) -> None:
        super().__init__(env)
        self.record_interval = record_interval
        self.max_snapshots = max_snapshots
        self.step_count = 0
        self.snapshots: list[GameSnapshot] = []

    def set_version(self, version: RuleVersion) -> None:
        set_live_version(self.env, version)

    def drain_snapshots(self) -> list[GameSnapshot]:
        snapshots = self.snapshots
        self.snapshots = []
        return snapshots

    def step(self, action):
        result = self.env.step(action)
        self.step_count += 1
        if (
            self.step_count % self.record_interval == 0
            and len(self.snapshots) < self.max_snapshots
        ):
            self.snapshots.append(capture_snapshot(self.env))
        return result


def configure_engine(version: RuleVersion) -> None:
    engine.PLAYER_ACC_Y = version.gravity
    engine.PLAYER_FLAP_ACC = version.flap_acc


def make_env(
    version: RuleVersion,
    seed: int,
    *,
    use_lidar: bool,
    score_limit: int | None = None,
) -> gym.Env:
    configure_engine(version)
    env = gym.make(
        "FlappyBird-v0",
        audio_on=False,
        use_lidar=use_lidar,
        normalize_obs=True,
        pipe_gap=version.pipe_gap,
        bird_color=version.bird_color,
        pipe_color=version.pipe_color,
        score_limit=score_limit,
        render_mode=None,
    )
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return Monitor(env)


def set_live_version(env: gym.Env, version: RuleVersion) -> None:
    raw = env.unwrapped
    configure_engine(version)
    raw._pipe_gap = version.pipe_gap


def capture_snapshot(env: gym.Env) -> GameSnapshot:
    raw = env.unwrapped
    return GameSnapshot(
        player_x=float(raw._player_x),
        player_y=float(raw._player_y),
        player_vel_y=float(raw._player_vel_y),
        ground_y=float(raw._ground["y"]),
        upper_pipes=tuple(
            (float(pipe["x"]), float(pipe["y"])) for pipe in raw._upper_pipes
        ),
        lower_pipes=tuple(
            (float(pipe["x"]), float(pipe["y"])) for pipe in raw._lower_pipes
        ),
    )


def _pipes_for_version(
    snapshot: GameSnapshot,
    version: RuleVersion,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    upper = [[x, y] for x, y in snapshot.upper_pipes]
    lower = []
    for x, _ in snapshot.lower_pipes:
        idx = len(lower)
        upper_y = upper[idx][1]
        lower.append(
            [x, upper_y + engine_constants.PIPE_HEIGHT + float(version.pipe_gap)]
        )
    return upper, lower


def _heuristic_action(
    player_y: float,
    player_vel_y: float,
    upper: list[tuple[float, float]],
    lower: list[tuple[float, float]],
) -> int:
    x = np.asarray([pipe[0] for pipe in upper])
    next_idx = int(np.argmin(np.where(x >= -engine_constants.PIPE_WIDTH, x, 1e9)))
    gap_center = (upper[next_idx][1] + engine_constants.PIPE_HEIGHT + lower[next_idx][1]) / 2
    target_y = gap_center - engine_constants.PLAYER_HEIGHT / 2
    return int(
        player_y > target_y + 6.0
        or (player_vel_y > 2.0 and player_y > target_y - 14.0)
    )


def short_horizon_value(
    snapshot: GameSnapshot,
    version: RuleVersion,
    first_action: int,
    *,
    horizon: int = 12,
    gamma: float = 0.99,
) -> float:
    """Evaluate one action followed by a fixed heuristic continuation."""
    player_y = snapshot.player_y
    player_vel = snapshot.player_vel_y
    ground_y = snapshot.ground_y
    upper, lower = _pipes_for_version(snapshot, version)
    total = 0.0
    discount = 1.0
    action = int(first_action)
    for _ in range(horizon):
        flapped = False
        reward = 0.0
        if action == 1 and player_y > -2 * engine_constants.PLAYER_HEIGHT:
            player_vel = version.flap_acc
            flapped = True

        player_mid = snapshot.player_x + engine_constants.PLAYER_WIDTH / 2
        for pipe_x, _ in upper:
            pipe_mid = pipe_x + engine_constants.PIPE_WIDTH / 2
            if pipe_mid <= player_mid < pipe_mid + 4:
                reward = 1.0

        if player_vel < engine_constants.PLAYER_MAX_VEL_Y and not flapped:
            player_vel += version.gravity
        player_vel = float(
            np.clip(
                player_vel,
                -engine_constants.PLAYER_MAX_VEL_Y,
                engine_constants.PLAYER_MAX_VEL_Y,
            )
        )
        player_y += min(
            player_vel,
            ground_y - player_y - engine_constants.PLAYER_HEIGHT,
        )

        for pipe in upper:
            pipe[0] += engine_constants.PIPE_VEL_X
        for pipe in lower:
            pipe[0] += engine_constants.PIPE_VEL_X

        if player_y < 0:
            reward = -0.5
        crashed = player_y + engine_constants.PLAYER_HEIGHT >= ground_y - 1
        if not crashed:
            left = snapshot.player_x
            right = left + engine_constants.PLAYER_WIDTH
            top = player_y
            bottom = top + engine_constants.PLAYER_HEIGHT
            for (up_x, up_y), (low_x, low_y) in zip(upper, lower):
                if right > up_x and left < up_x + engine_constants.PIPE_WIDTH:
                    if (
                        top < up_y + engine_constants.PIPE_HEIGHT
                        or bottom > low_y
                    ):
                        crashed = True
                        break
        if crashed:
            reward = -1.0
        elif reward == 0.0:
            reward = 0.1

        total += discount * reward
        if crashed:
            break
        discount *= gamma
        action = _heuristic_action(player_y, player_vel, upper, lower)
    return float(total)


def decision_impact(
    snapshots: list[GameSnapshot],
    reference: RuleVersion,
    current: RuleVersion,
    *,
    horizon: int = 12,
    q_margin: float = 0.02,
    bootstrap_samples: int = 2000,
    seed: int = 20273401,
) -> dict[str, Any]:
    flips: list[float] = []
    unresolved: list[float] = []
    q_differences: list[float] = []
    for snapshot in snapshots:
        current_values = [
            short_horizon_value(snapshot, current, action, horizon=horizon)
            for action in (0, 1)
        ]
        reference_values = [
            short_horizon_value(snapshot, reference, action, horizon=horizon)
            for action in (0, 1)
        ]
        current_difference = abs(current_values[0] - current_values[1])
        reference_difference = abs(reference_values[0] - reference_values[1])
        unresolved.append(
            float(
                current_difference < q_margin
                or reference_difference < q_margin
            )
        )
        current_action = int(np.argmax(current_values))
        reference_action = int(np.argmax(reference_values))
        flips.append(float(current_action != reference_action))
        q_differences.append(
            float(
                max(current_values)
                - reference_values[current_action]
            )
        )
    flip_values = np.asarray(flips)
    unresolved_values = np.asarray(unresolved)
    rng = np.random.default_rng(seed)
    bootstrap = []
    for _ in range(bootstrap_samples):
        indices = rng.integers(0, flip_values.size, flip_values.size)
        bootstrap.append(float(np.mean(flip_values[indices])))
    return {
        "reference_version": reference.name,
        "current_version": current.name,
        "snapshot_count": len(snapshots),
        "impact": float(np.mean(flip_values)),
        "impact_ci_lower": float(np.quantile(bootstrap, 0.025)),
        "impact_ci_upper": float(np.quantile(bootstrap, 0.975)),
        "unresolved_mass": float(np.mean(unresolved_values)),
        "mean_q_gain_of_current_action": float(np.mean(q_differences)),
        "changed_snapshots": int(np.sum(flip_values)),
    }


def evaluate(
    model: PPO,
    version: RuleVersion,
    *,
    seed: int,
    episodes: int,
    use_lidar: bool,
    score_limit: int | None,
) -> dict[str, Any]:
    env = make_env(
        version,
        seed,
        use_lidar=use_lidar,
        score_limit=score_limit,
    )
    scores: list[float] = []
    lengths: list[int] = []
    returns: list[float] = []
    try:
        for episode in range(episodes):
            observation, info = env.reset(seed=seed + episode)
            terminated = truncated = False
            episode_return = 0.0
            episode_length = 0
            while not (terminated or truncated):
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, info = env.step(
                    int(action)
                )
                episode_return += float(reward)
                episode_length += 1
            scores.append(float(info.get("score", 0)))
            lengths.append(episode_length)
            returns.append(episode_return)
    finally:
        env.close()
    return {
        "episodes": episodes,
        "mean_score": float(np.mean(scores)),
        "std_score": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        "score_at_least_one_rate": float(np.mean(np.asarray(scores) >= 1)),
        "mean_length": float(np.mean(lengths)),
        "mean_return": float(np.mean(returns)),
        "scores": scores,
        "lengths": lengths,
        "returns": returns,
    }


def collect_snapshots(
    model: PPO,
    version: RuleVersion,
    *,
    seed: int,
    episodes: int,
    record_interval: int,
    max_snapshots: int,
    use_lidar: bool,
) -> list[GameSnapshot]:
    env = make_env(version, seed, use_lidar=use_lidar)
    snapshots: list[GameSnapshot] = []
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            terminated = truncated = False
            step = 0
            while not (terminated or truncated):
                raw = env.unwrapped
                first_x = min(pipe["x"] for pipe in raw._upper_pipes)
                if step % record_interval == 0 and first_x > -4:
                    snapshots.append(capture_snapshot(env))
                    if len(snapshots) >= max_snapshots:
                        return snapshots
                action, _ = model.predict(observation, deterministic=True)
                observation, _, terminated, truncated, _ = env.step(int(action))
                step += 1
    finally:
        env.close()
    return snapshots


def train_base(args: argparse.Namespace) -> None:
    version = VERSIONS["baseline"]
    env = make_env(
        version,
        args.seed,
        use_lidar=args.use_lidar,
        score_limit=args.score_limit,
    )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    stem = f"baseline_seed{args.seed}"
    try:
        model = PPO(
            "MlpPolicy",
            env,
            seed=args.seed,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=6,
            learning_rate=3e-4,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.01,
            clip_range=0.2,
            verbose=args.verbose,
            device="auto",
        )
        model.learn(total_timesteps=args.timesteps, progress_bar=False)
        model.save(output / stem)
        metrics = evaluate(
            model,
            version,
            seed=args.seed + 10_000,
            episodes=args.eval_episodes,
            use_lidar=args.use_lidar,
            score_limit=args.score_limit,
        )
        result = {
            "seed": args.seed,
            "timesteps": args.timesteps,
            "use_lidar": args.use_lidar,
            "n_steps": args.n_steps,
            "batch_size": args.batch_size,
            "evaluation": metrics,
        }
        (output / f"{stem}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        env.close()


def evaluate_versions(args: argparse.Namespace) -> None:
    model = PPO.load(
        Path(args.model_dir) / f"baseline_seed{args.seed}",
        device="cpu",
    )
    snapshots = collect_snapshots(
        model,
        VERSIONS["baseline"],
        seed=args.seed + 20_000,
        episodes=args.snapshot_episodes,
        record_interval=args.record_interval,
        max_snapshots=args.max_snapshots,
        use_lidar=args.use_lidar,
    )
    reference = VERSIONS["baseline"]
    result: dict[str, Any] = {
        "seed": args.seed,
        "snapshot_count": len(snapshots),
        "versions": {},
    }
    for name, version in VERSIONS.items():
        configure_engine(version)
        impact = decision_impact(
            snapshots,
            reference,
            version,
            horizon=args.horizon,
            q_margin=args.q_margin,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed + 30_000,
        )
        evaluation = evaluate(
            model,
            version,
            seed=args.seed + 40_000,
            episodes=args.eval_episodes,
            use_lidar=args.use_lidar,
            score_limit=args.score_limit,
        )
        result["versions"][name] = {
            "rule_version": asdict(version),
            "decision_impact": impact,
            "baseline_policy_evaluation": evaluation,
        }
    configure_engine(reference)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / f"version_impact_seed{args.seed}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _evidence_level(
    impact: dict[str, Any],
    *,
    delta0: float,
    delta1: float,
) -> str:
    if impact["impact_ci_upper"] <= delta0:
        return "low"
    if impact["impact_ci_lower"] >= delta1:
        return "high"
    return "uncertain"


def _apply_scheduler(model: PPO, config: SchedulerConfig) -> None:
    model.n_epochs = config.epochs
    model.learning_rate = config.learning_rate
    model.ent_coef = config.entropy_coefficient
    model.clip_range = lambda _: config.clip_range


def run_adaptation(args: argparse.Namespace) -> None:
    model_dir = Path(args.model_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_env = gym.make(
        "FlappyBird-v0",
        audio_on=False,
        use_lidar=args.use_lidar,
        normalize_obs=True,
        pipe_gap=100,
        render_mode=None,
    )
    recorder = SnapshotRecorder(
        base_env,
        record_interval=args.record_interval,
        max_snapshots=args.max_snapshots,
    )
    env = Monitor(recorder)
    env.reset(seed=args.seed + 50_000)
    model = PPO.load(
        model_dir / f"baseline_seed{args.seed}",
        env=env,
        device="cpu",
    )
    model.n_steps = args.block_steps
    model.batch_size = min(args.batch_size, args.block_steps)
    current_scheduler = MID_SCHEDULER
    _apply_scheduler(model, current_scheduler)
    cusum = 0.0
    alarms = 0
    history: list[dict[str, Any]] = []
    global_block = 0
    try:
        for version, block_count in ADAPTATION_SCHEDULE:
            for _ in range(block_count):
                recorder.set_version(version)
                _apply_scheduler(model, current_scheduler)
                model.learn(
                    total_timesteps=args.block_steps,
                    reset_num_timesteps=False,
                    progress_bar=False,
                )
                snapshots = recorder.drain_snapshots()
                impact = decision_impact(
                    snapshots,
                    VERSIONS["baseline"],
                    version,
                    horizon=args.horizon,
                    q_margin=args.q_margin,
                    bootstrap_samples=args.bootstrap_samples,
                    seed=args.seed + 60_000 + global_block,
                )
                level = _evidence_level(
                    impact,
                    delta0=args.delta0,
                    delta1=args.delta1,
                )
                cusum = max(0.0, cusum + impact["impact_ci_lower"] - args.allowance)
                alarm = cusum >= args.threshold
                if alarm:
                    alarms += 1
                    cusum = 0.0
                next_scheduler = current_scheduler
                if args.method == "adaptive":
                    if alarm or level == "high":
                        next_scheduler = HIGH_SCHEDULER
                    elif level == "low":
                        next_scheduler = LOW_SCHEDULER
                    else:
                        next_scheduler = MID_SCHEDULER
                history.append(
                    {
                        "block": global_block,
                        "version": version.name,
                        "snapshots": len(snapshots),
                        "decision_impact": impact,
                        "evidence": level,
                        "cusum": cusum,
                        "alarm": bool(alarm),
                        "used_scheduler": asdict(current_scheduler),
                        "next_scheduler": next_scheduler.name,
                    }
                )
                current_scheduler = next_scheduler
                global_block += 1

        final_eval = evaluate(
            model,
            VERSIONS["physics"],
            seed=args.seed + 70_000,
            episodes=args.eval_episodes,
            use_lidar=args.use_lidar,
            score_limit=args.score_limit,
        )
        stem = f"adapt_{args.method}_seed{args.seed}"
        model.save(output_dir / stem)
        result = {
            "seed": args.seed,
            "method": args.method,
            "block_steps": args.block_steps,
            "schedule": [
                {"version": version.name, "blocks": blocks}
                for version, blocks in ADAPTATION_SCHEDULE
            ],
            "delta0": args.delta0,
            "delta1": args.delta1,
            "allowance": args.allowance,
            "threshold": args.threshold,
            "alarms": alarms,
            "history": history,
            "final_evaluation": final_eval,
        }
        (output_dir / f"{stem}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        env.close()


def _mean_ci(values: list[float]) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(array))
    if array.size < 2:
        return mean, mean, mean
    half = float(stats.sem(array) * stats.t.ppf(0.975, array.size - 1))
    return mean, mean - half, mean + half


def aggregate_confirm(args: argparse.Namespace) -> None:
    model_dir = Path(args.model_dir)
    impact_dir = Path(args.impact_dir)
    adaptation_dir = Path(args.adaptation_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.seed_start, args.seed_end + 1))

    competence: list[float] = []
    pass_rates: list[float] = []
    impacts: dict[str, list[float]] = {
        name: [] for name in ("baseline", "cosmetic", "gap92", "physics", "severe")
    }
    version_scores: dict[str, list[float]] = {
        name: [] for name in ("baseline", "cosmetic", "gap92", "physics", "severe")
    }
    adaptation_rows: list[dict[str, Any]] = []

    for seed in seeds:
        baseline = json.loads(
            (model_dir / f"baseline_seed{seed}.json").read_text(encoding="utf-8")
        )
        competence.append(float(baseline["evaluation"]["mean_score"]))
        pass_rates.append(float(baseline["evaluation"]["score_at_least_one_rate"]))

        version_result = json.loads(
            (impact_dir / f"version_impact_seed{seed}.json").read_text(
                encoding="utf-8"
            )
        )
        for version in impacts:
            item = version_result["versions"][version]
            impacts[version].append(float(item["decision_impact"]["impact"]))
            version_scores[version].append(
                float(item["baseline_policy_evaluation"]["mean_score"])
            )

        fixed = json.loads(
            (adaptation_dir / f"adapt_fixed_seed{seed}.json").read_text(
                encoding="utf-8"
            )
        )
        adaptive = json.loads(
            (adaptation_dir / f"adapt_adaptive_seed{seed}.json").read_text(
                encoding="utf-8"
            )
        )
        fixed_epochs = sum(
            int(block["used_scheduler"]["epochs"]) for block in fixed["history"]
        )
        adaptive_epochs = sum(
            int(block["used_scheduler"]["epochs"])
            for block in adaptive["history"]
        )
        pre_alarms = sum(
            bool(block["alarm"]) for block in adaptive["history"] if block["block"] < 8
        )
        gap_blocks = [
            block for block in adaptive["history"] if 8 <= block["block"] <= 10
        ]
        physics_blocks = [
            block for block in adaptive["history"] if 13 <= block["block"] <= 17
        ]
        gap_alarm_blocks = [
            int(block["block"]) for block in gap_blocks if block["alarm"]
        ]
        physics_alarm_blocks = [
            int(block["block"]) for block in physics_blocks if block["alarm"]
        ]
        adaptation_rows.append(
            {
                "seed": seed,
                "fixed_score": float(fixed["final_evaluation"]["mean_score"]),
                "adaptive_score": float(adaptive["final_evaluation"]["mean_score"]),
                "score_difference": float(
                    adaptive["final_evaluation"]["mean_score"]
                    - fixed["final_evaluation"]["mean_score"]
                ),
                "fixed_epoch_passes": fixed_epochs,
                "adaptive_epoch_passes": adaptive_epochs,
                "epoch_change": adaptive_epochs / fixed_epochs - 1.0,
                "pre_change_alarms": pre_alarms,
                "gap_alarm_blocks": gap_alarm_blocks,
                "gap_detected": bool(gap_alarm_blocks),
                "physics_alarm_blocks": physics_alarm_blocks,
                "physics_detected": bool(physics_alarm_blocks),
            }
        )

    version_rows = []
    for version in impacts:
        mean, lower, upper = _mean_ci(impacts[version])
        score, score_lower, score_upper = _mean_ci(version_scores[version])
        version_rows.append(
            {
                "version": version,
                "impact_mean": mean,
                "impact_ci_lower": lower,
                "impact_ci_upper": upper,
                "mean_score": score,
                "score_ci_lower": score_lower,
                "score_ci_upper": score_upper,
            }
        )

    fixed_scores = [row["fixed_score"] for row in adaptation_rows]
    adaptive_scores = [row["adaptive_score"] for row in adaptation_rows]
    differences = [row["score_difference"] for row in adaptation_rows]
    difference_mean, difference_lower, difference_upper = _mean_ci(differences)
    fixed_epochs = [row["fixed_epoch_passes"] for row in adaptation_rows]
    adaptive_epochs = [row["adaptive_epoch_passes"] for row in adaptation_rows]
    summary = {
        "status": "independent confirmation",
        "seeds": seeds,
        "baseline_competence": {
            "mean_score": float(np.mean(competence)),
            "min_score": float(np.min(competence)),
            "mean_pass_at_least_one": float(np.mean(pass_rates)),
            "min_pass_at_least_one": float(np.min(pass_rates)),
        },
        "version_impacts": version_rows,
        "adaptation": {
            "fixed_score_mean": float(np.mean(fixed_scores)),
            "adaptive_score_mean": float(np.mean(adaptive_scores)),
            "paired_score_difference": difference_mean,
            "paired_score_difference_ci_lower": difference_lower,
            "paired_score_difference_ci_upper": difference_upper,
            "fixed_epoch_passes_mean": float(np.mean(fixed_epochs)),
            "adaptive_epoch_passes_mean": float(np.mean(adaptive_epochs)),
            "mean_epoch_change": float(
                np.mean(adaptive_epochs) / np.mean(fixed_epochs) - 1.0
            ),
            "pre_change_alarm_seed_rate": float(
                np.mean([row["pre_change_alarms"] > 0 for row in adaptation_rows])
            ),
            "gap_detection_rate": float(
                np.mean([row["gap_detected"] for row in adaptation_rows])
            ),
            "physics_detection_rate": float(
                np.mean([row["physics_detected"] for row in adaptation_rows])
            ),
        },
        "per_seed": adaptation_rows,
        "boundary": (
            "The action-value proxy is a 12-step game-engine estimate, not "
            "infinite-horizon Q*. The scheduler test uses a controlled version "
            "sequence and is not a real platform deployment."
        ),
    }

    import csv
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (output_dir / "version_impacts.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(version_rows[0]))
        writer.writeheader()
        writer.writerows(version_rows)
    with (output_dir / "adaptation_pairs.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(adaptation_rows[0]))
        writer.writeheader()
        writer.writerows(adaptation_rows)
    (output_dir / "confirm_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    labels = [row["version"] for row in version_rows]
    x = np.arange(len(labels))
    means = np.asarray([row["impact_mean"] for row in version_rows])
    lower = means - np.asarray([row["impact_ci_lower"] for row in version_rows])
    upper = np.asarray([row["impact_ci_upper"] for row in version_rows]) - means
    axes[0].bar(x, means, color=["#888888", "#4c9f70", "#d5a021", "#c44e52", "#7f3c8d"])
    axes[0].errorbar(x, means, yerr=np.vstack([lower, upper]), fmt="none", color="black")
    axes[0].set_xticks(x, labels, rotation=20)
    axes[0].set_title("Engine action-value impact")
    axes[0].grid(axis="y", alpha=0.25)

    for fixed_score, adaptive_score in zip(fixed_scores, adaptive_scores):
        axes[1].plot([0, 1], [fixed_score, adaptive_score], color="#777777", alpha=0.55)
    axes[1].scatter(np.zeros(len(fixed_scores)), fixed_scores, color="#4c72b0")
    axes[1].scatter(np.ones(len(adaptive_scores)), adaptive_scores, color="#dd8452")
    axes[1].set_xticks([0, 1], ["fixed", "adaptive"])
    axes[1].set_title("Final score: paired seeds")
    axes[1].grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "confirm_summary.png", dpi=180)
    plt.close(figure)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train-base")
    train_parser.add_argument("--seed", type=int, required=True)
    train_parser.add_argument("--timesteps", type=int, default=200_000)
    train_parser.add_argument("--n-steps", type=int, default=2048)
    train_parser.add_argument("--batch-size", type=int, default=256)
    train_parser.add_argument("--eval-episodes", type=int, default=30)
    train_parser.add_argument("--score-limit", type=int, default=None)
    train_parser.add_argument("--verbose", type=int, choices=(0, 1), default=0)
    train_parser.add_argument("--use-lidar", action="store_true")
    train_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".external/flappy_v2_models"),
    )
    train_parser.set_defaults(handler=train_base)

    version_parser = subparsers.add_parser("evaluate-versions")
    version_parser.add_argument("--seed", type=int, required=True)
    version_parser.add_argument("--snapshot-episodes", type=int, default=20)
    version_parser.add_argument("--record-interval", type=int, default=8)
    version_parser.add_argument("--max-snapshots", type=int, default=256)
    version_parser.add_argument("--horizon", type=int, default=12)
    version_parser.add_argument("--q-margin", type=float, default=0.02)
    version_parser.add_argument("--bootstrap-samples", type=int, default=2000)
    version_parser.add_argument("--eval-episodes", type=int, default=30)
    version_parser.add_argument("--score-limit", type=int, default=None)
    version_parser.add_argument("--use-lidar", action="store_true")
    version_parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(".external/flappy_v2_models"),
    )
    version_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/flappy_game_v2_dev"),
    )
    version_parser.set_defaults(handler=evaluate_versions)

    adaptation_parser = subparsers.add_parser("adapt")
    adaptation_parser.add_argument("--seed", type=int, required=True)
    adaptation_parser.add_argument(
        "--method",
        choices=("fixed", "adaptive"),
        required=True,
    )
    adaptation_parser.add_argument("--block-steps", type=int, default=2048)
    adaptation_parser.add_argument("--batch-size", type=int, default=256)
    adaptation_parser.add_argument("--record-interval", type=int, default=16)
    adaptation_parser.add_argument("--max-snapshots", type=int, default=128)
    adaptation_parser.add_argument("--horizon", type=int, default=12)
    adaptation_parser.add_argument("--q-margin", type=float, default=0.02)
    adaptation_parser.add_argument("--bootstrap-samples", type=int, default=2000)
    adaptation_parser.add_argument("--delta0", type=float, default=0.01)
    adaptation_parser.add_argument("--delta1", type=float, default=0.04)
    adaptation_parser.add_argument("--allowance", type=float, default=0.005)
    adaptation_parser.add_argument("--threshold", type=float, default=0.02)
    adaptation_parser.add_argument("--eval-episodes", type=int, default=30)
    adaptation_parser.add_argument("--score-limit", type=int, default=None)
    adaptation_parser.add_argument("--use-lidar", action="store_true")
    adaptation_parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(".external/flappy_v2_models"),
    )
    adaptation_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".external/flappy_v2_adapt"),
    )
    adaptation_parser.set_defaults(handler=run_adaptation)

    confirm_parser = subparsers.add_parser("aggregate-confirm")
    confirm_parser.add_argument("--seed-start", type=int, default=20273401)
    confirm_parser.add_argument("--seed-end", type=int, default=20273410)
    confirm_parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(".external/flappy_v2_confirm_models"),
    )
    confirm_parser.add_argument(
        "--impact-dir",
        type=Path,
        default=Path("results/flappy_game_v2_confirm"),
    )
    confirm_parser.add_argument(
        "--adaptation-dir",
        type=Path,
        default=Path(".external/flappy_v2_confirm_adapt"),
    )
    confirm_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/flappy_game_v2_confirm"),
    )
    confirm_parser.set_defaults(handler=aggregate_confirm)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
