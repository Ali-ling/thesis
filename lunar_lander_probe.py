"""Train short LunarLanderContinuous policies to assess environment headroom."""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO


def make_env(version: str, action_mode: str = "continuous") -> gym.Env:
    env_id = (
        "LunarLander-v2"
        if action_mode == "discrete"
        else "LunarLanderContinuous-v2"
    )
    if version == "baseline":
        return gym.make(
            env_id,
            gravity=-10.0,
            enable_wind=False,
        )
    if version == "changed":
        return gym.make(
            env_id,
            gravity=-11.9,
            enable_wind=True,
            wind_power=10.0,
            turbulence_power=2.0,
        )
    raise ValueError(version)


def evaluate(
    model: PPO,
    version: str,
    *,
    seed: int,
    episodes: int,
    action_mode: str,
) -> dict:
    env = make_env(version, action_mode)
    rewards = []
    landed = []
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            total = 0.0
            terminated = truncated = False
            while not (terminated or truncated):
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, _ = env.step(action)
                total += float(reward)
            rewards.append(total)
            landed.append(float(terminated and total > 0))
    finally:
        env.close()
    return {
        "episodes": episodes,
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards, ddof=1)),
        "success_rate": float(np.mean(landed)),
        "rewards": rewards,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("baseline", "changed"), required=True)
    parser.add_argument(
        "--action-mode",
        choices=("continuous", "discrete"),
        default="continuous",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--save", type=str, default=None)
    args = parser.parse_args()

    env = make_env(args.version, args.action_mode)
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
        device="cpu",
        verbose=0,
    )
    try:
        model.learn(total_timesteps=args.timesteps, progress_bar=False)
        evaluation = evaluate(
            model,
            args.version,
            seed=args.seed + 10_000,
            episodes=args.eval_episodes,
            action_mode=args.action_mode,
        )
        if args.save:
            model.save(args.save)
        result = {
            "environment": "LunarLanderContinuous-v2",
            "action_mode": args.action_mode,
            "version": args.version,
            "seed": args.seed,
            "timesteps": args.timesteps,
            "evaluation": evaluation,
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
