"""Short feasibility probe for a larger continuous-control environment."""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO


def evaluate(model: PPO, *, seed: int, episodes: int) -> dict[str, float]:
    env = gym.make("BipedalWalker-v3")
    rewards = []
    lengths = []
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            total = 0.0
            length = 0
            terminated = truncated = False
            while not (terminated or truncated):
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, _ = env.step(action)
                total += float(reward)
                length += 1
            rewards.append(total)
            lengths.append(length)
    finally:
        env.close()
    return {
        "episodes": episodes,
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards, ddof=1)),
        "mean_length": float(np.mean(lengths)),
        "rewards": rewards,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=20279401)
    parser.add_argument("--eval-episodes", type=int, default=5)
    args = parser.parse_args()

    env = gym.make("BipedalWalker-v3")
    model = PPO(
        "MlpPolicy",
        env,
        seed=args.seed,
        n_steps=2048,
        batch_size=256,
        n_epochs=5,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.0,
        device="cpu",
        verbose=0,
    )
    try:
        model.learn(total_timesteps=args.timesteps, progress_bar=False)
        evaluation = evaluate(
            model,
            seed=args.seed + 10_000,
            episodes=args.eval_episodes,
        )
        result = {
            "environment": "BipedalWalker-v3",
            "observation_shape": [24],
            "action_shape": [4],
            "seed": args.seed,
            "timesteps": args.timesteps,
            "evaluation": evaluation,
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
