"""Compatibility and throughput probe for the pinned Flappy Bird game."""

from __future__ import annotations

import os
import time
import copy

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import flappy_bird_gymnasium  # noqa: E402,F401
import gymnasium as gym  # noqa: E402


def main() -> None:
    env = gym.make(
        "FlappyBird-v0",
        audio_on=False,
        use_lidar=False,
        normalize_obs=True,
        pipe_gap=100,
        render_mode=None,
    )
    try:
        observation, info = env.reset(seed=20273301)
        print("observation_shape", observation.shape)
        print("observation_dtype", observation.dtype)
        print("action_space", env.action_space)
        clone = copy.deepcopy(env)
        observation_a, *_ = clone.step(0)
        observation_b, *_ = env.step(1)
        print("deepcopy_ok", observation_a.shape, observation_b.shape)
        clone.close()
        observation, info = env.reset(seed=20273301)
        started = time.perf_counter()
        steps = 0
        episodes = 0
        returns = 0.0
        while steps < 1000:
            action = env.action_space.sample()
            observation, reward, terminated, truncated, info = env.step(action)
            steps += 1
            returns += float(reward)
            if terminated or truncated:
                episodes += 1
                observation, info = env.reset()
        elapsed = time.perf_counter() - started
        print("steps", steps)
        print("episodes", episodes)
        print("steps_per_second", f"{steps / elapsed:.2f}")
        print("mean_step_reward", f"{returns / steps:.6f}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
