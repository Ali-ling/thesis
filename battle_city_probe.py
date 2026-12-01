"""Minimal compatibility probe for the pinned Battle City game engine."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

ROOT = Path(__file__).resolve().parent
GAME_ROOT = (
    ROOT
    / ".external"
    / "RL_battle_city-src"
    / "RL_battle_city-master"
)
sys.path.insert(0, str(GAME_ROOT))

import gym_tanks  # noqa: E402,F401
import gymnasium as gym  # noqa: E402
from gym_tanks.envs import tanks as tanks_module  # noqa: E402


def main() -> None:
    os.chdir(GAME_ROOT)
    env = gym.make("gym_tanks/tanks-v0")
    try:
        started = time.perf_counter()
        observation, info = env.reset(seed=20273201)
        reset_seconds = time.perf_counter() - started
        print("reset_ok", sorted(observation), type(info).__name__)
        print("reset_seconds", f"{reset_seconds:.4f}")
        print("action_space", env.action_space)
        total_reward = 0.0
        started = time.perf_counter()
        for _ in range(100):
            action = env.action_space.sample()
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            if terminated or truncated:
                break
        step_seconds = time.perf_counter() - started
        print("step_seconds", f"{step_seconds:.4f}")
        print("steps_per_second", f"{100 / max(step_seconds, 1e-9):.2f}")
        print("total_reward", f"{total_reward:.6f}")
    finally:
        process = getattr(getattr(tanks_module, "game", None), "p", None)
        if process is not None and process.is_alive():
            process.kill()
            process.join(timeout=2.0)
        env.close()


if __name__ == "__main__":
    main()
