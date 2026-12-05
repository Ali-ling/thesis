"""Standard PPO with online decision-evidence scheduling on the 8-state arena.

The main experiment separates two phases:

1. ``pretrain`` trains one stable-environment checkpoint.
2. ``adapt`` starts from that checkpoint, changes the environment, continues
   collecting rollouts, and optionally schedules PPO update epochs from the
   decision detector.

Examples:

    python train_ppo_arena.py --mode pretrain --timesteps 20000 \
        --checkpoint results/arena_ppo_pretrained.pt

    python train_ppo_arena.py --mode adapt --scenario local_flip \
        --load-checkpoint results/arena_ppo_pretrained.pt \
        --schedule decision --timesteps 20000 \
        --checkpoint results/arena_ppo_local_flip_decision.pt
"""

from __future__ import annotations

import argparse
import csv
import gzip
import os
import random
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Deque, Dict, Optional

# The analysis environment can preload a second Intel OpenMP runtime. The
# arena experiment itself uses only PyTorch on CPU, so allow the two runtime
# copies to coexist in this single-purpose training process.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from arena_env import NonStationaryArenaEnv
from decision_detector import (
    DecisionChangeDetector,
    DetectionResult,
    DetectorConfig,
    TransitionRecord,
)
from update_scheduler import (
    BudgetedEvidenceScheduler,
    CusumDriftController,
    EvidenceDrivenScheduler,
    EvidenceHoldScheduler,
    PeriodicUpdateController,
    UpdateSchedule,
)


SCENARIOS = [
    "stable",
    "reward_shift",
    "transition_shift",
    "hybrid_shift",
    "global_flip",
    "local_flip",
    "gradual_flip",
]


@dataclass(frozen=True)
class ArenaPPOConfig:
    timesteps: int = 20_000
    rollout_steps: int = 256
    update_epochs: int = 6
    base_update_epochs: int = 3
    strong_update_epochs: int = 9
    minibatch_size: int = 64
    learning_rate: float = 3e-4
    gamma: float = 0.92
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.02
    behavior_epsilon: float = 0.0
    max_grad_norm: float = 0.5
    hidden_size: int = 64
    seed: int = 20260916
    change_step: int = 4_000
    monitor_window: int = 1_500
    monitor_interval: int = 256
    monitor_min_visits: int = 2
    bootstrap_samples: int = 60
    bootstrap_block_length: int = 10
    critic_reset_fraction: float = 0.5
    local_weight_beta: float = 2.0
    local_anchor_coef: float = 1.0
    trust_base_kl: float = 0.010
    trust_uncertain_span: float = 0.040
    trust_high_span: float = 0.090
    trust_penalty_coef: float = 0.5
    trust_dual_lr: float = 0.05
    periodic_interval: int = 1_024
    cusum_threshold: float = 1.0
    cusum_allowance: float = 0.1
    cusum_warmup: int = 4
    cusum_baseline_rate: float = 0.05
    max_hold_rounds: int = 4
    device: str = "cpu"

    def __post_init__(self) -> None:
        positive = {
            "timesteps": self.timesteps,
            "rollout_steps": self.rollout_steps,
            "update_epochs": self.update_epochs,
            "base_update_epochs": self.base_update_epochs,
            "strong_update_epochs": self.strong_update_epochs,
            "minibatch_size": self.minibatch_size,
            "hidden_size": self.hidden_size,
            "monitor_window": self.monitor_window,
            "monitor_interval": self.monitor_interval,
            "monitor_min_visits": self.monitor_min_visits,
            "bootstrap_samples": self.bootstrap_samples,
            "bootstrap_block_length": self.bootstrap_block_length,
            "periodic_interval": self.periodic_interval,
            "max_hold_rounds": self.max_hold_rounds,
        }
        invalid = [name for name, value in positive.items() if value <= 0]
        if invalid:
            raise ValueError(f"parameters must be positive: {', '.join(invalid)}")
        if not 0.0 <= self.gamma < 1.0:
            raise ValueError("gamma must be in [0, 1)")
        if not 0.0 <= self.gae_lambda < 1.0:
            raise ValueError("gae_lambda must be in [0, 1)")
        if not 0.0 <= self.behavior_epsilon < 1.0:
            raise ValueError("behavior_epsilon must be in [0, 1)")
        if not 0.0 < self.critic_reset_fraction <= 1.0:
            raise ValueError("critic_reset_fraction must be in (0, 1]")
        if self.local_weight_beta < 0.0:
            raise ValueError("local_weight_beta cannot be negative")
        if self.local_anchor_coef < 0.0:
            raise ValueError("local_anchor_coef cannot be negative")
        if self.trust_base_kl < 0.0:
            raise ValueError("trust_base_kl cannot be negative")
        if self.trust_uncertain_span < 0.0:
            raise ValueError("trust_uncertain_span cannot be negative")
        if self.trust_high_span < 0.0:
            raise ValueError("trust_high_span cannot be negative")
        if self.trust_penalty_coef < 0.0:
            raise ValueError("trust_penalty_coef cannot be negative")
        if self.trust_dual_lr < 0.0:
            raise ValueError("trust_dual_lr cannot be negative")
        if not (
            self.base_update_epochs
            <= self.update_epochs
            <= self.strong_update_epochs
        ):
            raise ValueError(
                "expected base_update_epochs <= update_epochs <= strong_update_epochs"
            )
        if self.cusum_threshold <= 0.0 or self.cusum_allowance < 0.0:
            raise ValueError("CUSUM threshold must be positive and allowance non-negative")
        if self.cusum_warmup < 0 or not 0.0 <= self.cusum_baseline_rate < 1.0:
            raise ValueError("CUSUM warmup and baseline rate are invalid")


@dataclass
class RolloutBatch:
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray
    log_probabilities: np.ndarray
    values: np.ndarray
    advantages: np.ndarray
    returns: np.ndarray

    @classmethod
    def empty(cls, steps: int, observation_dim: int) -> "RolloutBatch":
        return cls(
            observations=np.zeros((steps, observation_dim), dtype=np.float32),
            actions=np.zeros(steps, dtype=np.int64),
            rewards=np.zeros(steps, dtype=np.float32),
            dones=np.zeros(steps, dtype=np.float32),
            log_probabilities=np.zeros(steps, dtype=np.float32),
            values=np.zeros(steps, dtype=np.float32),
            advantages=np.zeros(steps, dtype=np.float32),
            returns=np.zeros(steps, dtype=np.float32),
        )


class ArenaActorCritic(nn.Module):
    def __init__(self, state_count: int, action_count: int, hidden_size: int = 64) -> None:
        super().__init__()
        self.state_count = state_count
        self.action_count = action_count
        self.backbone = nn.Sequential(
            nn.Linear(state_count, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_size, action_count)
        self.critic = nn.Linear(hidden_size, 1)
        self._initialize()

    def _initialize(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2.0))
                nn.init.constant_(module.bias, 0.0)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    def distribution_and_value(
        self,
        observations: torch.Tensor,
    ) -> tuple[Categorical, torch.Tensor]:
        hidden = self.backbone(observations)
        return Categorical(logits=self.actor(hidden)), self.critic(hidden).squeeze(-1)

    def act(
        self,
        observations: torch.Tensor,
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        distribution, values = self.distribution_and_value(observations)
        actions = (
            torch.argmax(distribution.logits, dim=-1)
            if deterministic
            else distribution.sample()
        )
        return actions, distribution.log_prob(actions), values


def encode_state(state: int, state_count: int) -> np.ndarray:
    observation = np.zeros(state_count, dtype=np.float32)
    observation[int(state)] = 1.0
    return observation


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return GAE advantages and value targets for one trajectory stream."""
    advantages = np.zeros_like(rewards, dtype=np.float32)
    next_advantage = 0.0
    for step in reversed(range(len(rewards))):
        next_value = float(last_value) if step == len(rewards) - 1 else float(values[step + 1])
        next_nonterminal = 1.0 if step == len(rewards) - 1 else 1.0 - float(dones[step])
        delta = (
            float(rewards[step])
            + gamma * next_value * next_nonterminal
            - float(values[step])
        )
        next_advantage = delta + gamma * gae_lambda * next_nonterminal * next_advantage
        advantages[step] = next_advantage
    return advantages, advantages + values


def decision_local_state_weights(
    state_occupancy_values: np.ndarray,
    target_mask: np.ndarray,
    *,
    beta: float,
) -> np.ndarray:
    """Return normalized state weights emphasizing high-impact target states."""
    occupancy = np.asarray(state_occupancy_values, dtype=np.float64)
    mask = np.asarray(target_mask, dtype=bool)
    if occupancy.ndim != 1 or occupancy.shape != mask.shape:
        raise ValueError("occupancy and target mask must be equal-length vectors")
    if beta < 0.0:
        raise ValueError("beta cannot be negative")
    raw = occupancy * mask.astype(np.float64)
    maximum = float(np.max(raw)) if raw.size else 0.0
    if maximum <= 0.0:
        return np.ones_like(occupancy)
    return 1.0 + beta * raw / maximum


def evidence_state_kl_budgets(
    confidence: np.ndarray,
    evidence_level: str,
    *,
    base_kl: float,
    uncertain_span: float,
    high_span: float,
) -> np.ndarray:
    """Map state-level flip confidence to per-state KL budgets."""
    values = np.asarray(confidence, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("confidence must be a vector")
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("confidence must lie in [0, 1]")
    if evidence_level == "high":
        span = high_span
    elif evidence_level == "uncertain":
        span = uncertain_span
    elif evidence_level == "low":
        span = 0.0
    else:
        raise ValueError(f"unknown evidence level: {evidence_level}")
    return base_kl + span * values


def ppo_update(
    model: ArenaActorCritic,
    optimizer: torch.optim.Optimizer,
    batch: RolloutBatch,
    *,
    epochs: int,
    minibatch_size: int,
    clip_range: float,
    value_coef: float,
    entropy_coef: float,
    max_grad_norm: float,
    device: torch.device,
    rng: np.random.Generator,
    policy_state_weights: Optional[np.ndarray] = None,
    anchor_reference_probabilities: Optional[np.ndarray] = None,
    anchor_state_mask: Optional[np.ndarray] = None,
    anchor_coef: float = 0.0,
    trust_reference_probabilities: Optional[np.ndarray] = None,
    trust_state_kl_budgets: Optional[np.ndarray] = None,
    trust_penalty_coef: float = 0.0,
    trust_dual_lr: float = 0.0,
) -> Dict[str, float]:
    advantages = (batch.advantages - batch.advantages.mean()) / (
        batch.advantages.std() + 1e-8
    )
    sample_count = len(batch.rewards)
    size = min(minibatch_size, sample_count)
    metrics: Dict[str, list[float]] = {
        "policy_loss": [],
        "value_loss": [],
        "entropy": [],
        "approx_kl": [],
        "clip_fraction": [],
        "critic_head_grad_norm": [],
        "critic_head_weight_norm": [],
        "anchor_kl": [],
        "local_weight_mean": [],
        "trust_max_violation": [],
        "trust_mean_lambda": [],
        "trust_mean_state_kl": [],
    }
    state_count = int(batch.observations.shape[1])
    state_observations = torch.eye(
        state_count,
        dtype=torch.float32,
        device=device,
    )
    trust_lambdas = torch.zeros(
        state_count,
        dtype=torch.float32,
        device=device,
    )
    trust_reference = (
        torch.as_tensor(
            trust_reference_probabilities,
            dtype=torch.float32,
            device=device,
        )
        if trust_reference_probabilities is not None
        else None
    )
    trust_budgets = (
        torch.as_tensor(
            trust_state_kl_budgets,
            dtype=torch.float32,
            device=device,
        )
        if trust_state_kl_budgets is not None
        else None
    )

    for epoch_index in range(epochs):
        indices = rng.permutation(sample_count)
        for start in range(0, sample_count, size):
            selected = indices[start : start + size]
            observations = torch.as_tensor(
                batch.observations[selected],
                dtype=torch.float32,
                device=device,
            )
            actions = torch.as_tensor(
                batch.actions[selected],
                dtype=torch.long,
                device=device,
            )
            old_log_probabilities = torch.as_tensor(
                batch.log_probabilities[selected],
                dtype=torch.float32,
                device=device,
            )
            selected_advantages = torch.as_tensor(
                advantages[selected],
                dtype=torch.float32,
                device=device,
            )
            returns = torch.as_tensor(
                batch.returns[selected],
                dtype=torch.float32,
                device=device,
            )

            distribution, values = model.distribution_and_value(observations)
            log_probabilities = distribution.log_prob(actions)
            ratio = torch.exp(log_probabilities - old_log_probabilities)
            unclipped = ratio * selected_advantages
            clipped = (
                torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)
                * selected_advantages
            )
            policy_terms = -torch.min(unclipped, clipped)
            if policy_state_weights is not None:
                state_indices = torch.argmax(observations, dim=1)
                state_weights = torch.as_tensor(
                    policy_state_weights,
                    dtype=torch.float32,
                    device=device,
                )[state_indices]
                policy_loss = (policy_terms * state_weights).sum() / (
                    state_weights.sum().clamp_min(1e-8)
                )
            else:
                state_weights = torch.ones(
                    len(selected),
                    dtype=torch.float32,
                    device=device,
                )
                policy_loss = policy_terms.mean()
            value_loss = 0.5 * (returns - values).pow(2).mean()
            entropy = distribution.entropy().mean()
            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
            anchor_kl = torch.zeros((), dtype=torch.float32, device=device)
            if (
                anchor_reference_probabilities is not None
                and anchor_state_mask is not None
                and anchor_coef > 0.0
            ):
                state_indices = torch.argmax(observations, dim=1)
                reference = torch.as_tensor(
                    anchor_reference_probabilities,
                    dtype=torch.float32,
                    device=device,
                )[state_indices]
                mask = torch.as_tensor(
                    anchor_state_mask,
                    dtype=torch.float32,
                    device=device,
                )[state_indices]
                current_log_probabilities = torch.log_softmax(
                    distribution.logits,
                    dim=-1,
                )
                kl_per_sample = (
                    reference
                    * (
                        torch.log(reference.clamp_min(1e-12))
                        - current_log_probabilities
                    )
                ).sum(dim=-1)
                anchor_kl = (kl_per_sample * mask).sum() / mask.sum().clamp_min(1.0)
                loss = loss + anchor_coef * anchor_kl
            trust_violation = torch.zeros((), dtype=torch.float32, device=device)
            trust_mean_state_kl = torch.zeros(
                (),
                dtype=torch.float32,
                device=device,
            )
            if (
                trust_reference is not None
                and trust_budgets is not None
                and trust_penalty_coef > 0.0
            ):
                state_distribution, _ = model.distribution_and_value(
                    state_observations
                )
                current_state_log_probabilities = torch.log_softmax(
                    state_distribution.logits,
                    dim=-1,
                )
                state_kl = (
                    trust_reference
                    * (
                        torch.log(trust_reference.clamp_min(1e-12))
                        - current_state_log_probabilities
                    )
                ).sum(dim=-1)
                trust_violation = (state_kl - trust_budgets).clamp_min(0.0)
                loss = (
                    loss
                    + trust_penalty_coef * trust_violation.pow(2).sum()
                    + (trust_lambdas * trust_violation).sum()
                )
                trust_mean_state_kl = state_kl.mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            critic_grad_squared = sum(
                float(parameter.grad.detach().pow(2).sum().cpu())
                for parameter in model.critic.parameters()
                if parameter.grad is not None
            )
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            metrics["policy_loss"].append(float(policy_loss.detach().cpu()))
            metrics["value_loss"].append(float(value_loss.detach().cpu()))
            metrics["entropy"].append(float(entropy.detach().cpu()))
            metrics["approx_kl"].append(
                float((old_log_probabilities - log_probabilities).mean().detach().cpu())
            )
            metrics["clip_fraction"].append(
                float(((ratio - 1.0).abs() > clip_range).float().mean().detach().cpu())
            )
            metrics["critic_head_grad_norm"].append(
                float(np.sqrt(critic_grad_squared))
            )
            metrics["critic_head_weight_norm"].append(
                float(
                    sum(
                        parameter.detach().pow(2).sum().cpu()
                        for parameter in model.critic.parameters()
                    )
                )
                ** 0.5
            )
            metrics["anchor_kl"].append(float(anchor_kl.detach().cpu()))
            metrics["local_weight_mean"].append(
                float(state_weights.detach().mean().cpu())
            )
            metrics["trust_max_violation"].append(
                float(trust_violation.detach().max().cpu())
            )
            metrics["trust_mean_lambda"].append(
                float(trust_lambdas.mean().cpu())
            )
            metrics["trust_mean_state_kl"].append(
                float(trust_mean_state_kl.detach().cpu())
            )
        if (
            trust_reference is not None
            and trust_budgets is not None
            and trust_dual_lr > 0.0
        ):
            with torch.no_grad():
                state_distribution, _ = model.distribution_and_value(
                    state_observations
                )
                current_state_log_probabilities = torch.log_softmax(
                    state_distribution.logits,
                    dim=-1,
                )
                state_kl = (
                    trust_reference
                    * (
                        torch.log(trust_reference.clamp_min(1e-12))
                        - current_state_log_probabilities
                    )
                ).sum(dim=-1)
                trust_lambdas = (
                    trust_lambdas
                    + trust_dual_lr * (state_kl - trust_budgets)
                ).clamp_min(0.0)
    return {key: float(np.mean(values)) for key, values in metrics.items()}


def exact_policy_value(
    model: ArenaActorCritic,
    rewards: np.ndarray,
    transitions: np.ndarray,
    gamma: float,
    initial_state: int,
    device: torch.device,
) -> float:
    """Evaluate the stochastic policy exactly through its induced Markov chain."""
    state_count = rewards.shape[0]
    observations = np.eye(state_count, dtype=np.float32)
    model.eval()
    with torch.no_grad():
        distribution, _ = model.distribution_and_value(
            torch.as_tensor(observations, device=device)
        )
        action_probabilities = distribution.probs.detach().cpu().numpy().astype(np.float64)
    model.train()
    policy_rewards = np.sum(action_probabilities * rewards, axis=1)
    policy_transitions = np.einsum(
        "sa,san->sn",
        action_probabilities,
        transitions,
    )
    values = np.linalg.solve(
        np.eye(state_count, dtype=np.float64) - gamma * policy_transitions,
        policy_rewards,
    )
    return float(values[int(initial_state)])


def policy_action_probabilities(
    model: ArenaActorCritic,
    state_count: int,
    device: torch.device,
) -> np.ndarray:
    """Evaluate the policy for every one-hot state without changing RNG state."""
    observations = np.eye(state_count, dtype=np.float32)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        distribution, _ = model.distribution_and_value(
            torch.as_tensor(observations, device=device)
        )
        probabilities = distribution.probs.detach().cpu().numpy().astype(
            np.float64
        )
    if was_training:
        model.train()
    return probabilities


def soft_reset_critic_head(
    model: ArenaActorCritic,
    optimizer: torch.optim.Optimizer,
    *,
    fraction: float,
    generator: Optional[torch.Generator] = None,
) -> None:
    """Partially reinitialize the critic output head and clear its Adam state.

    A private generator is used so that the reset does not advance PyTorch's
    global RNG and thereby change subsequent action sampling.
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    generator = generator or torch.Generator(device="cpu").manual_seed(0)
    parameters = list(model.critic.parameters())
    with torch.no_grad():
        for parameter in parameters:
            old_parameter = parameter.detach().clone()
            if parameter.ndim >= 2:
                rows = int(parameter.shape[0])
                columns = int(parameter.numel() // rows)
                random_matrix = torch.randn(
                    (rows, columns),
                    generator=generator,
                    dtype=torch.float32,
                )
                if rows < columns:
                    orthogonal = random_matrix / random_matrix.norm(
                        dim=1,
                        keepdim=True,
                    ).clamp_min(1e-12)
                else:
                    orthogonal, triangular = torch.linalg.qr(random_matrix)
                    signs = torch.sign(torch.diagonal(triangular))
                    signs[signs == 0.0] = 1.0
                    orthogonal = orthogonal * signs.unsqueeze(0)
                target = orthogonal.reshape(parameter.shape).to(
                    device=parameter.device,
                    dtype=parameter.dtype,
                )
            else:
                target = torch.zeros_like(parameter)
            parameter.copy_(
                fraction * target + (1.0 - fraction) * old_parameter
            )
    for parameter in parameters:
        optimizer.state.pop(parameter, None)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        # The main finite-state experiment is intentionally CPU-first.
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but this PyTorch build has no CUDA support; "
            "install a CUDA-enabled PyTorch build or use --device cpu"
        )
    return torch.device(requested)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(
    path: Path,
    model: ArenaActorCritic,
    optimizer: torch.optim.Optimizer,
    config: ArenaPPOConfig,
    scenario: str,
    timesteps: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": asdict(config),
            "scenario": scenario,
            "timesteps": timesteps,
            "state_count": model.state_count,
            "action_count": model.action_count,
        },
        path,
    )


class ArenaPPOTrainer:
    def __init__(
        self,
        config: ArenaPPOConfig,
        *,
        scenario: str,
        schedule_mode: str,
        checkpoint_input: Optional[Path] = None,
        update_schedule: Optional[UpdateSchedule] = None,
        protocol_path: Optional[Path] = None,
    ) -> None:
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario: {scenario}")
        if schedule_mode not in {
            "fixed",
            "fixed_base",
            "periodic",
            "drift",
            "decision",
            "decision_critic_reset",
            "decision_local_weight",
            "random_local_weight",
            "decision_local_state",
            "random_local_state",
            "decision_state_trust",
            "random_state_trust",
            "decision_hold",
            "decision_hold_bounded",
            "budgeted",
            "oracle",
        }:
            raise ValueError(
                "schedule_mode must be 'fixed', 'periodic', 'drift', "
                "'decision', 'decision_critic_reset', 'decision_hold', "
                "'decision_local_weight', 'random_local_weight', "
                "'decision_local_state', 'random_local_state', "
                "'decision_state_trust', 'random_state_trust', "
                "'decision_hold_bounded', 'fixed_base', 'budgeted', or 'oracle'"
            )

        self.config = config
        self.schedule_mode = schedule_mode
        self.device = resolve_device(config.device)
        set_global_seed(config.seed)
        self.env = NonStationaryArenaEnv(
            scenario=scenario,
            change_step=config.change_step,
            seed=config.seed,
            emit_oracle_info=False,
            protocol_path=protocol_path,
        )
        self.state, _ = self.env.reset(
            seed=config.seed,
            options={"hard_reset": True},
        )
        self.model = ArenaActorCritic(
            self.env.n_states,
            self.env.n_actions,
            config.hidden_size,
        ).to(self.device)
        if checkpoint_input is not None:
            checkpoint = torch.load(
                checkpoint_input,
                map_location=self.device,
                weights_only=False,
            )
            if int(checkpoint["state_count"]) != self.env.n_states:
                raise ValueError("checkpoint state count does not match the arena")
            if int(checkpoint["action_count"]) != self.env.n_actions:
                raise ValueError("checkpoint action count does not match the arena")
            self.model.load_state_dict(checkpoint["model"])
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            eps=1e-5,
        )
        self.rng = np.random.default_rng(config.seed + 1)
        self.monitor: Deque[TransitionRecord] = deque(
            maxlen=2 * config.monitor_window
        )
        detector_config = DetectorConfig(
            n_states=self.env.n_states,
            n_actions=self.env.n_actions,
            gamma=self.env.gamma,
            min_visits_per_state_action=config.monitor_min_visits,
            tie_tolerance=self.env.tie_tolerance,
            bootstrap_samples=config.bootstrap_samples,
            bootstrap_block_length=min(
                config.bootstrap_block_length,
                config.monitor_window,
            ),
            random_seed=config.seed,
        )
        self.detector = DecisionChangeDetector(detector_config)
        self.update_schedule = update_schedule or UpdateSchedule(
            base_epochs=config.base_update_epochs,
            standard_epochs=config.update_epochs,
            strong_epochs=config.strong_update_epochs,
        )
        self.scheduler = EvidenceDrivenScheduler(
            self.update_schedule,
            enabled=schedule_mode in {
                "decision",
                "decision_critic_reset",
                "decision_local_weight",
                "random_local_weight",
                "decision_local_state",
                "random_local_state",
                "decision_state_trust",
                "random_state_trust",
                "oracle",
            },
            fixed_epochs=config.update_epochs,
        )
        self.hold_scheduler = EvidenceHoldScheduler(
            self.update_schedule,
            hold_epochs=0,
        )
        self.bounded_hold_scheduler = EvidenceHoldScheduler(
            self.update_schedule,
            hold_epochs=0,
            max_hold_rounds=config.max_hold_rounds,
        )
        number_of_updates = (
            config.timesteps + config.rollout_steps - 1
        ) // config.rollout_steps
        self.budget_scheduler = BudgetedEvidenceScheduler(
            total_budget=number_of_updates * config.base_update_epochs,
            schedule=self.update_schedule,
            low_epochs=0,
        )
        self.periodic_controller = PeriodicUpdateController(
            config.periodic_interval,
            self.update_schedule,
        )
        self.cusum_controller = CusumDriftController(
            threshold=config.cusum_threshold,
            allowance=config.cusum_allowance,
            warmup_steps=config.cusum_warmup,
            baseline_rate=config.cusum_baseline_rate,
            detect_positive=False,
            detect_negative=True,
            schedule=self.update_schedule,
        )
        self.last_detection: Optional[DetectionResult] = None
        self.last_controller_event = ""
        self.last_controller_triggered = False
        self.last_oracle_impact = 0.0
        self.last_oracle_level = "low"
        self.last_oracle_value = 0.0
        self.oracle_reference_value = 0.0
        self.episode_returns: Deque[float] = deque(maxlen=20)
        self.rows: list[dict[str, object]] = []
        self.trajectory_rows: list[dict[str, object]] = []
        self.timesteps = 0
        self.steps_since_detection = config.monitor_interval
        self.rollout_cusum_triggers = 0
        self.last_cusum_mean_residual = 0.0
        self.critic_reset_count = 0
        self.critic_reset_generator = torch.Generator(device="cpu").manual_seed(
            config.seed + 104_729
        )
        self.previous_detection_level: Optional[str] = None
        self.initial_action_probabilities = policy_action_probabilities(
            self.model,
            self.env.n_states,
            self.device,
        )
        self.local_mask_rng = np.random.default_rng(config.seed + 209_759)
        self.trust_permutation_rng = np.random.default_rng(config.seed + 307_919)
        self.last_anchor_mask = np.zeros(self.env.n_states, dtype=bool)
        self.last_local_target_mask = np.zeros(self.env.n_states, dtype=bool)
        if schedule_mode == "oracle":
            reference_rewards, reference_transitions = self.env.model_at(
                max(0, self.env.change_step - 1)
            )
            self.oracle_reference_value = exact_policy_value(
                self.model,
                np.asarray(reference_rewards, dtype=np.float64),
                np.asarray(reference_transitions, dtype=np.float64),
                self.env.gamma,
                int(self.env.protocol["initial_state"]),
                self.device,
            )

    def train(self) -> None:
        update_index = 0
        while self.timesteps < self.config.timesteps:
            update_started = perf_counter()
            steps = min(
                self.config.rollout_steps,
                self.config.timesteps - self.timesteps,
            )
            rollout_started = perf_counter()
            batch, last_value = self._collect_rollout(steps)
            rollout_time = perf_counter() - rollout_started
            detection_time = 0.0
            if self.schedule_mode == "drift":
                detection_started = perf_counter()
                self._maybe_measure_reward_drift()
                detection_time += perf_counter() - detection_started
            if self.schedule_mode == "oracle":
                detection_started = perf_counter()
                self._update_oracle_decision()
                detection_time += perf_counter() - detection_started
            gae_started = perf_counter()
            batch.advantages, batch.returns = compute_gae(
                batch.rewards,
                batch.values,
                batch.dones,
                last_value,
                self.config.gamma,
                self.config.gae_lambda,
            )
            gae_time = perf_counter() - gae_started
            self.steps_since_detection += steps
            detection_started = perf_counter()
            detection_ran = self._maybe_detect()
            detection_time += perf_counter() - detection_started
            bootstrap_time = (
                self.last_detection.bootstrap_time_seconds
                if detection_ran and self.last_detection is not None
                else 0.0
            )
            next_timesteps = self.timesteps + steps
            epochs, controller_event, controller_triggered = self._select_epochs(
                next_timesteps,
                detection_ran,
            )
            critic_reset_time = 0.0
            reset_critic = (
                self.schedule_mode == "decision_critic_reset"
                and self._critic_reset_due(detection_ran)
            )
            if reset_critic:
                reset_started = perf_counter()
                soft_reset_critic_head(
                    self.model,
                    self.optimizer,
                    fraction=self.config.critic_reset_fraction,
                    generator=self.critic_reset_generator,
                )
                critic_reset_time = perf_counter() - reset_started
                self.critic_reset_count += 1
            elif (
                self.schedule_mode == "decision_critic_reset"
                and detection_ran
                and self.last_detection is not None
                and self.last_detection.evidence_level == "high"
            ):
                controller_event = "decision_high_persistent"
            policy_state_weights = None
            anchor_reference_probabilities = None
            anchor_state_mask = None
            local_target_count = 0
            trust_reference_probabilities = None
            trust_state_kl_budgets = None
            trust_mean_confidence = 0.0
            trust_mean_budget = 0.0
            if self.schedule_mode in {
                "decision_local_weight",
                "random_local_weight",
                "decision_local_state",
                "random_local_state",
            }:
                local_plan = self._local_adaptation_plan(detection_ran)
                if local_plan is not None:
                    (
                        policy_state_weights,
                        anchor_reference_probabilities,
                        anchor_state_mask,
                        local_target_count,
                    ) = local_plan
                    controller_event = (
                        "decision_local_high"
                        if self.schedule_mode in {
                            "decision_local_weight",
                            "decision_local_state",
                        }
                        else "random_local_high"
                    )
                elif (
                    detection_ran
                    and self.last_detection is not None
                    and self.last_detection.evidence_level == "high"
                ):
                    controller_event = "high_without_local_target"
            if self.schedule_mode in {
                "decision_state_trust",
                "random_state_trust",
            } and detection_ran and self.last_detection is not None:
                confidence = self.last_detection.state_flip_ci_lower.copy()
                if self.schedule_mode == "random_state_trust":
                    confidence = self.trust_permutation_rng.permutation(
                        confidence
                    )
                trust_state_kl_budgets = evidence_state_kl_budgets(
                    confidence,
                    self.last_detection.evidence_level,
                    base_kl=self.config.trust_base_kl,
                    uncertain_span=self.config.trust_uncertain_span,
                    high_span=self.config.trust_high_span,
                )
                policy_state_weights = 1.0 + confidence
                trust_reference_probabilities = policy_action_probabilities(
                    self.model,
                    self.env.n_states,
                    self.device,
                )
                trust_mean_confidence = float(np.mean(confidence))
                trust_mean_budget = float(np.mean(trust_state_kl_budgets))
                controller_event = (
                    f"state_trust_{self.last_detection.evidence_level}"
                    if self.schedule_mode == "decision_state_trust"
                    else f"random_state_trust_{self.last_detection.evidence_level}"
                )
                controller_triggered = (
                    self.last_detection.evidence_level == "high"
                )
            ppo_started = perf_counter()
            if epochs > 0:
                metrics = ppo_update(
                    self.model,
                    self.optimizer,
                    batch,
                    epochs=epochs,
                    minibatch_size=self.config.minibatch_size,
                    clip_range=self.config.clip_range,
                    value_coef=self.config.value_coef,
                    entropy_coef=self.config.entropy_coef,
                    max_grad_norm=self.config.max_grad_norm,
                    device=self.device,
                    rng=self.rng,
                    policy_state_weights=policy_state_weights,
                    anchor_reference_probabilities=anchor_reference_probabilities,
                    anchor_state_mask=anchor_state_mask,
                    anchor_coef=self.config.local_anchor_coef,
                    trust_reference_probabilities=trust_reference_probabilities,
                    trust_state_kl_budgets=trust_state_kl_budgets,
                    trust_penalty_coef=self.config.trust_penalty_coef,
                    trust_dual_lr=self.config.trust_dual_lr,
                )
            else:
                metrics = {
                    "policy_loss": 0.0,
                    "value_loss": 0.0,
                    "entropy": 0.0,
                    "approx_kl": 0.0,
                    "clip_fraction": 0.0,
                    "critic_head_grad_norm": 0.0,
                    "critic_head_weight_norm": 0.0,
                    "anchor_kl": 0.0,
                    "local_weight_mean": 0.0,
                    "trust_max_violation": 0.0,
                    "trust_mean_lambda": 0.0,
                    "trust_mean_state_kl": 0.0,
                }
            ppo_time = perf_counter() - ppo_started
            update_index += 1
            self.timesteps = next_timesteps
            evaluation_time = self._log_row(
                update_index,
                int(detection_ran),
                epochs,
                metrics,
                controller_event,
                controller_triggered,
                rollout_time_seconds=rollout_time,
                gae_time_seconds=gae_time,
                detection_time_seconds=detection_time,
                bootstrap_time_seconds=bootstrap_time,
                ppo_update_time_seconds=ppo_time,
                critic_reset_event=reset_critic,
                critic_reset_time_seconds=critic_reset_time,
                local_target_count=local_target_count,
                trust_mean_confidence=trust_mean_confidence,
                trust_mean_budget=trust_mean_budget,
            )
            self.rows[-1]["update_total_time_seconds"] = (
                perf_counter() - update_started
            )
            self.rollout_cusum_triggers = 0

    def _critic_reset_due(self, detection_ran: bool) -> bool:
        """Return true only on the low/non-high to high evidence edge."""
        if not detection_ran or self.last_detection is None:
            return False
        current_level = self.last_detection.evidence_level
        reset_due = (
            current_level == "high"
            and self.previous_detection_level != "high"
        )
        self.previous_detection_level = current_level
        return reset_due

    def _local_adaptation_plan(
        self,
        detection_ran: bool,
    ) -> Optional[
        tuple[np.ndarray, np.ndarray, np.ndarray, int]
    ]:
        """Construct localized state weights and an unaffected-state anchor."""
        if (
            not detection_ran
            or self.last_detection is None
        ):
            return None
        detection = self.last_detection
        if self.schedule_mode in {
            "decision_local_weight",
            "random_local_weight",
        }:
            triggered = detection.evidence_level == "high"
        else:
            triggered = bool(
                np.any(detection.confirmed_flip_mask)
                and detection.impact >= self.detector.config.delta0
                and detection.unresolved_mass
                <= self.detector.config.max_unresolved_mass
            )
        if not triggered:
            return None
        eligible = ~(detection.unresolved_mask | detection.tie_mask)
        confirmed = detection.confirmed_flip_mask & eligible
        target_mask = np.zeros(self.env.n_states, dtype=bool)
        if self.schedule_mode in {
            "decision_local_weight",
            "decision_local_state",
        }:
            target_mask = confirmed
        else:
            target_count = int(np.sum(confirmed))
            candidates = np.flatnonzero(eligible)
            if target_count > 0 and candidates.size > 0:
                selected = self.local_mask_rng.choice(
                    candidates,
                    size=min(target_count, int(candidates.size)),
                    replace=False,
                )
                target_mask[np.asarray(selected, dtype=int)] = True
        if not np.any(target_mask):
            return None
        weights = decision_local_state_weights(
            detection.state_occupancy,
            target_mask,
            beta=self.config.local_weight_beta,
        )
        reference_probabilities = policy_action_probabilities(
            self.model,
            self.env.n_states,
            self.device,
        )
        anchor_mask = eligible & ~target_mask
        self.last_anchor_mask = anchor_mask
        self.last_local_target_mask = target_mask
        return (
            weights,
            reference_probabilities,
            anchor_mask.astype(np.float32),
            int(np.sum(target_mask)),
        )

    def _select_epochs(
        self,
        next_timesteps: int,
        detection_ran: bool,
    ) -> tuple[int, str, bool]:
        if self.schedule_mode == "fixed":
            return self.config.update_epochs, "", False
        if self.schedule_mode == "fixed_base":
            return self.config.base_update_epochs, "", False
        if self.schedule_mode == "periodic":
            epochs = self.periodic_controller.epochs_for(next_timesteps)
            triggered = epochs == self.update_schedule.strong_epochs
            return epochs, "periodic" if triggered else "", triggered
        if self.schedule_mode == "drift":
            triggered = self.rollout_cusum_triggers > 0
            return (
                self.cusum_controller.epochs_for(triggered),
                "cusum" if triggered else "",
                triggered,
            )
        if self.schedule_mode == "oracle":
            epochs = self.scheduler.epochs_for_level(self.last_oracle_level)
            triggered = self.last_oracle_level == "high"
            return epochs, "oracle_high" if triggered else self.last_oracle_level, triggered

        if self.schedule_mode in {
            "decision_local_weight",
            "random_local_weight",
            "decision_local_state",
            "random_local_state",
        }:
            if detection_ran and self.last_detection is not None:
                if self.schedule_mode in {
                    "decision_local_weight",
                    "random_local_weight",
                }:
                    triggered = self.last_detection.evidence_level == "high"
                else:
                    triggered = bool(
                        np.any(self.last_detection.confirmed_flip_mask)
                        and self.last_detection.impact
                        >= self.detector.config.delta0
                        and self.last_detection.unresolved_mass
                        <= self.detector.config.max_unresolved_mass
                    )
            else:
                triggered = False
            if not triggered:
                return self.config.update_epochs, "", False
            event = (
                "decision_local_state"
                if self.schedule_mode == "decision_local_state"
                else "random_local_state"
                if self.schedule_mode == "random_local_state"
                else "decision_local_high"
                if self.schedule_mode == "decision_local_weight"
                else "random_local_high"
            )
            return self.config.update_epochs, event, True

        if self.schedule_mode in {
            "decision_state_trust",
            "random_state_trust",
        }:
            event = (
                f"state_trust_{self.last_detection.evidence_level}"
                if self.schedule_mode == "decision_state_trust"
                and detection_ran
                and self.last_detection is not None
                else f"random_state_trust_{self.last_detection.evidence_level}"
                if self.schedule_mode == "random_state_trust"
                and detection_ran
                and self.last_detection is not None
                else ""
            )
            return (
                self.config.update_epochs,
                event,
                bool(
                    detection_ran
                    and self.last_detection is not None
                    and self.last_detection.evidence_level == "high"
                ),
            )

        if self.schedule_mode == "decision_hold":
            epochs = self.hold_scheduler.epochs_for(self.last_detection)
            if not detection_ran or self.last_detection is None:
                return epochs, "", False
            if self.last_detection.evidence_level == "high":
                return epochs, "decision_hold_high", True
            if self.last_detection.evidence_level == "low":
                return epochs, "decision_hold_low", False
            return epochs, "decision_hold_uncertain", False

        if self.schedule_mode == "decision_hold_bounded":
            epochs = self.bounded_hold_scheduler.epochs_for(self.last_detection)
            if not detection_ran or self.last_detection is None:
                return epochs, "", False
            if self.last_detection.evidence_level == "high":
                return epochs, "decision_hold_high", True
            if self.last_detection.evidence_level == "low":
                event = (
                    "decision_hold_safety_update"
                    if epochs > 0
                    else "decision_hold_low"
                )
                return epochs, event, False
            return epochs, "decision_hold_uncertain", False

        if self.schedule_mode == "budgeted":
            epochs = self.budget_scheduler.epochs_for(self.last_detection)
            if not detection_ran or self.last_detection is None:
                return epochs, "", False
            if self.last_detection.evidence_level == "high":
                return epochs, "budgeted_high", True
            if self.last_detection.evidence_level == "low":
                event = "budgeted_low" if epochs == 0 else "budgeted_low_update"
                return epochs, event, False
            return epochs, "budgeted_uncertain", False

        epochs = self.scheduler.epochs_for(self.last_detection)
        if not detection_ran or self.last_detection is None:
            return epochs, "", False
        if self.last_detection.evidence_level == "high":
            event = (
                "decision_critic_reset_high"
                if self.schedule_mode == "decision_critic_reset"
                else "decision_high"
            )
            return epochs, event, True
        return epochs, self.last_detection.evidence_level, False

    def _collect_rollout(self, steps: int) -> tuple[RolloutBatch, float]:
        batch = RolloutBatch.empty(steps, self.env.n_states)
        last_done = False
        for index in range(steps):
            observation = encode_state(self.state, self.env.n_states)
            tensor = torch.as_tensor(
                observation[None],
                dtype=torch.float32,
                device=self.device,
            )
            with torch.no_grad():
                distribution, value_tensor = self.model.distribution_and_value(tensor)
                target_probabilities = distribution.probs
            behavior_probabilities = (
                (1.0 - self.config.behavior_epsilon) * target_probabilities
                + self.config.behavior_epsilon / self.env.n_actions
            )
            action_tensor = torch.multinomial(
                behavior_probabilities,
                num_samples=1,
            ).squeeze(-1)
            log_probability_tensor = torch.log(
                behavior_probabilities[0, action_tensor].clamp_min(1e-12)
            )
            action = int(action_tensor.item())
            state_before = self.state
            environment_step = self.env.global_step
            next_state, reward, terminated, truncated, info = self.env.step(action)
            done = bool(terminated or truncated)
            self.trajectory_rows.append(
                {
                    "timestep": environment_step,
                    "state": state_before,
                    "action": action,
                    "reward": float(reward),
                    "next_state": next_state,
                    "terminated": int(terminated),
                    "truncated": int(truncated),
                    "phase": info["phase"],
                    "episode_index": info["episode_index"],
                }
            )
            batch.observations[index] = observation
            batch.actions[index] = action
            batch.rewards[index] = float(reward)
            batch.dones[index] = float(done)
            batch.log_probabilities[index] = float(log_probability_tensor.item())
            batch.values[index] = float(value_tensor.item())
            self.monitor.append(
                TransitionRecord(
                    state=state_before,
                    action=action,
                    reward=float(reward),
                    next_state=next_state,
                )
            )
            last_done = done
            if done:
                self.episode_returns.append(float(info["episode_return"]))
                self.state, _ = self.env.reset()
            else:
                self.state = next_state

        final_observation = torch.as_tensor(
            encode_state(self.state, self.env.n_states)[None],
            dtype=torch.float32,
            device=self.device,
        )
        with torch.no_grad():
            _, final_value = self.model.distribution_and_value(final_observation)
        return batch, 0.0 if last_done else float(final_value.item())

    def _maybe_measure_reward_drift(self) -> None:
        if self.steps_since_detection < self.config.monitor_interval:
            return
        if len(self.monitor) < 2 * self.config.monitor_window:
            return
        self.steps_since_detection = 0
        records = list(self.monitor)
        reference_rewards = np.asarray(
            [record.reward for record in records[: self.config.monitor_window]],
            dtype=np.float64,
        )
        recent_rewards = np.asarray(
            [record.reward for record in records[self.config.monitor_window :]],
            dtype=np.float64,
        )
        mean_difference = float(recent_rewards.mean() - reference_rewards.mean())
        standard_error = float(
            np.sqrt(
                recent_rewards.var(ddof=1) / len(recent_rewards)
                + reference_rewards.var(ddof=1) / len(reference_rewards)
            )
        )
        self.last_cusum_mean_residual = mean_difference / max(standard_error, 0.02)
        if self.cusum_controller.update(self.last_cusum_mean_residual):
            self.rollout_cusum_triggers = 1

    def _maybe_detect(self) -> bool:
        if self.schedule_mode not in {
            "decision",
            "decision_critic_reset",
            "decision_local_weight",
            "random_local_weight",
            "decision_local_state",
            "random_local_state",
            "decision_state_trust",
            "random_state_trust",
            "decision_hold",
            "decision_hold_bounded",
            "budgeted",
        }:
            return False
        if self.steps_since_detection < self.config.monitor_interval:
            return False
        if len(self.monitor) < 2 * self.config.monitor_window:
            return False
        self.steps_since_detection = 0
        records = list(self.monitor)
        self.last_detection = self.detector.detect(
            records[: self.config.monitor_window],
            records[self.config.monitor_window :],
            run_bootstrap=True,
        )
        return True

    def _update_oracle_decision(self) -> None:
        current_time = max(0, self.env.global_step - 1)
        rewards, transitions = self.env.model_at(current_time)
        self.last_oracle_value = exact_policy_value(
            self.model,
            np.asarray(rewards, dtype=np.float64),
            np.asarray(transitions, dtype=np.float64),
            self.env.gamma,
            int(self.env.protocol["initial_state"]),
            self.device,
        )
        retention = (
            self.last_oracle_value / self.oracle_reference_value
            if self.oracle_reference_value > 0.0
            else 1.0
        )
        self.last_oracle_impact = max(0.0, 1.0 - retention)
        if self.last_oracle_impact >= 0.05:
            self.last_oracle_level = "high"
        elif self.last_oracle_impact >= 0.01:
            self.last_oracle_level = "uncertain"
        else:
            self.last_oracle_level = "low"

    def _log_row(
        self,
        update: int,
        detection_ran: int,
        epochs: int,
        metrics: Dict[str, float],
        controller_event: str,
        controller_triggered: bool,
        *,
        rollout_time_seconds: float,
        gae_time_seconds: float,
        detection_time_seconds: float,
        bootstrap_time_seconds: float,
        ppo_update_time_seconds: float,
        critic_reset_event: bool,
        critic_reset_time_seconds: float,
        local_target_count: int,
        trust_mean_confidence: float,
        trust_mean_budget: float,
    ) -> float:
        evaluation_started = perf_counter()
        rewards, transitions = self.env.model_at()
        exact_value = exact_policy_value(
            self.model,
            np.asarray(rewards, dtype=np.float64),
            np.asarray(transitions, dtype=np.float64),
            self.env.gamma,
            int(self.env.protocol["initial_state"]),
            self.device,
        )
        evaluation_time = perf_counter() - evaluation_started
        detection = self.last_detection
        current_action_probabilities = policy_action_probabilities(
            self.model,
            self.env.n_states,
            self.device,
        )
        if np.any(self.last_anchor_mask):
            probability_kl = np.sum(
                self.initial_action_probabilities
                * (
                    np.log(
                        np.clip(self.initial_action_probabilities, 1e-12, 1.0)
                    )
                    - np.log(np.clip(current_action_probabilities, 1e-12, 1.0))
                ),
                axis=1,
            )
            mean_unchanged_policy_kl = float(
                np.mean(probability_kl[self.last_anchor_mask])
            )
        else:
            mean_unchanged_policy_kl = 0.0
        row = {
            "update": update,
            "timesteps": self.timesteps,
            "environment_step": self.env.global_step,
            "phase": self.env.phase_at(),
            "schedule_mode": self.schedule_mode,
            "mean_episode_return": float(np.mean(self.episode_returns))
            if self.episode_returns
            else 0.0,
            "exact_policy_value": exact_value,
            "detection_ran": detection_ran,
            "controller_event": controller_event,
            "controller_triggered": int(controller_triggered),
            "cusum_positive": self.cusum_controller.positive_statistic,
            "cusum_negative": self.cusum_controller.negative_statistic,
            "cusum_trigger_count": self.cusum_controller.trigger_count,
            "reward_drift_effect": self.last_cusum_mean_residual,
            "impact": detection.impact if detection_ran and detection else "",
            "ci_lower": detection.impact_ci_lower
            if detection_ran and detection
            else "",
            "ci_upper": detection.impact_ci_upper
            if detection_ran and detection
            else "",
            "evidence_level": detection.evidence_level
            if detection_ran and detection
            else "",
            "unresolved_mass": detection.unresolved_mass
            if detection_ran and detection
            else "",
            "oracle_impact": self.last_oracle_impact
            if self.schedule_mode == "oracle"
            else "",
            "oracle_level": self.last_oracle_level
            if self.schedule_mode == "oracle"
            else "",
            "oracle_value": self.last_oracle_value
            if self.schedule_mode == "oracle"
            else "",
            "ppo_epochs": epochs,
            "ppo_update_ran": int(epochs > 0),
            "critic_reset_events": int(critic_reset_event),
            "critic_reset_count": self.critic_reset_count,
            "critic_reset_time_seconds": critic_reset_time_seconds,
            "local_target_states": int(local_target_count),
            "local_weight_beta": self.config.local_weight_beta,
            "local_anchor_coef": self.config.local_anchor_coef,
            "trust_mean_confidence": trust_mean_confidence,
            "trust_mean_budget": trust_mean_budget,
            "mean_unchanged_policy_kl": mean_unchanged_policy_kl,
            "rollout_time_seconds": rollout_time_seconds,
            "gae_time_seconds": gae_time_seconds,
            "detection_time_seconds": detection_time_seconds,
            "bootstrap_time_seconds": bootstrap_time_seconds,
            "ppo_update_time_seconds": ppo_update_time_seconds,
            "policy_evaluation_time_seconds": evaluation_time,
            **metrics,
        }
        self.rows.append(row)
        return evaluation_time

    def write_log(self, path: Path) -> None:
        if not self.rows:
            raise ValueError("no training rows to write")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)

    def write_trajectory(self, path: Path) -> None:
        if not self.trajectory_rows:
            raise ValueError("no trajectory rows to write")
        path.parent.mkdir(parents=True, exist_ok=True)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "wt", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(self.trajectory_rows[0]))
            writer.writeheader()
            writer.writerows(self.trajectory_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train PPO on the finite arena with optional evidence scheduling."
    )
    parser.add_argument("--mode", choices=["pretrain", "adapt"], default="adapt")
    parser.add_argument("--scenario", choices=SCENARIOS, default="local_flip")
    parser.add_argument(
        "--schedule",
        choices=[
            "fixed",
            "fixed_base",
            "periodic",
            "drift",
            "decision",
            "decision_critic_reset",
            "decision_local_weight",
            "random_local_weight",
            "decision_local_state",
            "random_local_state",
            "decision_state_trust",
            "random_state_trust",
            "decision_hold",
            "decision_hold_bounded",
            "budgeted",
            "oracle",
        ],
        default="decision",
    )
    parser.add_argument("--timesteps", type=int, default=20_000)
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--update-epochs", type=int, default=6)
    parser.add_argument("--base-epochs", type=int, default=3)
    parser.add_argument("--strong-epochs", type=int, default=9)
    parser.add_argument("--minibatch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--entropy-coef", type=float, default=0.02)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--behavior-epsilon", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20260916)
    parser.add_argument("--change-step", type=int, default=4_000)
    parser.add_argument("--monitor-window", type=int, default=1_500)
    parser.add_argument("--monitor-interval", type=int, default=256)
    parser.add_argument("--monitor-min-visits", type=int, default=2)
    parser.add_argument("--bootstrap-samples", type=int, default=60)
    parser.add_argument("--bootstrap-block-length", type=int, default=10)
    parser.add_argument("--critic-reset-fraction", type=float, default=0.5)
    parser.add_argument("--local-weight-beta", type=float, default=2.0)
    parser.add_argument("--local-anchor-coef", type=float, default=1.0)
    parser.add_argument("--trust-base-kl", type=float, default=0.010)
    parser.add_argument("--trust-uncertain-span", type=float, default=0.040)
    parser.add_argument("--trust-high-span", type=float, default=0.090)
    parser.add_argument("--trust-penalty-coef", type=float, default=0.5)
    parser.add_argument("--trust-dual-lr", type=float, default=0.05)
    parser.add_argument("--periodic-interval", type=int, default=1_024)
    parser.add_argument("--cusum-threshold", type=float, default=1.0)
    parser.add_argument("--cusum-allowance", type=float, default=0.1)
    parser.add_argument("--cusum-warmup", type=int, default=4)
    parser.add_argument("--cusum-baseline-rate", type=float, default=0.05)
    parser.add_argument("--max-hold-rounds", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--protocol-path", type=Path, default=None)
    parser.add_argument("--load-checkpoint", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--trajectory-path", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scenario = "stable" if args.mode == "pretrain" else args.scenario
    schedule_mode = "fixed" if args.mode == "pretrain" else args.schedule
    checkpoint = args.checkpoint or Path(
        "results/arena_ppo_pretrained.pt"
        if args.mode == "pretrain"
        else f"results/arena_ppo_{scenario}_{schedule_mode}.pt"
    )
    log_path = args.log_path or Path(
        "results/arena_ppo_pretrained.csv"
        if args.mode == "pretrain"
        else f"results/arena_ppo_{scenario}_{schedule_mode}.csv"
    )
    config = ArenaPPOConfig(
        timesteps=args.timesteps,
        rollout_steps=args.rollout_steps,
        update_epochs=args.update_epochs,
        base_update_epochs=args.base_epochs,
        strong_update_epochs=args.strong_epochs,
        minibatch_size=args.minibatch_size,
        learning_rate=args.learning_rate,
        entropy_coef=args.entropy_coef,
        behavior_epsilon=args.behavior_epsilon,
        hidden_size=args.hidden_size,
        seed=args.seed,
        change_step=args.change_step,
        monitor_window=args.monitor_window,
        monitor_interval=args.monitor_interval,
        monitor_min_visits=args.monitor_min_visits,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_block_length=args.bootstrap_block_length,
        critic_reset_fraction=args.critic_reset_fraction,
        local_weight_beta=args.local_weight_beta,
        local_anchor_coef=args.local_anchor_coef,
        trust_base_kl=args.trust_base_kl,
        trust_uncertain_span=args.trust_uncertain_span,
        trust_high_span=args.trust_high_span,
        trust_penalty_coef=args.trust_penalty_coef,
        trust_dual_lr=args.trust_dual_lr,
        periodic_interval=args.periodic_interval,
        cusum_threshold=args.cusum_threshold,
        cusum_allowance=args.cusum_allowance,
        cusum_warmup=args.cusum_warmup,
        cusum_baseline_rate=args.cusum_baseline_rate,
        max_hold_rounds=args.max_hold_rounds,
        device=args.device,
    )
    trainer = ArenaPPOTrainer(
        config,
        scenario=scenario,
        schedule_mode=schedule_mode,
        checkpoint_input=args.load_checkpoint,
        protocol_path=args.protocol_path,
    )
    trainer.train()
    trainer.write_log(log_path)
    if args.trajectory_path is not None:
        trainer.write_trajectory(args.trajectory_path)
    save_checkpoint(
        checkpoint,
        trainer.model,
        trainer.optimizer,
        config,
        scenario,
        trainer.timesteps,
    )
    final = trainer.rows[-1]
    final_event = (
        str(final["controller_event"])
        or str(final["evidence_level"])
        or "none"
    )
    print(
        f"mode={args.mode} scenario={scenario} schedule={schedule_mode} "
        f"timesteps={trainer.timesteps} exact_value={final['exact_policy_value']:.4f} "
        f"last_event={final_event}"
    )
    print(f"checkpoint={checkpoint}")
    print(f"log={log_path}")


if __name__ == "__main__":
    main()
