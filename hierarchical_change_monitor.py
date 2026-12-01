"""Hierarchical Beta-Binomial monitor for decision-relevant rate changes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HierarchicalMonitorConfig:
    context_prior_strength: float = 50.0
    window_prior_strength: float = 50.0
    posterior_samples: int = 1_000
    delta0: float = 0.03
    delta1: float = 0.15
    ranking_margin: float = 0.005
    min_switch_effect: float = 0.01
    max_unresolved_mass: float = 0.20
    confidence_level: float = 0.95
    random_seed: int = 20272101

    def __post_init__(self) -> None:
        if self.context_prior_strength <= 0.0:
            raise ValueError("context_prior_strength must be positive")
        if self.window_prior_strength <= 0.0:
            raise ValueError("window_prior_strength must be positive")
        if self.posterior_samples < 100:
            raise ValueError("posterior_samples must be at least 100")
        if not 0.0 <= self.delta0 < self.delta1 <= 1.0:
            raise ValueError("expected 0 <= delta0 < delta1 <= 1")
        if self.ranking_margin < 0.0:
            raise ValueError("ranking_margin cannot be negative")
        if self.min_switch_effect < 0.0:
            raise ValueError("min_switch_effect cannot be negative")
        if not 0.0 <= self.max_unresolved_mass <= 1.0:
            raise ValueError("max_unresolved_mass must be in [0, 1]")
        if not 0.0 < self.confidence_level < 1.0:
            raise ValueError("confidence_level must be in (0, 1)")


@dataclass(frozen=True)
class HierarchicalDetectionResult:
    impact: float
    impact_ci_lower: float
    impact_ci_upper: float
    evidence_level: str
    unresolved_mass: float
    reference_rates: np.ndarray
    recent_rates: np.ndarray
    reference_best_actions: np.ndarray
    recent_best_actions: np.ndarray
    context_change_probabilities: np.ndarray
    occupancy: np.ndarray
    decision_confidence: float


def _posterior_parameters(
    counts: np.ndarray,
    successes: np.ndarray,
    context_rates: np.ndarray,
    prior_strength: float,
) -> tuple[np.ndarray, np.ndarray]:
    successes = np.clip(successes, 0.0, counts)
    alpha = successes + prior_strength * context_rates
    beta = counts - successes + prior_strength * (1.0 - context_rates)
    return np.maximum(alpha, 1e-6), np.maximum(beta, 1e-6)


def hierarchical_change(
    reference_counts: np.ndarray,
    reference_successes: np.ndarray,
    recent_counts: np.ndarray,
    recent_successes: np.ndarray,
    config: HierarchicalMonitorConfig | None = None,
) -> HierarchicalDetectionResult:
    """Compare per-context best actions under partial pooling.

    The hierarchy is:

        action-level pooled rate -> context long-run rate -> window posterior

    This is a deliberately small empirical-Bayes prototype. It is not a full
    spatio-temporal model.
    """
    config = config or HierarchicalMonitorConfig()
    reference_counts = np.asarray(reference_counts, dtype=np.float64)
    reference_successes = np.asarray(reference_successes, dtype=np.float64)
    recent_counts = np.asarray(recent_counts, dtype=np.float64)
    recent_successes = np.asarray(recent_successes, dtype=np.float64)
    if not (
        reference_counts.shape
        == reference_successes.shape
        == recent_counts.shape
        == recent_successes.shape
    ):
        raise ValueError("counts and successes must have identical shapes")
    if reference_counts.ndim != 2:
        raise ValueError("expected context x action count matrices")
    if np.any(reference_counts < 0.0) or np.any(recent_counts < 0.0):
        raise ValueError("counts must be non-negative")
    reference_successes = np.clip(reference_successes, 0.0, reference_counts)
    recent_successes = np.clip(recent_successes, 0.0, recent_counts)

    combined_counts = reference_counts + recent_counts
    combined_successes = reference_successes + recent_successes
    action_counts = combined_counts.sum(axis=0)
    action_successes = combined_successes.sum(axis=0)
    action_prior = (action_successes + 1.0) / (action_counts + 2.0)
    context_rates = (
        combined_successes
        + config.context_prior_strength * action_prior[None, :]
    ) / (
        combined_counts + config.context_prior_strength
    )

    reference_alpha, reference_beta = _posterior_parameters(
        reference_counts,
        reference_successes,
        context_rates,
        config.window_prior_strength,
    )
    recent_alpha, recent_beta = _posterior_parameters(
        recent_counts,
        recent_successes,
        context_rates,
        config.window_prior_strength,
    )

    rng = np.random.default_rng(config.random_seed)
    sample_shape = (
        config.posterior_samples,
        reference_counts.shape[0],
        reference_counts.shape[1],
    )
    recent_samples = rng.beta(recent_alpha, recent_beta, size=sample_shape)
    recent_best_samples = np.argmax(recent_samples, axis=2)

    context_totals = recent_counts.sum(axis=1)
    occupancy = context_totals / max(float(context_totals.sum()), 1.0)
    reference_rates = reference_alpha / (reference_alpha + reference_beta)
    recent_rates = recent_alpha / (recent_alpha + recent_beta)
    reference_best = np.argmax(reference_rates, axis=1)
    recent_best = np.argmax(recent_rates, axis=1)
    reference_order = np.argsort(reference_rates, axis=1)
    recent_order = np.argsort(recent_rates, axis=1)
    reference_margin = (
        reference_rates[np.arange(reference_rates.shape[0]), reference_order[:, -1]]
        - reference_rates[np.arange(reference_rates.shape[0]), reference_order[:, -2]]
    )
    recent_margin = (
        recent_rates[np.arange(recent_rates.shape[0]), recent_order[:, -1]]
        - recent_rates[np.arange(recent_rates.shape[0]), recent_order[:, -2]]
    )
    comparable = (
        (reference_margin > config.ranking_margin)
        & (recent_margin > config.ranking_margin)
    )
    unresolved_mass = float(np.dot(occupancy, (~comparable).astype(np.float64)))
    changed_contexts = comparable & (recent_best != reference_best)
    context_indices = np.arange(reference_counts.shape[0])
    batch_indices = np.arange(config.posterior_samples)[:, None]
    new_best_samples = recent_samples[
        batch_indices,
        context_indices[None, :],
        recent_best[None, :],
    ]
    old_best_samples = recent_samples[
        batch_indices,
        context_indices[None, :],
        reference_best[None, :],
    ]
    material_change = (
        new_best_samples - old_best_samples > config.min_switch_effect
    ) & changed_contexts[None, :]
    impact_samples = material_change.astype(np.float64) @ occupancy
    alpha = (1.0 - config.confidence_level) / 2.0
    lower = float(np.quantile(impact_samples, alpha))
    upper = float(np.quantile(impact_samples, 1.0 - alpha))
    impact = float(np.mean(impact_samples))
    if unresolved_mass > config.max_unresolved_mass:
        evidence = "uncertain"
    elif lower >= config.delta1:
        evidence = "high"
    elif upper <= config.delta0:
        evidence = "low"
    else:
        evidence = "uncertain"

    context_change_probabilities = material_change.mean(axis=0)
    reference_confidence = np.ones(reference_counts.shape[0], dtype=np.float64)
    recent_confidence = np.max(
        np.mean(
            recent_best_samples[:, :, None]
            == np.arange(recent_counts.shape[1])[None, None, :],
            axis=0,
        ),
        axis=1,
    )
    decision_confidence = float(
        np.dot(
            occupancy,
            0.5 * (reference_confidence + recent_confidence),
        )
    )
    return HierarchicalDetectionResult(
        impact=impact,
        impact_ci_lower=min(lower, impact),
        impact_ci_upper=max(upper, impact),
        evidence_level=evidence,
        unresolved_mass=unresolved_mass,
        reference_rates=reference_rates,
        recent_rates=recent_rates,
        reference_best_actions=reference_best,
        recent_best_actions=recent_best,
        context_change_probabilities=context_change_probabilities,
        occupancy=occupancy,
        decision_confidence=decision_confidence,
    )
