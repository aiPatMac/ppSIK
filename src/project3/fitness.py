"""Fitness aggregation for S-box search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from .metrics import SBoxMetrics


@dataclass
class FitnessConfig:
    nl_weight: float = 100.0
    nl_bonus: float = 250.0
    nl_target: int = 112
    du_target: int = 4
    du_weight: float = 12.0
    degree_weight: float = 8.0
    sac_weight: float = 400.0
    bic_weight: float = 120.0
    fixed_weight: float = 80.0
    opposite_weight: float = 80.0


def compute_fitness(metrics: SBoxMetrics, config: FitnessConfig | None = None) -> float:
    cfg = config or FitnessConfig()
    score = metrics.min_component_nl * cfg.nl_weight
    if metrics.min_component_nl >= cfg.nl_target:
        score += cfg.nl_bonus
    du_penalty = max(0, metrics.differential_uniformity - cfg.du_target) * cfg.du_weight
    score -= du_penalty
    score += metrics.algebraic_degree * cfg.degree_weight
    score -= metrics.sac_deviation * cfg.sac_weight
    score -= metrics.bic_abs_mean * cfg.bic_weight
    score -= metrics.fixed_points * cfg.fixed_weight
    score -= metrics.opposite_fixed_points * cfg.opposite_weight
    return float(score)


def fitness_breakdown(metrics: SBoxMetrics, config: FitnessConfig | None = None) -> Dict[str, float]:
    cfg = config or FitnessConfig()
    base = metrics.min_component_nl * cfg.nl_weight
    return {
        "score": compute_fitness(metrics, cfg),
        "nl": base,
        "nl_bonus": cfg.nl_bonus if metrics.min_component_nl >= cfg.nl_target else 0.0,
        "du_penalty": max(0, metrics.differential_uniformity - cfg.du_target) * cfg.du_weight,
        "degree_reward": metrics.algebraic_degree * cfg.degree_weight,
        "sac_penalty": metrics.sac_deviation * cfg.sac_weight,
        "bic_penalty": metrics.bic_abs_mean * cfg.bic_weight,
        "fixed_penalty": metrics.fixed_points * cfg.fixed_weight,
        "opp_penalty": metrics.opposite_fixed_points * cfg.opposite_weight,
    }


__all__ = ["FitnessConfig", "compute_fitness", "fitness_breakdown"]
