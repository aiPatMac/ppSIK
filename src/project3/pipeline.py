"""High-level helpers to run Project 3 experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from .fitness import FitnessConfig
from .search import (
    EvolutionConfig,
    SBoxCandidate,
    SBoxEvaluator,
    run_evolutionary,
    run_hill_climb,
    run_random_search,
)
from .sbox import serialize_sbox


def _rng_from_seed(seed: int | None) -> np.random.Generator:
    return np.random.default_rng(seed)


def _records_to_df(records: List[Dict[str, float]]) -> pd.DataFrame:
    return pd.DataFrame.from_records(records)


def summarize_candidate(candidate: SBoxCandidate) -> Dict[str, object]:
    metrics = candidate.metrics
    summary = {
        "fitness": candidate.fitness,
        "min_component_nl": metrics.min_component_nl,
        "worst_mask": metrics.worst_mask,
        "differential_uniformity": metrics.differential_uniformity,
        "algebraic_degree": metrics.algebraic_degree,
        "sac_deviation": metrics.sac_deviation,
        "bic_abs_mean": metrics.bic_abs_mean,
        "fixed_points": metrics.fixed_points,
        "opposite_fixed_points": metrics.opposite_fixed_points,
        "sbox_hex": serialize_sbox(candidate.sbox),
    }
    return summary


def run_baseline(
    num_samples: int = 250,
    seed: int | None = 0,
    fitness_config: FitnessConfig | None = None,
) -> Tuple[SBoxCandidate, pd.DataFrame]:
    rng = _rng_from_seed(seed)
    evaluator = SBoxEvaluator(fitness_config)
    best, records = run_random_search(evaluator, num_samples=num_samples, rng=rng)
    return best, _records_to_df(records)


def run_hill_experiments(
    num_restarts: int = 6,
    iterations: int = 1500,
    mutations_per_step: int = 2,
    seed: int | None = 1,
    fitness_config: FitnessConfig | None = None,
) -> Tuple[SBoxCandidate, pd.DataFrame]:
    rng = _rng_from_seed(seed)
    evaluator = SBoxEvaluator(fitness_config)
    best, records = run_hill_climb(
        evaluator,
        num_restarts=num_restarts,
        iterations=iterations,
        mutations_per_step=mutations_per_step,
        rng=rng,
    )
    return best, _records_to_df(records)


def run_evolution_experiments(
    evo_config: EvolutionConfig | None = None,
    seed: int | None = 2,
    fitness_config: FitnessConfig | None = None,
) -> Tuple[SBoxCandidate, pd.DataFrame]:
    rng = _rng_from_seed(seed)
    evaluator = SBoxEvaluator(fitness_config)
    best, records = run_evolutionary(evaluator, config=evo_config, rng=rng)
    return best, _records_to_df(records)


def save_summary(path: str | Path, candidate: SBoxCandidate) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = summarize_candidate(candidate)
    with open(path, "w", encoding="utf-8") as fh:
        for key, value in summary.items():
            fh.write(f"{key}: {value}\n")


__all__ = [
    "summarize_candidate",
    "run_baseline",
    "run_hill_experiments",
    "run_evolution_experiments",
    "save_summary",
]
