"""Search procedures for building strong S-boxes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .fitness import FitnessConfig, compute_fitness
from .metrics import SBoxMetrics, compute_metrics
from .sbox import ensure_rng, generate_random_sbox, pmx_crossover, random_swap_mutation, validate_sbox


@dataclass
class SBoxCandidate:
    sbox: np.ndarray
    metrics: SBoxMetrics
    fitness: float

    def to_record(
        self,
        algorithm: str,
        run_id: int,
        iteration: int,
        evaluations: int,
        extra: Dict[str, float] | None = None,
    ) -> Dict[str, float]:
        record = {
            "algorithm": algorithm,
            "run": run_id,
            "iteration": iteration,
            "evaluations": evaluations,
            "fitness": float(self.fitness),
            "min_nl": int(self.metrics.min_component_nl),
            "worst_mask": int(self.metrics.worst_mask),
            "du": int(self.metrics.differential_uniformity),
            "degree": int(self.metrics.algebraic_degree),
            "sac_deviation": float(self.metrics.sac_deviation),
            "bic_abs_mean": float(self.metrics.bic_abs_mean),
            "fixed_points": int(self.metrics.fixed_points),
            "opp_fixed_points": int(self.metrics.opposite_fixed_points),
        }
        if extra:
            record.update(extra)
        return record


class SBoxEvaluator:
    def __init__(self, fitness_config: FitnessConfig | None = None) -> None:
        self.config = fitness_config or FitnessConfig()

    def evaluate(self, values: Sequence[int]) -> SBoxCandidate:
        arr = np.asarray(values, dtype=np.uint8)
        validate_sbox(arr)
        metrics = compute_metrics(arr)
        fitness = compute_fitness(metrics, self.config)
        return SBoxCandidate(arr, metrics, fitness)


@dataclass
class EvolutionConfig:
    population_size: int = 30
    generations: int = 80
    elite_fraction: float = 0.1
    tournament_size: int = 3
    crossover_rate: float = 0.8
    min_swaps: int = 1
    max_swaps: int = 4

    def __post_init__(self) -> None:
        if self.population_size < 2:
            raise ValueError("Population must contain at least two individuals")
        if self.min_swaps <= 0 or self.max_swaps < self.min_swaps:
            raise ValueError("Swap counts must be positive and non-decreasing")
        if not 0 <= self.elite_fraction <= 0.5:
            raise ValueError("Elite fraction should be in [0, 0.5]")


def _record_candidate(
    records: List[Dict[str, float]],
    candidate: SBoxCandidate,
    algorithm: str,
    run_id: int,
    iteration: int,
    evaluations: int,
    extra: Dict[str, float] | None = None,
) -> None:
    records.append(candidate.to_record(algorithm, run_id, iteration, evaluations, extra))


def run_random_search(
    evaluator: SBoxEvaluator,
    num_samples: int = 200,
    rng: np.random.Generator | None = None,
    run_id: int = 0,
) -> Tuple[SBoxCandidate, List[Dict[str, float]]]:
    gen = ensure_rng(rng)
    records: List[Dict[str, float]] = []
    best: SBoxCandidate | None = None
    for idx in range(num_samples):
        candidate = evaluator.evaluate(generate_random_sbox(gen))
        improved = best is None or candidate.fitness > best.fitness
        if improved:
            best = candidate
        _record_candidate(
            records,
            candidate,
            "random",
            run_id,
            idx,
            idx + 1,
            {"best_so_far": float(best.fitness) if best else float(candidate.fitness), "improved": float(improved)},
        )
    assert best is not None
    return best, records


def run_hill_climb(
    evaluator: SBoxEvaluator,
    num_restarts: int = 5,
    iterations: int = 2000,
    mutations_per_step: int = 2,
    rng: np.random.Generator | None = None,
) -> Tuple[SBoxCandidate, List[Dict[str, float]]]:
    gen = ensure_rng(rng)
    records: List[Dict[str, float]] = []
    global_best: SBoxCandidate | None = None
    eval_counter = 0
    for run_id in range(num_restarts):
        current = evaluator.evaluate(generate_random_sbox(gen))
        eval_counter += 1
        if global_best is None or current.fitness > global_best.fitness:
            global_best = current
        _record_candidate(records, current, "hill", run_id, 0, eval_counter, {"accepted": 1.0})
        for it in range(1, iterations + 1):
            mutated = random_swap_mutation(current.sbox, gen, num_swaps=mutations_per_step)
            candidate = evaluator.evaluate(mutated)
            eval_counter += 1
            accepted = float(candidate.fitness >= current.fitness)
            if accepted:
                current = candidate
            if candidate.fitness > (global_best.fitness if global_best else -np.inf):
                global_best = candidate
            _record_candidate(
                records,
                candidate,
                "hill",
                run_id,
                it,
                eval_counter,
                {
                    "accepted": accepted,
                    "best_so_far": float(global_best.fitness),
                },
            )
    assert global_best is not None
    return global_best, records


def _tournament_select(population: List[SBoxCandidate], rng: np.random.Generator, size: int) -> SBoxCandidate:
    idx = rng.integers(0, len(population), size=size)
    contestants = [population[int(i)] for i in idx]
    return max(contestants, key=lambda c: c.fitness)


def run_evolutionary(
    evaluator: SBoxEvaluator,
    config: EvolutionConfig | None = None,
    rng: np.random.Generator | None = None,
    run_id: int = 0,
) -> Tuple[SBoxCandidate, List[Dict[str, float]]]:
    cfg = config or EvolutionConfig()
    gen = ensure_rng(rng)
    records: List[Dict[str, float]] = []
    population = [evaluator.evaluate(generate_random_sbox(gen)) for _ in range(cfg.population_size)]
    eval_counter = cfg.population_size
    best = max(population, key=lambda c: c.fitness)
    for idx, cand in enumerate(population):
        _record_candidate(records, cand, "evolution", run_id, -1, idx + 1, {"best_so_far": float(best.fitness)})
    for generation in range(cfg.generations):
        elite_count = max(1, int(cfg.elite_fraction * cfg.population_size))
        elites = sorted(population, key=lambda c: c.fitness, reverse=True)[:elite_count]
        new_population: List[SBoxCandidate] = [c for c in elites]
        while len(new_population) < cfg.population_size:
            parent1 = _tournament_select(population, gen, cfg.tournament_size)
            parent2 = _tournament_select(population, gen, cfg.tournament_size)
            if gen.random() < cfg.crossover_rate:
                child_perm = pmx_crossover(parent1.sbox, parent2.sbox, gen)
            else:
                child_perm = parent1.sbox.copy()
            swaps = int(gen.integers(cfg.min_swaps, cfg.max_swaps + 1))
            child_perm = random_swap_mutation(child_perm, gen, num_swaps=swaps)
            if not validate_sbox(child_perm, raise_on_error=False):
                child_perm = generate_random_sbox(gen)
            candidate = evaluator.evaluate(child_perm)
            eval_counter += 1
            if candidate.fitness > best.fitness:
                best = candidate
            new_population.append(candidate)
            _record_candidate(
                records,
                candidate,
                "evolution",
                run_id,
                generation,
                eval_counter,
                {"best_so_far": float(best.fitness), "swaps": float(swaps)},
            )
        population = new_population
    return best, records


__all__ = [
    "SBoxCandidate",
    "SBoxEvaluator",
    "EvolutionConfig",
    "run_random_search",
    "run_hill_climb",
    "run_evolutionary",
]
