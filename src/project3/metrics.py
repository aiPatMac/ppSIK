"""Metric computation for 8x8 S-boxes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from .sbox import INPUT_BITS, OUTPUT_BITS, SBOX_SIZE, validate_sbox


def _popcount(value: int) -> int:
    return bin(int(value)).count("1")


@dataclass
class SBoxMetrics:
    """Container for the metrics we track."""

    min_component_nl: int
    worst_mask: int
    differential_uniformity: int
    sac_matrix: np.ndarray
    sac_deviation: float
    bic_matrix: np.ndarray
    bic_abs_mean: float
    algebraic_degree: int
    fixed_points: int
    opposite_fixed_points: int

    def to_dict(self) -> Dict[str, float]:
        return {
            "min_component_nl": int(self.min_component_nl),
            "worst_mask": int(self.worst_mask),
            "differential_uniformity": int(self.differential_uniformity),
            "sac_deviation": float(self.sac_deviation),
            "bic_abs_mean": float(self.bic_abs_mean),
            "algebraic_degree": int(self.algebraic_degree),
            "fixed_points": int(self.fixed_points),
            "opposite_fixed_points": int(self.opposite_fixed_points),
        }


def _build_parity_table() -> np.ndarray:
    table = np.zeros((SBOX_SIZE, SBOX_SIZE), dtype=np.uint8)
    for mask in range(SBOX_SIZE):
        for value in range(SBOX_SIZE):
            table[mask, value] = _popcount(mask & value) & 1
    return table


PARITY_TABLE = _build_parity_table()
MASK_RANGE = range(1, SBOX_SIZE)


def _fwht_pm1(vec: np.ndarray) -> np.ndarray:
    out = vec.astype(np.int16, copy=True)
    h = 1
    size = out.size
    while h < size:
        step = h * 2
        for i in range(0, size, step):
            j_end = i + h
            for j in range(i, j_end):
                x = out[j]
                y = out[j + h]
                out[j] = x + y
                out[j + h] = x - y
        h = step
    return out


def boolean_nonlinearity(truth_table: np.ndarray) -> int:
    pm1 = 1 - 2 * truth_table.astype(np.int16)
    spectrum = _fwht_pm1(pm1)
    max_abs = int(np.max(np.abs(spectrum)))
    return 128 - max_abs // 2


def minimum_component_nonlinearity(sbox: np.ndarray) -> Tuple[int, int]:
    values = np.asarray(sbox, dtype=np.uint8)
    min_nl = 255
    worst_mask = 0
    for mask in MASK_RANGE:
        truth = PARITY_TABLE[mask, values]
        nl = boolean_nonlinearity(truth)
        if nl < min_nl:
            min_nl = nl
            worst_mask = mask
    return int(min_nl), int(worst_mask)


def differential_uniformity(sbox: np.ndarray) -> int:
    outputs = np.asarray(sbox, dtype=np.uint8)
    indices = np.arange(SBOX_SIZE, dtype=np.uint16)
    du = 0
    for dx in range(1, SBOX_SIZE):
        shifted = outputs[np.bitwise_xor(indices, dx)]
        diffs = np.bitwise_xor(outputs, shifted)
        counts = np.bincount(diffs, minlength=SBOX_SIZE)
        local_max = int(np.max(counts))
        if local_max > du:
            du = local_max
    return du


def strict_avalanche_matrix(sbox: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
    outputs = np.asarray(sbox, dtype=np.uint8)
    indices = np.arange(SBOX_SIZE, dtype=np.uint16)
    sac = np.zeros((INPUT_BITS, OUTPUT_BITS), dtype=np.float64)
    flip_records = np.zeros((INPUT_BITS, SBOX_SIZE, OUTPUT_BITS), dtype=np.uint8)
    for i in range(INPUT_BITS):
        flipped = outputs[np.bitwise_xor(indices, 1 << i)]
        delta = np.bitwise_xor(outputs, flipped)
        bits = ((delta[:, None] >> np.arange(OUTPUT_BITS, dtype=np.uint8)) & 1).astype(np.uint8)
        sac[i] = bits.mean(axis=0)
        flip_records[i] = bits
    deviation = float(np.mean(np.abs(sac - 0.5)))
    return sac, deviation, flip_records


def _binary_correlation(col_a: np.ndarray, col_b: np.ndarray) -> float:
    a = col_a.astype(np.float64)
    b = col_b.astype(np.float64)
    da = a - a.mean()
    db = b - b.mean()
    denom = np.sqrt(np.mean(da * da) * np.mean(db * db))
    if denom == 0:
        return 0.0
    return float(np.mean(da * db) / denom)


def bic_correlations(flip_records: np.ndarray) -> Tuple[np.ndarray, float]:
    bic = np.zeros((OUTPUT_BITS, OUTPUT_BITS), dtype=np.float64)
    for input_bit in range(INPUT_BITS):
        records = flip_records[input_bit]
        for j in range(OUTPUT_BITS):
            for k in range(j + 1, OUTPUT_BITS):
                corr = _binary_correlation(records[:, j], records[:, k])
                bic[j, k] += corr
                bic[k, j] += corr
    bic /= INPUT_BITS
    abs_mean = float(np.mean(np.abs(bic[np.triu_indices(OUTPUT_BITS, k=1)])))
    return bic, abs_mean


def algebraic_degree(sbox: np.ndarray) -> int:
    outputs = np.asarray(sbox, dtype=np.uint8)
    bits = ((outputs[:, None] >> np.arange(OUTPUT_BITS, dtype=np.uint8)) & 1).T
    max_degree = 0
    for truth in bits:
        anf = truth.astype(np.uint8, copy=True)
        for i in range(INPUT_BITS):
            step = 1 << i
            for start in range(0, SBOX_SIZE, step * 2):
                for j in range(step):
                    idx = start + j
                    anf[idx + step] ^= anf[idx]
        indices = np.nonzero(anf)[0]
        if indices.size:
            deg = max(_popcount(int(idx)) for idx in indices)
            if deg > max_degree:
                max_degree = deg
    return max_degree


def count_fixed_points(sbox: np.ndarray) -> Tuple[int, int]:
    outputs = np.asarray(sbox, dtype=np.uint8)
    fixed = int(np.sum(outputs == np.arange(SBOX_SIZE, dtype=np.uint8)))
    opposite = int(np.sum(outputs == np.bitwise_xor(np.arange(SBOX_SIZE, dtype=np.uint8), 0xFF)))
    return fixed, opposite


def compute_metrics(sbox: np.ndarray) -> SBoxMetrics:
    validate_sbox(sbox)
    sbox = np.asarray(sbox, dtype=np.uint8)
    min_nl, worst_mask = minimum_component_nonlinearity(sbox)
    du = differential_uniformity(sbox)
    sac, sac_dev, flips = strict_avalanche_matrix(sbox)
    bic, bic_mean = bic_correlations(flips)
    degree = algebraic_degree(sbox)
    fixed, opposite = count_fixed_points(sbox)
    return SBoxMetrics(
        min_component_nl=min_nl,
        worst_mask=worst_mask,
        differential_uniformity=du,
        sac_matrix=sac,
        sac_deviation=sac_dev,
        bic_matrix=bic,
        bic_abs_mean=bic_mean,
        algebraic_degree=degree,
        fixed_points=fixed,
        opposite_fixed_points=opposite,
    )


__all__ = [
    "SBoxMetrics",
    "boolean_nonlinearity",
    "minimum_component_nonlinearity",
    "differential_uniformity",
    "strict_avalanche_matrix",
    "bic_correlations",
    "algebraic_degree",
    "count_fixed_points",
    "compute_metrics",
]
