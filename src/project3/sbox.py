"""Representation helpers for 8x8 S-box permutations."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

SBOX_SIZE = 256
INPUT_BITS = 8
OUTPUT_BITS = 8


def ensure_rng(rng: np.random.Generator | None = None) -> np.random.Generator:
    """Return a numpy Generator, creating a default one if needed."""
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def validate_sbox(values: Sequence[int], raise_on_error: bool = True) -> bool:
    """Check whether *values* encodes a valid 8-bit permutation."""
    arr = np.asarray(values, dtype=np.uint16)
    ok = arr.size == SBOX_SIZE and arr.min() == 0 and arr.max() == 255 and len(np.unique(arr)) == SBOX_SIZE
    if not ok and raise_on_error:
        raise ValueError("Invalid S-box: expected permutation of 0..255")
    return bool(ok)


def generate_random_sbox(rng: np.random.Generator | None = None) -> np.ndarray:
    """Sample a random permutation represented as uint8 numpy array."""
    gen = ensure_rng(rng)
    return gen.permutation(np.arange(SBOX_SIZE, dtype=np.uint8))


def random_swap_mutation(values: np.ndarray, rng: np.random.Generator | None = None, num_swaps: int = 1) -> np.ndarray:
    """Return a mutated copy by performing *num_swaps* random position swaps."""
    if num_swaps <= 0:
        return values.copy()
    gen = ensure_rng(rng)
    child = values.copy()
    idx_pairs = gen.integers(0, SBOX_SIZE, size=(num_swaps, 2))
    for a, b in idx_pairs:
        child[a], child[b] = child[b], child[a]
    return child


def pmx_crossover(parent1: np.ndarray, parent2: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Partially-mapped crossover (PMX) tailored for permutations."""
    validate_sbox(parent1)
    validate_sbox(parent2)
    gen = ensure_rng(rng)
    size = SBOX_SIZE
    cut1, cut2 = sorted(gen.integers(0, size, size=2))
    if cut1 == cut2:
        cut2 = (cut2 + 1) % size
        if cut2 < cut1:
            cut1, cut2 = cut2, cut1
    child = -np.ones(size, dtype=np.int16)
    child[cut1:cut2] = parent1[cut1:cut2]
    child_values = set(int(v) for v in child[cut1:cut2])
    p2_index = {int(val): idx for idx, val in enumerate(parent2)}

    for idx in range(cut1, cut2):
        gene = int(parent2[idx])
        if gene in child_values:
            continue
        pos = idx
        while child[pos] != -1:
            mapped = int(parent1[pos])
            pos = p2_index[mapped]
        child[pos] = gene
        child_values.add(gene)

    for idx in range(size):
        if child[idx] == -1:
            child[idx] = parent2[idx]

    child = child.astype(np.uint8)
    if not validate_sbox(child, raise_on_error=False):
        return parent1.copy()
    return child


def serialize_sbox(values: Iterable[int], line_width: int = 16) -> str:
    """Return a pretty-printed hex string representation."""
    arr = np.asarray(list(values), dtype=np.uint8)
    chunks = [arr[i : i + line_width] for i in range(0, arr.size, line_width)]
    lines = [" ".join(f"{int(v):02X}" for v in chunk) for chunk in chunks]
    return "\n".join(lines)


__all__ = [
    "SBOX_SIZE",
    "INPUT_BITS",
    "OUTPUT_BITS",
    "ensure_rng",
    "validate_sbox",
    "generate_random_sbox",
    "random_swap_mutation",
    "pmx_crossover",
    "serialize_sbox",
]
