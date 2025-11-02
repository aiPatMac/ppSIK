"""Compute SAC (Strict Avalanche Criterion) and BIC matrices.
"""

import numpy as np
from typing import Callable, List, Tuple
from tqdm import tqdm as _tqdm


def compute_bic_matrix(deltas: np.ndarray) -> np.ndarray:
    """Given deltas for N trials (shape N x output_bits), compute pairwise Pearson correlations.

    Returns correlation matrix (output_bits x output_bits).
    """
    # deltas assumed uint8 0/1, convert to float
    X = deltas.astype(np.float64)
    X -= X.mean(axis=0, keepdims=True)
    denom = np.sqrt((X ** 2).sum(axis=0))
    denom[denom == 0] = 1.0
    corr = (X.T @ X) / (denom[:, None] * denom[None, :])
    return corr


def _ensure_bytes(h):
    """Ensure a hash output is bytes. If int, pack into minimal bytes (big-endian)."""
    if isinstance(h, (bytes, bytearray)):
        return bytes(h)
    if isinstance(h, int):
        # pack integer to minimal number of bytes
        nbytes = (h.bit_length() + 7) // 8 or 1
        return int(h).to_bytes(nbytes, byteorder='big')
    raise TypeError('Unsupported hash output type: %s' % type(h))


def compute_deltas_for_input(hash_fn: Callable[[bytes], bytes], msgs: np.ndarray, input_bit: int, batch_size: int = 256) -> np.ndarray:
    """Compute the delta matrix for flipping a single input bit across messages.

    Args:
        hash_fn: function(bytes) -> bytes or int
        msgs: array shape (N, msg_len) dtype=uint8
        input_bit: which input bit to flip (0..msg_len*8-1)
        batch_size: internal batching for hashing

    Returns:
        deltas: ndarray shape (N, out_bits) dtype uint8 (0/1)
    """
    N, msg_len = msgs.shape
    # determine output length by hashing the first message
    sample = bytes(msgs[0].tolist())
    out = _ensure_bytes(hash_fn(sample))
    out_bits = len(out) * 8

    deltas = np.zeros((N, out_bits), dtype=np.uint8)

    byte_idx = input_bit // 8
    bit_mask = 1 << (input_bit % 8)

    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        batch = msgs[start:end]
        # hash originals
        y_list = [_ensure_bytes(hash_fn(bytes(row.tolist()))) for row in batch]
        # hash flipped
        flipped_hashes = []
        for row in batch:
            b = bytearray(row.tolist())
            b[byte_idx] ^= bit_mask
            flipped_hashes.append(_ensure_bytes(hash_fn(bytes(b))))

        # ensure equal-length outputs by padding/truncating to out length
        for i, (y, y2) in enumerate(zip(y_list, flipped_hashes)):
            if len(y) < len(out):
                y = y.rjust(len(out), b'\x00')
            if len(y2) < len(out):
                y2 = y2.rjust(len(out), b'\x00')
            xb = bytes(a ^ b for a, b in zip(y[:len(out)], y2[:len(out)]))
            bits = np.unpackbits(np.frombuffer(xb, dtype=np.uint8))
            deltas[start + i, :] = bits

    return deltas


def compute_sac(hash_fn: Callable[[bytes], bytes], msgs: np.ndarray, input_bits: List[int], batch_size: int = 256, verbose: bool = False) -> np.ndarray:
    """Compute SAC matrix for a provided set of messages.

    Args:
        hash_fn: function(bytes) -> bytes or int
        msgs: ndarray (N, msg_len) uint8
        input_bits: list of input bit indices to test
        batch_size: batching for hashing

    Returns:
        sac: ndarray shape (len(input_bits), out_bits) with estimated flip probabilities
    """
    sac = []
    iterator = input_bits
    if verbose and _tqdm is not None:
        iterator = _tqdm(input_bits, desc='SAC input-bits')
    elif verbose:
        print(f'Computing SAC for {len(input_bits)} input bits...')

    for ib in iterator:
        deltas = compute_deltas_for_input(hash_fn, msgs, ib, batch_size=batch_size)
        sac.append(deltas.mean(axis=0))
    sac = np.vstack(sac)
    return sac


def compute_bic_from_deltas(deltas: np.ndarray) -> np.ndarray:
    """Compatibility wrapper: compute BIC correlation matrix from deltas."""
    return compute_bic_matrix(deltas)
