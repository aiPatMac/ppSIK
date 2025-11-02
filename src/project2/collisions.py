"""Collision search routines for toy and truncated hashes.
"""
import numpy as np
from typing import Callable, Tuple, Dict, Optional


def _to_int(h_bytes_or_int, output_bits: Optional[int] = None) -> int:
    """Convert a hash output (bytes or int) to a masked integer of output_bits.

    If output_bits is None, use the full size of the provided bytes/int.
    """
    if isinstance(h_bytes_or_int, int):
        val = int(h_bytes_or_int)
    else:
        val = int.from_bytes(bytes(h_bytes_or_int), byteorder='big')
    if output_bits is None:
        return val
    mask = (1 << output_bits) - 1
    return val & mask


def random_search(hash_fn: Callable[[bytes], bytes], msg_len: int, trials: int = 100000, output_bits: Optional[int] = None) -> Dict:
    """Random sampling baseline for collisions.

    Returns a dict of statistics (may include first_collision_iter, seen_count,
    best_distance, time_s). The hash_fn may return bytes or an int; this wrapper
    masks/truncates to `output_bits` when provided.
    """
    seen: Dict[int, bytes] = {}
    for i in range(int(trials)):
        m = np.random.bytes(msg_len)
        h_raw = hash_fn(m)
        h = _to_int(h_raw, output_bits)
        if h in seen:
            return {'first_collision_iter': i, 'msg1': seen[h], 'msg2': m, 'hash_val': h}
        seen[h] = m
    return {'first_collision_iter': None, 'seen_count': len(seen)}


def hillclimb_collision(hash_fn: Callable[[bytes], bytes], msg_len: int, budget: int = 1000, output_bits: Optional[int] = None) -> Dict:
    """Simple hill-climb heuristic wrapper that tries to minimise integer distance.

    Returns a trace dict with keys: 'best_trace' (list of best distances), 'found' (bool)
    """
    target = np.random.bytes(msg_len)
    target_h = _to_int(hash_fn(target), output_bits)
    cur = np.random.bytes(msg_len)
    cur_h = _to_int(hash_fn(cur), output_bits)
    best = abs(cur_h - target_h)
    trace = [best]
    for s in range(int(budget)):
        b = bytearray(cur)
        idx = np.random.randint(0, msg_len)
        bit = 1 << (np.random.randint(0, 8))
        b[idx] ^= bit
        h = _to_int(hash_fn(bytes(b)), output_bits)
        dist = abs(h - target_h)
        if dist < best:
            cur = bytes(b)
            cur_h = h
            best = dist
        trace.append(best)
        if best == 0:
            return {'found': True, 'msg': cur, 'target': target, 'hash_val': cur_h, 'trace': trace}
    return {'found': False, 'trace': trace, 'best_distance': best}


__all__ = ['random_search', 'hillclimb_collision']
