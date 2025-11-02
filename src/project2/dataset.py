"""Dataset helpers for Project 2: generate fixed-length messages and save/load.

Simple, deterministic generator used by the notebook skeleton. Messages are
returned as a numpy array of shape (N, msg_len) dtype=uint8.
"""
import numpy as np
import os
from typing import Tuple


def generate_messages(N: int, msg_len: int, seed: int = None) -> np.ndarray:
    """Generate N random messages of fixed length (bytes) as uint8 numpy array.

    Args:
        N: number of messages
        msg_len: message length in bytes
        seed: optional RNG seed for reproducibility

    Returns:
        ndarray shape (N, msg_len) dtype=uint8
    """
    rng = np.random.RandomState(seed)
    data = rng.randint(0, 256, size=(int(N), int(msg_len)), dtype=np.uint8)
    return data


def save_messages(path: str, msgs: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, msgs=msgs)


def load_messages(path: str) -> np.ndarray:
    with np.load(path) as pk:
        return pk['msgs']


__all__ = ["generate_messages", "save_messages", "load_messages"]
