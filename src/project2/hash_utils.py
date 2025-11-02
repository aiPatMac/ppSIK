"""Hash utilities: strong and toy hashes plus bit helpers."""
import hashlib
import numpy as np


def sha256_hash(data: bytes) -> bytes:
    """Return SHA-256 digest bytes."""
    return hashlib.sha256(data).digest()


def toy_hash_int(data: bytes, out_bits: int = 16) -> int:
    """A very simple toy hash returning an integer with out_bits bits.

    Not cryptographically secure — used for demonstrating collisions/weaknesses.
    """
    # simple mixing: sum bytes with shifts and xor
    s = 0
    for i, b in enumerate(data):
        s = (s * 257) ^ (b + (i * 31))
        s = s & ((1 << 64) - 1)
    return int(s) & ((1 << out_bits) - 1)


def bytes_to_bits(b: bytes) -> np.ndarray:
    """Convert bytes to a numpy uint8 array of bits (0/1)."""
    arr = np.frombuffer(b, dtype=np.uint8)
    bits = np.unpackbits(arr)
    return bits.astype(np.uint8)


# Compatibility wrappers expected by the notebook API
def sha256_wrapper(data: bytes) -> bytes:
    """Notebook-friendly SHA-256 wrapper returning digest bytes."""
    return sha256_hash(data)


def toy_hash_bytes(data: bytes, out_bits: int = 16) -> bytes:
    """Toy hash returning packed bytes of length ceil(out_bits/8).

    This wraps the integer-returning toy_hash and packs the integer in big-endian
    byte order so it can be XORed / unpacked like a real digest.
    """
    val = toy_hash_int(data, out_bits=out_bits)
    nbytes = (out_bits + 7) // 8
    return int(val).to_bytes(nbytes, byteorder='big')


# Provide the names the notebook expects
sha256_wrapper = sha256_wrapper
toy_hash = toy_hash_bytes

__all__ = ['sha256_hash', 'toy_hash', 'bytes_to_bits', 'sha256_wrapper', 'toy_hash_int']
