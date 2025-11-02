from Crypto.Cipher import AES
from Crypto.Util.Padding import pad
from Crypto.Random import get_random_bytes

BLOCK_SIZE = 16


def encrypt_aes_cbc(data: bytes, key: bytes = None, iv: bytes = None) -> tuple:
    """Encrypt data with AES-CBC. Returns (ciphertext, key, iv)."""
    if key is None:
        key = get_random_bytes(16)
    if iv is None:
        iv = get_random_bytes(16)
    cipher = AES.new(key, AES.MODE_CBC, iv)
    padded = pad(data, BLOCK_SIZE)
    ciphertext = cipher.encrypt(padded)
    return ciphertext, key, iv


def encrypt_aes_ctr(data: bytes, key: bytes = None, nonce: bytes = None) -> tuple:
    """Encrypt data with AES-CTR. Returns (ciphertext, key, nonce)."""
    if key is None:
        key = get_random_bytes(16)
    if nonce is None:
        nonce = get_random_bytes(8)
    cipher = AES.new(key, AES.MODE_CTR, nonce=nonce)
    ciphertext = cipher.encrypt(data)
    return ciphertext, key, nonce


def encrypt_aes_ecb(data: bytes, key: bytes = None) -> tuple:
    """Encrypt with AES-ECB (demo only). Returns (ciphertext, key)."""
    if key is None:
        key = get_random_bytes(16)
    cipher = AES.new(key, AES.MODE_ECB)
    padded = pad(data, BLOCK_SIZE)
    ciphertext = cipher.encrypt(padded)
    return ciphertext, key
