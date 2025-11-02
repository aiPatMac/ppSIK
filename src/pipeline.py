import os
import zlib
from typing import Dict

from .data_loader import DataLoader
from .encryption import encrypt_aes_ctr, encrypt_aes_cbc, encrypt_aes_ecb
from .features import extract_features

import pandas as pd


def build_dataset(window_size: int, num_windows: int, repeat_plain=5, input_dir: str = None) -> Dict:
    """Build dataset. If input_dir is provided and contains files, use those files
    (sliced into window_size windows) as plaintext sources. Otherwise, generate
    dummy plaintext windows.

    Returns dict with df, df_train, df_ecb, plain_windows, high_entropy_windows, ecb_demo_windows
    """
    loader = DataLoader(window_size=window_size)

    plain_windows = []
    # If an input directory is provided and has files, load them and slice into windows.
    if input_dir:
        try:
            filenames = [
                os.path.join(input_dir, f) for f in os.listdir(input_dir)
                if os.path.isfile(os.path.join(input_dir, f))
            ]
        except FileNotFoundError:
            filenames = []

        for fname in filenames:
            try:
                with open(fname, 'rb') as fh:
                    data = fh.read()
                windows = loader.slice_blob(data, window_size)
                # extend and stop when we have enough
                for w in windows:
                    if len(plain_windows) >= num_windows:
                        break
                    plain_windows.append(w)
                if len(plain_windows) >= num_windows:
                    break
            except Exception:
                # on error reading a file, skip it
                continue

    # If not enough windows from files, fill with dummy generated windows
    if len(plain_windows) < num_windows:
        needed = num_windows - len(plain_windows)
        plain_windows.extend(loader.generate_dummy_plaintext_windows(needed))

    high_entropy_windows = []

    for w in plain_windows:
        ct, key, nonce = encrypt_aes_ctr(w)
        high_entropy_windows.append(ct[:window_size])

    for w in plain_windows:
        ct, key, iv = encrypt_aes_cbc(w)
        high_entropy_windows.append(ct[:window_size])

    random_blob = os.urandom(num_windows * window_size)
    high_entropy_windows.extend(loader.slice_blob(random_blob, window_size))

    large_plain_blob = b"".join(plain_windows * repeat_plain)
    zlib_blob = zlib.compress(large_plain_blob, level=9)
    zlib_windows = loader.slice_blob(zlib_blob, window_size)
    high_entropy_windows.extend(zlib_windows[:num_windows])

    ecb_demo_windows = []
    for w in plain_windows:
        ct, k = encrypt_aes_ecb(w)
        ecb_demo_windows.append(ct[:window_size])

    feature_data = []
    for w in plain_windows:
        f = extract_features(w)
        f['label'] = 0
        f['source'] = 'plaintext'
        feature_data.append(f)

    for w in high_entropy_windows:
        f = extract_features(w)
        f['label'] = 1
        f['source'] = 'high_entropy'
        feature_data.append(f)

    for w in ecb_demo_windows:
        f = extract_features(w)
        f['label'] = 1
        f['source'] = 'ecb_demo'
        feature_data.append(f)

    df = pd.DataFrame(feature_data)
    df = df.dropna()

    df_train = df[df['source'] != 'ecb_demo']
    df_ecb = df[df['source'] == 'ecb_demo']

    return {
        'df': df,
        'df_train': df_train,
        'df_ecb': df_ecb,
        'plain_windows': plain_windows,
        'high_entropy_windows': high_entropy_windows,
        'ecb_demo_windows': ecb_demo_windows,
    }
