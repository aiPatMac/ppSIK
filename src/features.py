import zlib
import numpy as np
from scipy.stats import chisquare

BLOCK_SIZE = 16


def extract_features(data: bytes) -> dict:
    """Compute features for a single byte window."""
    if not data or len(data) == 0:
        return {
            'entropy': 0.0,
            'chi_square': 0.0,
            'compress_ratio': 0.0,
            'serial_corr': 0.0,
            'fft_flatness': 0.0,
            'ecb_duplicates': 0
        }

    window_len = len(data)

    byte_counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
    probabilities = byte_counts / window_len
    probabilities = probabilities[probabilities > 0]
    entropy = -np.sum(probabilities * np.log2(probabilities))

    expected_counts = np.full(256, window_len / 256)
    chisq_stat, p_val = chisquare(f_obs=byte_counts, f_exp=expected_counts)

    compressed_len = len(zlib.compress(data, level=9))
    compress_ratio = compressed_len / window_len

    byte_values = np.frombuffer(data, dtype=np.uint8).astype(np.float64)
    if len(byte_values) < 2:
        serial_corr = 0.0
    else:
        x = byte_values[:-1]
        y = byte_values[1:]
        if np.std(x) == 0 or np.std(y) == 0:
            serial_corr = 0.0
        else:
            corr_matrix = np.corrcoef(x, y)
            serial_corr = float(corr_matrix[0, 1])

    epsilon = 1e-10
    fft_data = np.fft.fft(byte_values)
    magnitude_spectrum = np.abs(fft_data) ** 2
    geometric_mean = np.exp(np.mean(np.log(magnitude_spectrum + epsilon)))
    arithmetic_mean = np.mean(magnitude_spectrum + epsilon)
    fft_flatness = 0.0 if arithmetic_mean == 0 else (geometric_mean / arithmetic_mean)

    blocks = [data[i:i + BLOCK_SIZE] for i in range(0, window_len, BLOCK_SIZE)]
    blocks = [b for b in blocks if len(b) == BLOCK_SIZE]
    if not blocks:
        ecb_duplicates = 0
    else:
        num_duplicates = len(blocks) - len(set(blocks))
        ecb_duplicates = int(num_duplicates)

    return {
        'entropy': float(entropy),
        'chi_square': float(chisq_stat),
        'compress_ratio': float(compress_ratio),
        'serial_corr': float(np.nan_to_num(serial_corr, 0.0)),
        'fft_flatness': float(fft_flatness),
        'ecb_duplicates': ecb_duplicates
    }


def get_tpr_at_fpr(y_true, y_score, target_fpr=0.01):
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    if np.all(fpr > target_fpr):
        return 0.0
    return float(np.interp(target_fpr, fpr, tpr))
