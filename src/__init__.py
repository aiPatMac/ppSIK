"""src package for the project modules."""

from .data_loader import DataLoader
from .encryption import encrypt_aes_cbc, encrypt_aes_ctr, encrypt_aes_ecb
from .features import extract_features, get_tpr_at_fpr
from .model import train_models, evaluate_models
from .pipeline import build_dataset
from .viz import plot_roc, plot_entropy_hist, plot_ecb_duplicates

__all__ = [
    'DataLoader', 'encrypt_aes_cbc', 'encrypt_aes_ctr', 'encrypt_aes_ecb',
    'extract_features', 'get_tpr_at_fpr', 'train_models', 'evaluate_models',
    'build_dataset', 'plot_roc', 'plot_entropy_hist', 'plot_ecb_duplicates'
]
