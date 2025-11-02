import matplotlib.pyplot as plt
import os
import numpy as np

try:
    import seaborn as sns
    _HAS_SEABORN = True
except Exception:
    _HAS_SEABORN = False


def _ensure_outdir(outfile: str):
    """Make sure the output directory exists (handles empty dirname)."""
    d = os.path.dirname(outfile)
    if not d:
        d = '.'
    os.makedirs(d, exist_ok=True)


def plot_heatmap(matrix: np.ndarray, xlabel: str, ylabel: str, outfile: str):
    """Save a heatmap to `outfile`.

    Uses seaborn if available, otherwise falls back to matplotlib.imshow.
    This function never raises ImportError on import.
    """
    _ensure_outdir(outfile)
    plt.figure(figsize=(10, 8))
    if _HAS_SEABORN:
        sns.heatmap(matrix, cmap='coolwarm', center=0.5, cbar=True)
    else:
        # Matplotlib fallback
        plt.imshow(matrix, cmap='coolwarm', aspect='auto')
        plt.colorbar()
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(outfile)
    plt.close()


def plot_collision_progress(history: list, outfile: str):
    """Plot a 1D progress trace and save to outfile. Creates directories if needed."""
    _ensure_outdir(outfile)
    plt.figure(figsize=(8, 4))
    plt.plot(history)
    plt.xlabel('Iteration')
    plt.ylabel('Best distance or score')
    plt.title('Collision search progress')
    plt.tight_layout()
    plt.savefig(outfile)
    plt.close()


__all__ = ['plot_heatmap', 'plot_collision_progress']
