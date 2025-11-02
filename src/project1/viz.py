import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve
import os


def plot_roc(y_test, y_prob_lr, y_prob_rf, auc_lr=None, auc_rf=None, outfile='output_files/roc_curve.png'):
    fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
    fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)

    plt.figure(figsize=(10, 7))
    label_lr = f'Logistic Regression (AUC = {auc_lr:.4f})' if auc_lr is not None else 'Logistic Regression'
    label_rf = f'Random Forest (AUC = {auc_rf:.4f})' if auc_rf is not None else 'Random Forest'
    plt.plot(fpr_lr, tpr_lr, label=label_lr)
    plt.plot(fpr_rf, tpr_rf, label=label_rf)
    plt.plot([0, 1], [0, 1], 'k--', label='Chance')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)')
    plt.ylabel('True Positive Rate (TPR)')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.savefig(outfile)
    plt.close()


def plot_entropy_hist(df, outfile='output_files/entropy_histogram.png'):
    plt.figure(figsize=(10, 7))
    sns.histplot(
        data=df, x='entropy', hue='label', bins=50, kde=True, stat='density', common_norm=False
    )
    plt.title('Shannon Entropy Distribution by Class')
    plt.xlabel('Shannon Entropy (bits/byte)')
    plt.axvline(x=7.9, color='red', linestyle='--', label='High Entropy Threshold (~7.9+)')
    plt.legend(title='Class')
    plt.savefig(outfile)
    plt.close()


def plot_ecb_duplicates(df, df_ecb, outfile='output_files/ecb_duplicates_plot.png'):
    plt.figure(figsize=(10, 7))
    sns.kdeplot(df.loc[(df['source']!='ecb_demo') & (df['label']==0), 'ecb_duplicates'], label='Class 0 (Plaintext)', fill=True)
    sns.kdeplot(df.loc[(df['source']!='ecb_demo') & (df['label']==1), 'ecb_duplicates'], label='Class 1 (High-Entropy)', fill=True)
    sns.kdeplot(df_ecb['ecb_duplicates'], label='ECB Demo (Encrypted Plaintext)', fill=True, color='red')
    plt.title('ECB Duplicate Block Metric Demonstration')
    plt.xlabel('Number of 16-byte Duplicate Blocks')
    plt.ylabel('Density')
    plt.legend()
    plt.xlim(-10, max(50, df_ecb['ecb_duplicates'].max() * 0.1))
    plt.savefig(outfile)
    plt.close()


def plot_exploratory(df_train, df, output_dir='output_files'):
    """Save exploratory plots: entropy vs compressibility (scatter) and ECB duplicates (boxplot).

    This centralises notebook plotting so the notebook only calls this helper.
    """
    os.makedirs(output_dir, exist_ok=True)
    sns.set(style='whitegrid')

    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df_train, x='entropy', y='compress_ratio', hue='label', alpha=0.7, palette='deep')
    plt.title('Entropy vs Compressibility (training set)')
    plt.xlabel('Shannon entropy (bits/byte)')
    plt.ylabel('Compressed length / window length')
    out1 = os.path.join(output_dir, 'entropy_vs_compress.png')
    plt.savefig(out1)
    plt.close()

    plt.figure(figsize=(8, 6))
    sns.boxplot(data=df, x='source', y='ecb_duplicates')
    plt.title('ECB duplicate 16-byte blocks by source')
    out2 = os.path.join(output_dir, 'ecb_duplicates_box.png')
    plt.savefig(out2)
    plt.close()

    return out1, out2
