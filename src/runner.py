import os
from .pipeline import build_dataset
from .model import train_models, evaluate_models
from .viz import plot_roc, plot_entropy_hist, plot_ecb_duplicates


def run_experiment(input_dir: str, output_dir: str, window_size=32 * 1024, num_windows=500, repeat_plain=5):
    os.makedirs(output_dir, exist_ok=True)

    res = build_dataset(window_size=window_size, num_windows=num_windows, repeat_plain=repeat_plain, input_dir=input_dir)
    df = res['df']
    df_train = res['df_train']
    df_ecb = res['df_ecb']

    feature_names = ['entropy', 'chi_square', 'compress_ratio', 'serial_corr', 'fft_flatness', 'ecb_duplicates']
    X = df_train[feature_names]
    y = df_train['label']

    models = train_models(X, y)
    results = evaluate_models(models)

    # Save visualizations into output_dir
    plot_roc(results['y_test'], results['y_prob_lr'], results['y_prob_rf'], auc_lr=results['auc_lr'], auc_rf=results['auc_rf'], outfile=os.path.join(output_dir, 'roc_curve.png'))
    plot_entropy_hist(df_train, outfile=os.path.join(output_dir, 'entropy_histogram.png'))
    plot_ecb_duplicates(df_train, df_ecb, outfile=os.path.join(output_dir, 'ecb_duplicates_plot.png'))

    # return objects useful for notebook inspection
    return {
        'df': df,
        'df_train': df_train,
        'df_ecb': df_ecb,
        'models': models,
        'results': results,
        'output_dir': output_dir
    }
