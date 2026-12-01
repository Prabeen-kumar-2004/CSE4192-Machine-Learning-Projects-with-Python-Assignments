import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, matthews_corrcoef, cohen_kappa_score, roc_auc_score,
    average_precision_score, log_loss, brier_score_loss)
from sklearn.calibration import calibration_curve


def evaluate(y, probability):
    pred = (probability >= .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {'Accuracy': accuracy_score(y, pred),
            'Precision': precision_score(y, pred, zero_division=0),
            'Recall': recall_score(y, pred, zero_division=0),
            'F1-Score': f1_score(y, pred, zero_division=0),
            'Specificity': tn / max(tn + fp, 1),
            'MCC': matthews_corrcoef(y, pred), 'Cohen Kappa': cohen_kappa_score(y, pred),
            'ROC-AUC': roc_auc_score(y, probability), 'PR-AUC': average_precision_score(y, probability),
            'Log Loss': log_loss(y, probability), 'Brier Score': brier_score_loss(y, probability)}


def plot_results(y, probabilities, histories, out):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, (name, p) in zip(axes.ravel(), probabilities.items()):
        sns.heatmap(confusion_matrix(y, p >= .5), annot=True, fmt='d', ax=ax,
                    xticklabels=['Negative', 'Positive'], yticklabels=['Negative', 'Positive'])
        ax.set(title=name, xlabel='Predicted', ylabel='Actual')
    fig.tight_layout(); fig.savefig(out / 'confusion_matrices.png'); plt.close(fig)
    fig, ax = plt.subplots()
    for name, p in probabilities.items():
        frac, mean = calibration_curve(y, p, n_bins=10, strategy='uniform')
        ax.plot(mean, frac, marker='o', label=name)
    ax.plot([0, 1], [0, 1], '--', label='Perfect calibration')
    ax.set(xlabel='Mean predicted probability', ylabel='Fraction positive'); ax.legend()
    fig.tight_layout(); fig.savefig(out / 'calibration.png'); plt.close(fig)
    for metric in ('accuracy', 'loss'):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        for ax, (name, h) in zip(axes.ravel(), histories.items()):
            ax.plot(h[metric], label='Train'); ax.plot(h['val_' + metric], label='Validation')
            ax.set(title=name, xlabel='Epoch', ylabel=metric); ax.legend()
        fig.tight_layout(); fig.savefig(out / (metric + '.png')); plt.close(fig)
