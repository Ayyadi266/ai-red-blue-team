"""Shared evaluation helpers (used by Modules C and E).

The security framing (C1/C2): for intrusion detection the costly error is the
false negative (a missed attack), so we always report recall and F1 on the
attack class, never accuracy alone.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score)


def classification_metrics(y_true, y_pred) -> dict:
    """Attack-class-focused metrics plus the confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "false_negative_rate": round(float(fn / max(fn + tp, 1)), 4),
        "false_positive_rate": round(float(fp / max(fp + tn, 1)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def plot_confusion(y_true, y_pred, title: str, path):
    """Save a labelled confusion-matrix figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 3.4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["benign", "attack"], yticklabels=["benign", "attack"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
