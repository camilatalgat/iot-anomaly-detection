"""Evaluation metrics for binary anomaly detection (imbalance-aware)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray, scores: np.ndarray, y_pred: np.ndarray
) -> dict[str, Any]:
    """Compute the full metric suite for one split.

    Args:
        y_true: Ground truth (0 = normal, 1 = attack).
        scores: Continuous anomaly scores (higher = more anomalous), for AUCs.
        y_pred: Thresholded predictions (0/1).

    Returns:
        Dict of metrics plus the confusion-matrix components. AUC metrics are
        NaN when only one class is present.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())

    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    accuracy = (tp + tn) / max(len(y_true), 1)

    both = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, scores)) if both else float("nan")
    pr_auc = float(average_precision_score(y_true, scores)) if both else float("nan")
    bal_acc = float(balanced_accuracy_score(y_true, y_pred)) if both else float("nan")
    mcc = float(matthews_corrcoef(y_true, y_pred)) if both else float("nan")

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "specificity": float(specificity),
        "balanced_accuracy": bal_acc,
        "mcc": mcc,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "false_positive_rate": float(fpr),
        "false_negative_rate": float(fnr),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "support": {"normal": int((y_true == 0).sum()),
                    "attack": int((y_true == 1).sum())},
    }
