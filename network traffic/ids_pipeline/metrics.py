from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn import metrics


def classification_metrics_binary(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(int)
    precision, recall, f1, _ = metrics.precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    auc_roc = metrics.roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else float("nan")
    auc_pr = metrics.average_precision_score(y_true, y_prob)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auc_roc": float(auc_roc),
        "auc_pr": float(auc_pr),
    }


def classification_metrics_multiclass(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    precision_macro, recall_macro, f1_macro, _ = metrics.precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = metrics.precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
    }
