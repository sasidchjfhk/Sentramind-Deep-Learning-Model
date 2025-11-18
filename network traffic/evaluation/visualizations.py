"""Visualization helpers for IDS evaluation.

This module is intentionally lightweight: it generates a few key plots used in
reports (confusion matrix, ROC-like summaries over time, etc.).
"""

from __future__ import annotations

from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay


def plot_confusion_matrix(cm: np.ndarray, classes, save_path: str) -> None:
    plt.figure(figsize=(6, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_temporal_performance(temporal_results: Dict, save_path: str) -> None:
    weekly = temporal_results.get("weekly_results", [])
    if not weekly:
        return

    weeks = [w["week_index"] for w in weekly]
    f1 = [w["f1_weighted"] for w in weekly]

    plt.figure(figsize=(8, 4))
    plt.plot(weeks, f1, marker="o")
    plt.xlabel("Window index")
    plt.ylabel("F1 (weighted)")
    plt.title("Temporal Performance")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def generate_all_visualizations(results: Dict, output_dir) -> None:
    """Generate key visualizations given the evaluator results dict."""

    standard = results.get("standard", {})
    cm = standard.get("confusion_matrix")
    classes = standard.get("classes", [])
    temporal = results.get("temporal", {})

    if cm is not None and len(classes) == cm.shape[0]:
        plot_confusion_matrix(cm, classes, output_dir / "confusion_matrix.png")

    if temporal:
        plot_temporal_performance(temporal, output_dir / "temporal_performance.png")
