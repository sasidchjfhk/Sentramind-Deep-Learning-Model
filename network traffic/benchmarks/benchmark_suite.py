"""Benchmark suite for comparing IDS models.

This module provides BenchmarkSuite, which can compare your advanced IDS model
against classical baselines on a common test set, reporting accuracy, F1 and
throughput.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


@dataclass
class RegisteredModel:
    name: str
    model: object
    is_torch: bool = False


class BenchmarkSuite:
    """Run side-by-side benchmarks on a shared test set."""

    def __init__(self) -> None:
        self.models: Dict[str, RegisteredModel] = {}
        self.results: Dict[str, Dict[str, float]] = {}

    def register_model(self, name: str, model: object, is_torch: bool = False) -> None:
        """Register a model for benchmarking.

        For sklearn-like models, `model` must implement `.predict(X)`.
        For torch models, provide a wrapper with a `.predict(X)` method that
        handles tensor conversion and device placement; then set `is_torch=True`
        (purely for informational purposes).
        """

        self.models[name] = RegisteredModel(name=name, model=model, is_torch=is_torch)

    def run_benchmarks(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Dict[str, float]]:
        """Run all registered models on the given test set."""

        self.results = {}
        for name, reg in self.models.items():
            print(f"Evaluating {name}...")

            # Time inference
            import time

            start = time.time()
            y_pred = reg.model.predict(X_test)
            elapsed = time.time() - start

            acc = accuracy_score(y_test, y_pred)
            f1_w = f1_score(y_test, y_pred, average="weighted")
            f1_macro = f1_score(y_test, y_pred, average="macro")
            throughput = float(len(y_test) / max(elapsed, 1e-6))

            self.results[name] = {
                "accuracy": float(acc),
                "f1_weighted": float(f1_w),
                "f1_macro": float(f1_macro),
                "inference_time": float(elapsed),
                "throughput": throughput,
            }

            print(
                f"  Accuracy={acc:.4f} F1(weighted)={f1_w:.4f} "
                f"Throughput={throughput:.0f} samples/s"
            )

        self._print_summary()
        return self.results

    def _print_summary(self) -> None:
        if not self.results:
            return

        import pandas as pd

        df = pd.DataFrame.from_dict(self.results, orient="index")
        print("\n=== BENCHMARK SUMMARY ===")
        print(df.to_string(float_format=lambda x: f"{x:.4f}"))

        # Identify best performers
        best_acc = max(self.results.items(), key=lambda kv: kv[1]["accuracy"])
        best_f1 = max(self.results.items(), key=lambda kv: kv[1]["f1_weighted"])
        best_throughput = max(self.results.items(), key=lambda kv: kv[1]["throughput"])

        print("\nBest Accuracy   :", best_acc[0], f"({best_acc[1]['accuracy']:.4f})")
        print("Best F1 (weighted):", best_f1[0], f"({best_f1[1]['f1_weighted']:.4f})")
        print("Best Throughput :", best_throughput[0], f"({best_throughput[1]['throughput']:.0f} samples/s)")
