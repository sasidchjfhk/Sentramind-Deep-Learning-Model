"""Comprehensive evaluation utilities for the IDS model.

This module implements a multi-scenario evaluator inspired by the design you
outlined:

- Standard held-out evaluation
- Cross-dataset generalization
- Zero-day style analysis (approximate)
- Adversarial perturbation robustness
- Temporal stability / concept drift

The implementation reuses the existing TabularPreprocessor and data
configuration to stay consistent with the training pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

import torch
from torch import nn

from ids_pipeline.config import Config
from ids_pipeline.data import TabularPreprocessor, build_label_info
from ids_pipeline.data import _time_aware_split  # type: ignore
from ids_pipeline.utils import get_device


@dataclass
class EvaluationResult:
    """Container for standard evaluation results."""

    accuracy: float
    f1_weighted: float
    f1_macro: float
    roc_auc_ovr: Optional[float]
    per_class: Dict[str, Dict[str, float]]
    confusion_matrix: np.ndarray
    fpr: float
    fnr: float


class ComprehensiveEvaluator:
    """Multi-scenario evaluator for the IDS model.

    This class is intentionally self-contained and defensive: if some
    datasets or fields are missing, it will skip those scenarios instead of
    failing hard.
    """

    def __init__(self, model: nn.Module, config: Config, device: Optional[torch.device] = None) -> None:
        self.model = model
        self.config = config
        self.device = device or get_device(config.training.device)
        self.model.to(self.device)
        self.model.eval()

        self.data_cfg = config.data
        self.results: Dict[str, Dict] = {}

    # ------------------------------------------------------------------
    # Core utilities
    # ------------------------------------------------------------------
    def _load_train_val_test(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        if self.data_cfg.val_csv is not None and self.data_cfg.test_csv is not None:
            train_df = pd.read_csv(self.data_cfg.train_csv)
            val_df = pd.read_csv(self.data_cfg.val_csv)
            test_df = pd.read_csv(self.data_cfg.test_csv)
        else:
            full_df = pd.read_csv(self.data_cfg.train_csv)
            if getattr(self.data_cfg, "time_aware_split", True):
                train_df, val_df, test_df = _time_aware_split(full_df, self.data_cfg)
            else:
                # Simple random split fallback
                from sklearn.model_selection import train_test_split

                train_df, temp = train_test_split(
                    full_df,
                    test_size=self.data_cfg.val_frac + self.data_cfg.test_frac,
                    stratify=full_df[self.data_cfg.label_col],
                    random_state=42,
                )
                val_df, test_df = train_test_split(
                    temp,
                    test_size=self.data_cfg.test_frac / (self.data_cfg.val_frac + self.data_cfg.test_frac),
                    stratify=temp[self.data_cfg.label_col],
                    random_state=42,
                )
        return train_df, val_df, test_df

    def _build_features_and_labels(
        self, df: pd.DataFrame, preprocessor: TabularPreprocessor, label_info
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = preprocessor.transform(df)
        labels_raw = df[self.data_cfg.label_col].astype(str)
        y_multi_series = labels_raw.map(label_info.label_to_index)
        mask = ~y_multi_series.isna()
        X = X[mask.values]
        y_multi = y_multi_series[mask].astype("int64").values
        y_binary = (labels_raw[mask] != self.data_cfg.benign_label).astype("int64").values
        return X, y_binary, y_multi

    def _run_model(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        self.model.eval()
        with torch.no_grad():
            x_tensor = torch.from_numpy(X.astype("float32")).to(self.device)
            outputs = self.model(features=x_tensor)

        preds: Dict[str, np.ndarray] = {}
        if "binary" in outputs:
            logits_b = outputs["binary"].squeeze(-1)
            probs_b = torch.sigmoid(logits_b).cpu().numpy()
            preds["binary_prob"] = probs_b
            preds["binary_pred"] = (probs_b > 0.5).astype("int64")
        if "multiclass" in outputs:
            logits_m = outputs["multiclass"]
            probs_m = torch.softmax(logits_m, dim=1).cpu().numpy()
            preds["multiclass_prob"] = probs_m
            preds["multiclass_pred"] = probs_m.argmax(axis=1).astype("int64")
        return preds

    # ------------------------------------------------------------------
    # Scenario 1: Standard evaluation
    # ------------------------------------------------------------------
    def standard_evaluation(self) -> Dict:
        train_df, _, test_df = self._load_train_val_test()

        # Fit preprocessor and label mapping on training data to mirror training pipeline
        preprocessor = TabularPreprocessor(self.data_cfg)
        X_train = preprocessor.fit_transform(train_df)
        y_train_bin, y_train_multi, label_info = build_label_info(train_df, self.data_cfg)

        # Adjust model.num_classes if necessary
        self.config.model.num_classes = len(label_info.classes)

        # Build test features/labels with same mapping
        X_test, y_test_bin, y_test_multi = self._build_features_and_labels(test_df, preprocessor, label_info)

        preds = self._run_model(X_test)

        # Binary metrics (using benign vs attack view)
        metrics: Dict[str, float] = {}
        if "binary_prob" in preds:
            y_true_b = y_test_bin
            y_prob_b = preds["binary_prob"]
            y_pred_b = preds["binary_pred"]

            tn, fp, fn, tp = confusion_matrix(y_true_b, y_pred_b).ravel()
            fpr = fp / max(fp + tn, 1)
            fnr = fn / max(fn + tp, 1)

            metrics.update(
                {
                    "binary_accuracy": float(accuracy_score(y_true_b, y_pred_b)),
                    "binary_f1": float(f1_score(y_true_b, y_pred_b)),
                    "binary_fpr": float(fpr),
                    "binary_fnr": float(fnr),
                }
            )

        # Multiclass metrics
        roc_auc_ovr: Optional[float] = None
        per_class: Dict[str, Dict[str, float]] = {}
        cm = np.zeros((len(label_info.classes), len(label_info.classes)), dtype=int)

        if "multiclass_prob" in preds:
            y_true_m = y_test_multi
            y_pred_m = preds["multiclass_pred"]
            y_prob_m = preds["multiclass_prob"]

            # Overall metrics
            acc = accuracy_score(y_true_m, y_pred_m)
            f1_w = f1_score(y_true_m, y_pred_m, average="weighted")
            f1_macro = f1_score(y_true_m, y_pred_m, average="macro")

            try:
                roc_auc_ovr = float(
                    roc_auc_score(y_true_m, y_prob_m, multi_class="ovr", average="weighted")
                )
            except Exception:
                roc_auc_ovr = None

            # Get unique labels present in the test data
            unique_labels = sorted(set(y_true_m.tolist() + y_pred_m.tolist()))
            labels_present = [label_info.classes[i] for i in unique_labels if i < len(label_info.classes)]
            
            report = classification_report(
                y_true_m,
                y_pred_m,
                output_dict=True,
                labels=unique_labels,
                target_names=labels_present,
                zero_division=0,
            )
            per_class = {
                cls: {
                    "precision": float(m["precision"]),
                    "recall": float(m["recall"]),
                    "f1": float(m["f1-score"]),
                    "support": int(m["support"]),
                }
                for cls, m in report.items()
                if cls not in {"accuracy", "macro avg", "weighted avg"}
            }

            cm = confusion_matrix(y_true_m, y_pred_m)

            metrics.update(
                {
                    "multiclass_accuracy": float(acc),
                    "multiclass_f1_weighted": float(f1_w),
                    "multiclass_f1_macro": float(f1_macro),
                }
            )

        self.results["standard"] = {
            "metrics": metrics,
            "roc_auc_ovr": roc_auc_ovr,
            "per_class": per_class,
            "confusion_matrix": cm,
            "classes": label_info.classes,
        }
        return self.results["standard"]

    # ------------------------------------------------------------------
    # Scenario 2: Cross-dataset evaluation (if configured)
    # ------------------------------------------------------------------
    def cross_dataset_evaluation(self) -> Dict[str, Dict[str, float]]:
        datasets = {}
        # Prefer a structured field if present, else look into extra config
        if hasattr(self.data_cfg, "cross_datasets"):
            datasets = getattr(self.data_cfg, "cross_datasets") or {}
        elif "cross_datasets" in self.config.extra:
            datasets = self.config.extra["cross_datasets"] or {}

        if not datasets:
            self.results["cross_dataset"] = {}
            return {}

        train_df, _, _ = self._load_train_val_test()
        preprocessor = TabularPreprocessor(self.data_cfg)
        _ = preprocessor.fit_transform(train_df)
        _, _, label_info = build_label_info(train_df, self.data_cfg)

        standard_f1 = self.results.get("standard", {}).get("metrics", {}).get(
            "multiclass_f1_weighted", 0.0
        )

        results: Dict[str, Dict[str, float]] = {}
        for name, path in datasets.items():
            try:
                df = pd.read_csv(path)
            except FileNotFoundError:
                continue

            X, y_bin, y_multi = self._build_features_and_labels(df, preprocessor, label_info)
            if X.size == 0:
                continue

            preds = self._run_model(X)
            if "multiclass_pred" not in preds:
                continue

            y_pred = preds["multiclass_pred"]
            acc = accuracy_score(y_multi, y_pred)
            f1_w = f1_score(y_multi, y_pred, average="weighted")
            degradation = float(standard_f1 - f1_w)

            results[name] = {
                "accuracy": float(acc),
                "f1_weighted": float(f1_w),
                "degradation": degradation,
            }

        self.results["cross_dataset"] = results
        return results

    # ------------------------------------------------------------------
    # Scenario 3: Zero-day style analysis (approximate)
    # ------------------------------------------------------------------
    def zero_day_evaluation(self) -> Dict[str, Dict[str, float]]:
        """Approximate zero-day analysis.

        Instead of retraining the model without each attack class (expensive),
        we approximate by measuring how confidently the *current* model flags
        each attack class as "attack" vs "benign".
        """

        train_df, _, test_df = self._load_train_val_test()
        preprocessor = TabularPreprocessor(self.data_cfg)
        _ = preprocessor.fit_transform(train_df)
        _, _, label_info = build_label_info(train_df, self.data_cfg)

        X_test, y_bin, y_multi = self._build_features_and_labels(test_df, preprocessor, label_info)
        preds = self._run_model(X_test)

        if "binary_prob" not in preds or "multiclass_pred" not in preds:
            self.results["zero_day"] = {}
            return {}

        binary_prob = preds["binary_prob"]
        multi_pred = preds["multiclass_pred"]

        results: Dict[str, Dict[str, float]] = {}
        benign_idx = label_info.label_to_index.get(self.data_cfg.benign_label, None)

        for cls, idx in label_info.label_to_index.items():
            if cls == self.data_cfg.benign_label:
                continue

            mask = y_multi == idx
            if not mask.any():
                continue

            # Detection rate: fraction of samples of this class predicted as attack (binary=1)
            detection_rate = float((binary_prob[mask] > 0.5).mean())

            # Most confused with (multiclass)
            confused_pred = multi_pred[mask]
            counts = np.bincount(confused_pred, minlength=len(label_info.classes))
            most_confused_idx = counts.argmax()
            most_confused_label = label_info.index_to_label[most_confused_idx]

            results[cls] = {
                "detection_rate": detection_rate,
                "avg_binary_confidence": float(binary_prob[mask].mean()),
                "most_confused_with": most_confused_label,
            }

        self.results["zero_day"] = results
        return results

    # ------------------------------------------------------------------
    # Scenario 4: Adversarial perturbation robustness
    # ------------------------------------------------------------------
    def adversarial_evaluation(self) -> Dict[str, Dict[str, float]]:
        train_df, _, test_df = self._load_train_val_test()
        preprocessor = TabularPreprocessor(self.data_cfg)
        _ = preprocessor.fit_transform(train_df)
        _, _, label_info = build_label_info(train_df, self.data_cfg)

        X_test, y_bin, y_multi = self._build_features_and_labels(test_df, preprocessor, label_info)

        base_preds = self._run_model(X_test)
        if "multiclass_pred" not in base_preds:
            self.results["adversarial"] = {}
            return {}

        base_f1 = f1_score(y_multi, base_preds["multiclass_pred"], average="weighted")

        epsilons = [0.01, 0.05, 0.1, 0.2]
        perturbation_results: Dict[str, Dict[str, float]] = {}

        for eps in epsilons:
            noise = np.random.normal(0.0, eps, size=X_test.shape).astype("float32")
            X_adv = (X_test + noise).astype("float32")
            adv_preds = self._run_model(X_adv)
            if "multiclass_pred" not in adv_preds:
                continue
            y_pred_adv = adv_preds["multiclass_pred"]
            adv_f1 = f1_score(y_multi, y_pred_adv, average="weighted")

            # Evasion rate: fraction of originally correctly classified samples that become misclassified
            originally_correct = base_preds["multiclass_pred"] == y_multi
            now_incorrect = (y_pred_adv != y_multi) & originally_correct
            evasion_rate = float(now_incorrect.sum() / max(originally_correct.sum(), 1))

            key = f"epsilon_{eps:.2f}"
            perturbation_results[key] = {
                "f1_weighted": float(adv_f1),
                "degradation": float(base_f1 - adv_f1),
                "evasion_rate": evasion_rate,
            }

        self.results["adversarial"] = {"perturbation": perturbation_results}
        return self.results["adversarial"]

    # ------------------------------------------------------------------
    # Scenario 5: Temporal stability / concept drift
    # ------------------------------------------------------------------
    def temporal_evaluation(self, freq: str = "1W") -> Dict:
        """Evaluate performance across time windows on a temporally ordered set."""

        # If we have an explicit temporal dataset, use it; otherwise fall back to train_csv
        temporal_path = getattr(self.data_cfg, "temporal_csv", None) or self.data_cfg.train_csv
        df = pd.read_csv(temporal_path)
        if self.data_cfg.timestamp_col not in df.columns:
            self.results["temporal"] = {"weekly_results": [], "degradation_trend": 0.0, "stable": True}
            return self.results["temporal"]

        df[self.data_cfg.timestamp_col] = pd.to_datetime(
            df[self.data_cfg.timestamp_col], errors="coerce"
        )
        df = df.dropna(subset=[self.data_cfg.timestamp_col])
        df = df.sort_values(self.data_cfg.timestamp_col)

        # Fit on earliest portion of data to simulate training on earlier timeframe
        split_idx = int(len(df) * 0.3)
        train_df = df.iloc[:split_idx]
        eval_df = df.iloc[split_idx:]

        preprocessor = TabularPreprocessor(self.data_cfg)
        _ = preprocessor.fit_transform(train_df)
        _, _, label_info = build_label_info(train_df, self.data_cfg)

        # Evaluate week by week
        start = eval_df[self.data_cfg.timestamp_col].min()
        end = eval_df[self.data_cfg.timestamp_col].max()
        time_index = pd.date_range(start=start, end=end, freq=freq)

        weekly_results: List[Dict] = []
        weeks = list(range(len(time_index) - 1))
        f1_values: List[float] = []

        for i in weeks:
            mask = (eval_df[self.data_cfg.timestamp_col] >= time_index[i]) & (
                eval_df[self.data_cfg.timestamp_col] < time_index[i + 1]
            )
            window_df = eval_df[mask]
            if window_df.empty:
                continue

            X_w, _, y_w_multi = self._build_features_and_labels(window_df, preprocessor, label_info)
            preds = self._run_model(X_w)
            if "multiclass_pred" not in preds:
                continue

            y_pred_w = preds["multiclass_pred"]
            f1_w = f1_score(y_w_multi, y_pred_w, average="weighted")
            acc_w = accuracy_score(y_w_multi, y_pred_w)

            weekly_results.append(
                {
                    "week_index": i,
                    "start": time_index[i],
                    "end": time_index[i + 1],
                    "accuracy": float(acc_w),
                    "f1_weighted": float(f1_w),
                    "samples": int(len(window_df)),
                }
            )
            f1_values.append(f1_w)

        if len(weekly_results) >= 2:
            xs = np.arange(len(weekly_results))
            ys = np.array([w["f1_weighted"] for w in weekly_results])
            # Simple linear trend
            coeffs = np.polyfit(xs, ys, 1)
            trend = float(coeffs[0])
        else:
            trend = 0.0

        stable = abs(trend) < 0.01

        self.results["temporal"] = {
            "weekly_results": weekly_results,
            "degradation_trend": trend,
            "stable": stable,
        }
        return self.results["temporal"]

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------
    def evaluate_all(self) -> Dict[str, Dict]:
        """Run all evaluation scenarios and return a nested results dict."""

        self.standard_evaluation()
        self.cross_dataset_evaluation()
        self.zero_day_evaluation()
        self.adversarial_evaluation()
        self.temporal_evaluation()
        return self.results
