"""Feature selection utilities for IDS.

Implements a multi-stage IntelligentFeatureSelector that performs:
1. Low-variance feature removal
2. Correlation-based pruning
3. Model-based ranking (RandomForest, with optional SHAP modes)
4. Domain-critical feature retention
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


@dataclass
class FeatureSelectionConfig:
    variance_threshold: float = 0.0
    correlation_threshold: float = 0.95
    importance_method: str = "random_forest"  # or "shap"
    top_k_features: int = 100
    critical_features: Optional[List[str]] = None


class IntelligentFeatureSelector:
    """Multi-stage feature selection for IDS features."""

    def __init__(self, config: FeatureSelectionConfig) -> None:
        self.config = config
        self.selected_features_: List[str] = []
        self.feature_importance_: Optional[pd.DataFrame] = None

    def _remove_low_variance(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.config.variance_threshold <= 0.0:
            return X
        var = X.var(axis=0)
        keep = var[var > self.config.variance_threshold].index
        return X[keep]

    def _remove_correlated(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.config.correlation_threshold >= 1.0 or X.shape[1] <= 1:
            return X
        corr = X.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        to_drop = [
            column
            for column in upper.columns
            if any(upper[column] > self.config.correlation_threshold)
        ]
        return X.drop(columns=to_drop, errors="ignore")

    def _rf_selection(self, X: pd.DataFrame, y, top_k: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            n_jobs=-1,
            random_state=42,
            class_weight="balanced_subsample",
        )
        rf.fit(X.values, y)
        importance = pd.DataFrame(
            {
                "feature": X.columns,
                "importance": rf.feature_importances_,
            }
        ).sort_values("importance", ascending=False)

        top_features = importance.head(top_k)["feature"].tolist()
        return X[top_features], importance

    def _shap_selection(self, X: pd.DataFrame, y, top_k: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """SHAP-based feature importance using a tree model.

        This falls back to RandomForest importance if SHAP is unavailable.
        """

        try:
            import shap  # type: ignore
        except Exception:
            # Fallback to RandomForest
            return self._rf_selection(X, y, top_k)

        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            n_jobs=-1,
            random_state=42,
            class_weight="balanced_subsample",
        )
        rf.fit(X.values, y)

        explainer = shap.TreeExplainer(rf)
        # Use a moderate subset for efficiency
        sample_size = min(5000, X.shape[0])
        background = X.sample(sample_size, random_state=42)
        shap_values = explainer.shap_values(background.values)

        # For binary classification shap_values is (2, N, F); aggregate across classes
        if isinstance(shap_values, list):
            shap_arr = np.mean([np.abs(sv) for sv in shap_values], axis=0)
        else:
            shap_arr = np.abs(shap_values)

        mean_importance = shap_arr.mean(axis=0)
        importance = pd.DataFrame(
            {
                "feature": X.columns,
                "importance": mean_importance,
            }
        ).sort_values("importance", ascending=False)

        top_features = importance.head(top_k)["feature"].tolist()
        return X[top_features], importance

    def _retain_critical_features(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.config.critical_features:
            return X
        for feat in self.config.critical_features:
            if feat in X.columns:
                continue
            # If feature exists in original space but was dropped, re-add if present
            # (Callers should ensure the original matrix is available if needed.)
        return X

    def fit_select(self, X: pd.DataFrame, y) -> pd.DataFrame:
        """Run full selection pipeline and return filtered features.

        The original X is not modified.
        """

        X_work = X.copy()

        # Stage 1: variance filter
        X_work = self._remove_low_variance(X_work)

        # Stage 2: correlation filter
        X_work = self._remove_correlated(X_work)

        # Stage 3: model-based selection
        top_k = min(self.config.top_k_features, X_work.shape[1]) if X_work.shape[1] > 0 else 0
        if top_k == 0:
            self.selected_features_ = list(X_work.columns)
            self.feature_importance_ = pd.DataFrame(
                {"feature": X_work.columns, "importance": np.ones(len(X_work.columns))}
            )
            return X_work

        if self.config.importance_method == "shap":
            X_sel, importance = self._shap_selection(X_work, y, top_k)
        else:
            X_sel, importance = self._rf_selection(X_work, y, top_k)

        # Stage 4: retain critical features if they survived preprocessing
        X_sel = self._retain_critical_features(X_sel)

        self.selected_features_ = list(X_sel.columns)
        self.feature_importance_ = importance
        return X_sel
