"""Baseline models for IDS benchmarking."""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression


@dataclass
class BaselineModels:
    """Factory for common baseline models."""

    @staticmethod
    def random_forest(n_estimators: int = 200) -> RandomForestClassifier:
        return RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=None,
            min_samples_split=10,
            n_jobs=-1,
            random_state=42,
            class_weight="balanced_subsample",
        )

    @staticmethod
    def gradient_boosting(n_estimators: int = 200) -> GradientBoostingClassifier:
        return GradientBoostingClassifier(
            n_estimators=n_estimators,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
        )

    @staticmethod
    def logistic_regression() -> LogisticRegression:
        return LogisticRegression(
            max_iter=1000,
            n_jobs=-1,
            random_state=42,
            class_weight="balanced",
        )

    @staticmethod
    def xgboost(n_estimators: int = 200):
        """Return an XGBoost classifier if xgboost is installed.

        This function will raise a RuntimeError with a helpful message if
        xgboost is not available, rather than failing at import-time.
        """

        try:
            from xgboost import XGBClassifier  # type: ignore
        except Exception as e:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "xgboost package is not installed. Install it with `pip install xgboost` "
                "to use the XGBoost baseline."
            ) from e

        return XGBClassifier(
            n_estimators=n_estimators,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=42,
        )
