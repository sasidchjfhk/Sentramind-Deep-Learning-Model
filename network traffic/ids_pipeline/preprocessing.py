"""High-level preprocessing pipeline for the IDS.

This module provides IDSPreprocessor, which orchestrates:
- NetworkFeatureExtractor (flow/behaviour/payload/graph features)
- IntelligentFeatureSelector for dimensionality reduction
- Scaling and label encoding

It is designed for use in data preparation scripts and advanced evaluation
pipelines. The core training loop can continue to use TabularPreprocessor
from `ids_pipeline.data` for simplicity, while this module powers richer
offline feature engineering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, RobustScaler, StandardScaler

from .config import DataConfig, PreprocessingConfig
from .feature_engineering import NetworkFeatureExtractor
from .feature_selection import FeatureSelectionConfig, IntelligentFeatureSelector


SCALERS = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
}


@dataclass
class IDSPreprocessor:
    """End-to-end preprocessing pipeline for IDS data."""

    data_cfg: DataConfig
    prep_cfg: PreprocessingConfig

    def __post_init__(self) -> None:
        self.feature_extractor = NetworkFeatureExtractor(
            window_size=self.prep_cfg.window_size,
            max_payload_bytes=self.prep_cfg.max_payload_bytes,
            use_graph_features=self.prep_cfg.use_graph_features,
            use_payload_features=self.prep_cfg.use_payload_features,
        )
        fs_cfg = FeatureSelectionConfig(
            variance_threshold=self.prep_cfg.variance_threshold,
            correlation_threshold=self.prep_cfg.correlation_threshold,
            importance_method=self.prep_cfg.importance_method,
            top_k_features=self.prep_cfg.top_k_features,
            critical_features=self.prep_cfg.critical_features,
        )
        self.feature_selector = IntelligentFeatureSelector(fs_cfg)
        self.scaler: Optional[Any] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.selected_features_: Optional[list[str]] = None

    # ------------------------------------------------------------------
    # Core pipeline
    # ------------------------------------------------------------------
    def _handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    def _make_scaler(self):
        scaler_cls = SCALERS.get(self.prep_cfg.scaling_method.lower(), StandardScaler)
        return scaler_cls()

    def fit_transform(
        self,
        data: pd.DataFrame,
        labels: Optional[pd.Series] = None,
        data_format: str = "csv",
    ) -> Tuple[pd.DataFrame, Optional[np.ndarray]]:
        """Run full pipeline: feature extraction -> selection -> scaling -> encode labels."""

        # Step 1: Feature extraction
        features = self.feature_extractor.extract_features(data, data_format=data_format)
        features = self._handle_missing(features)

        # Step 2: Feature selection (requires labels)
        if labels is not None:
            X_sel = self.feature_selector.fit_select(features, labels)
        else:
            X_sel = features

        self.selected_features_ = list(X_sel.columns)

        # Step 3: Scaling
        self.scaler = self._make_scaler()
        X_scaled = self.scaler.fit_transform(X_sel.values)
        X_scaled_df = pd.DataFrame(X_scaled, columns=X_sel.columns, index=X_sel.index)

        # Step 4: Label encoding
        y_encoded: Optional[np.ndarray] = None
        if labels is not None:
            self.label_encoder = LabelEncoder()
            y_encoded = self.label_encoder.fit_transform(labels.astype(str))

        return X_scaled_df, y_encoded

    def transform(self, data: pd.DataFrame, data_format: str = "csv") -> pd.DataFrame:
        if self.scaler is None or self.selected_features_ is None:
            raise RuntimeError("IDSPreprocessor must be fitted before calling transform().")

        features = self.feature_extractor.extract_features(data, data_format=data_format)
        features = self._handle_missing(features)

        # Align to selected features; missing ones become zeros
        for col in self.selected_features_:
            if col not in features.columns:
                features[col] = 0.0
        features = features[self.selected_features_]

        X_scaled = self.scaler.transform(features.values)
        return pd.DataFrame(X_scaled, columns=self.selected_features_, index=features.index)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        """Save the fitted pipeline to disk using joblib."""

        obj = {
            "data_cfg": self.data_cfg,
            "prep_cfg": self.prep_cfg,
            "feature_selector": self.feature_selector,
            "scaler": self.scaler,
            "label_encoder": self.label_encoder,
            "selected_features_": self.selected_features_,
        }
        joblib.dump(obj, path)

    @staticmethod
    def load(path: str) -> "IDSPreprocessor":
        """Load a previously saved pipeline."""

        obj = joblib.load(path)
        pre = IDSPreprocessor(data_cfg=obj["data_cfg"], prep_cfg=obj["prep_cfg"])
        pre.feature_selector = obj["feature_selector"]
        pre.scaler = obj["scaler"]
        pre.label_encoder = obj["label_encoder"]
        pre.selected_features_ = obj["selected_features_"]
        return pre
