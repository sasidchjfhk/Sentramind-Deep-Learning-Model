from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from .config import Config, DataConfig


@dataclass
class LabelInfo:
    classes: List[str]
    label_to_index: Dict[str, int]
    index_to_label: Dict[int, str]


class TabularPreprocessor:
    def __init__(self, cfg: DataConfig) -> None:
        self.cfg = cfg
        self.scaler: Optional[StandardScaler] = None
        self.feature_cols_: List[str] = []

    def _select_feature_columns(self, df: pd.DataFrame) -> List[str]:
        if self.cfg.feature_cols is not None:
            return list(self.cfg.feature_cols)

        cols = list(df.columns)
        drop = set(self.cfg.drop_cols + [self.cfg.label_col, self.cfg.timestamp_col])
        cols = [c for c in cols if c not in drop]
        return cols

    def fit(self, df: pd.DataFrame) -> None:
        cols = self._select_feature_columns(df)
        X = df[cols].select_dtypes(include=["number"]).astype("float32")
        if self.cfg.na_fill_value is not None:
            X = X.fillna(self.cfg.na_fill_value)

        # Remove zero-variance features
        std = X.std(axis=0)
        keep_mask = std > 0
        X = X.loc[:, keep_mask]
        cols = list(X.columns)

        # Correlation-based feature selection
        if len(cols) > 1 and self.cfg.corr_threshold < 1.0:
            corr = X.corr().abs()
            upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
            to_drop = [
                column
                for column in upper.columns
                if any(upper[column] > self.cfg.corr_threshold)
            ]
            cols = [c for c in cols if c not in to_drop]
            X = X[cols]

        self.feature_cols_ = cols

        if self.cfg.standardize and len(cols) > 0:
            self.scaler = StandardScaler()
            self.scaler.fit(X.values)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.feature_cols_:
            raise RuntimeError("Preprocessor must be fitted before calling transform().")

        X = df[self.feature_cols_].select_dtypes(include=["number"]).astype("float32")
        if self.cfg.na_fill_value is not None:
            X = X.fillna(self.cfg.na_fill_value)
        if self.scaler is not None:
            X = self.scaler.transform(X.values)
        else:
            X = X.values
        return X.astype("float32")

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        self.fit(df)
        return self.transform(df)


def build_label_info(df: pd.DataFrame, cfg: DataConfig) -> Tuple[np.ndarray, np.ndarray, LabelInfo]:
    labels_raw = df[cfg.label_col].astype(str)
    classes = sorted(labels_raw.unique().tolist())
    label_to_index = {lbl: i for i, lbl in enumerate(classes)}
    index_to_label = {i: lbl for lbl, i in label_to_index.items()}

    y_multiclass = labels_raw.map(label_to_index).astype("int64").values
    y_binary = (labels_raw != cfg.benign_label).astype("int64").values

    return y_binary, y_multiclass, LabelInfo(classes, label_to_index, index_to_label)


class IDSTabularDataset(Dataset):
    def __init__(
        self,
        features: np.ndarray,
        y_binary: Optional[np.ndarray],
        y_multiclass: Optional[np.ndarray],
    ) -> None:
        self.features = torch.from_numpy(features)
        self.y_binary = None if y_binary is None else torch.from_numpy(y_binary)
        self.y_multiclass = None if y_multiclass is None else torch.from_numpy(y_multiclass)

    def __len__(self) -> int:
        return self.features.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        x = self.features[idx]
        sample = {"features": x}
        if self.y_binary is not None:
            sample["y_binary"] = self.y_binary[idx]
        if self.y_multiclass is not None:
            sample["y_multiclass"] = self.y_multiclass[idx]
        return sample


def _time_aware_split(df: pd.DataFrame, cfg: DataConfig) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if cfg.timestamp_col not in df.columns:
        raise ValueError(f"timestamp_col '{cfg.timestamp_col}' not in dataframe")

    df_sorted = df.sort_values(cfg.timestamp_col).reset_index(drop=True)
    n = len(df_sorted)
    n_train = int(n * cfg.train_frac)
    n_val = int(n * cfg.val_frac)
    n_test = n - n_train - n_val

    train_df = df_sorted.iloc[:n_train]
    val_df = df_sorted.iloc[n_train : n_train + n_val]
    test_df = df_sorted.iloc[n_train + n_val :]
    return train_df, val_df, test_df


def prepare_dataloaders(config: Config) -> Tuple[DataLoader, DataLoader, DataLoader, TabularPreprocessor, LabelInfo]:
    cfg = config.data

    if cfg.val_csv is not None and cfg.test_csv is not None:
        train_df = pd.read_csv(cfg.train_csv)
        val_df = pd.read_csv(cfg.val_csv)
        test_df = pd.read_csv(cfg.test_csv)
    else:
        full_df = pd.read_csv(cfg.train_csv)
        train_df, val_df, test_df = _time_aware_split(full_df, cfg)

    preprocessor = TabularPreprocessor(cfg)
    X_train = preprocessor.fit_transform(train_df)

    y_train_binary, y_train_multi, label_info = build_label_info(train_df, cfg)

    # Make model num_classes consistent with data
    config.model.num_classes = len(label_info.classes)

    X_val = preprocessor.transform(val_df)
    labels_val = val_df[cfg.label_col].astype("str")
    y_val_multi_series = labels_val.map(label_info.label_to_index)
    val_mask = ~y_val_multi_series.isna()
    X_val = X_val[val_mask.values]
    y_val_multi = y_val_multi_series[val_mask].astype("int64").values
    y_val_binary = (labels_val[val_mask] != cfg.benign_label).astype("int64").values

    X_test = preprocessor.transform(test_df)
    labels_test = test_df[cfg.label_col].astype("str")
    y_test_multi_series = labels_test.map(label_info.label_to_index)
    test_mask = ~y_test_multi_series.isna()
    X_test = X_test[test_mask.values]
    y_test_multi = y_test_multi_series[test_mask].astype("int64").values
    y_test_binary = (labels_test[test_mask] != cfg.benign_label).astype("int64").values

    train_ds = IDSTabularDataset(X_train, y_train_binary, y_train_multi)
    val_ds = IDSTabularDataset(X_val, y_val_binary, y_val_multi)
    test_ds = IDSTabularDataset(X_test, y_test_binary, y_test_multi)

    train_loader = DataLoader(
        train_ds,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader, preprocessor, label_info
