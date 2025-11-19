#!/usr/bin/env python
"""Data preparation script for network IDS datasets.

Key steps:
- Load raw dataset (CICIDS2017, UNSW-NB15, generic CSV, or PCAP placeholder)
- Basic cleaning and label normalization (for CICIDS2017 / UNSW)
- Optional feature extraction using NetworkFeatureExtractor
- Stratified train/val/test split
- Basic dataset analysis and plots
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ids_pipeline.config import load_config
from ids_pipeline.feature_engineering import NetworkFeatureExtractor


# ---------------------------------------------------------------------------
# Dataset-specific loaders
# ---------------------------------------------------------------------------


def load_raw_data(input_path: str, dataset_type: str) -> pd.DataFrame:
    print(f"Loading data from {input_path} (type={dataset_type})")

    if dataset_type.lower() == "cicids2017":
        df = pd.read_csv(input_path)
        df = clean_cicids2017(df)
    elif dataset_type.lower() == "unsw_nb15":
        df = pd.read_csv(input_path)
        df = clean_unsw_nb15(df)
    elif dataset_type.lower() == "pcap":
        # Placeholder: requires custom PCAP processing
        raise NotImplementedError(
            "PCAP support is not implemented. Convert PCAP to flow CSV first "
            "and use dataset_type='generic' or a known dataset type."
        )
    else:
        df = pd.read_csv(input_path)
    print(f"Loaded {len(df)} rows")
    return df


def clean_cicids2017(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(thresh=int(len(df.columns) * 0.7))

    if "Label" in df.columns:
        label_col = "Label"
    else:
        label_col = "label"

    mapping = {
        "BENIGN": "benign",
        "DoS Hulk": "dos",
        "DoS GoldenEye": "dos",
        "DoS slowloris": "dos",
        "DoS Slowhttptest": "dos",
        "DDoS": "ddos",
        "PortScan": "port_scan",
        "FTP-Patator": "brute_force",
        "SSH-Patator": "brute_force",
        "Bot": "botnet",
        "Web Attack – Brute Force": "web_attack",
        "Web Attack – XSS": "web_attack",
        "Web Attack – Sql Injection": "web_attack",
        "Infiltration": "intrusion",
        "Heartbleed": "exploit",
    }
    df[label_col] = df[label_col].map(mapping).fillna(df[label_col])
    return df


def clean_unsw_nb15(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(thresh=int(len(df.columns) * 0.7))

    # UNSW-NB15 often has "label" as 0/1 and "attack_cat" as category
    if "attack_cat" in df.columns:
        df["attack_cat"] = df["attack_cat"].fillna("benign")
    return df


# ---------------------------------------------------------------------------
# Analysis & splitting
# ---------------------------------------------------------------------------


def analyze_dataset(df: pd.DataFrame, label_col: str, out_dir: Path) -> None:
    print("\n=== DATASET ANALYSIS ===")
    print(f"Total samples: {len(df)}")
    print(f"Total columns: {len(df.columns)}")

    if label_col in df.columns:
        class_counts = df[label_col].value_counts()
        print("\nClass distribution:")
        for cls, cnt in class_counts.items():
            print(f"  {cls:20s}: {cnt:8d} ({cnt / len(df) * 100:5.2f}%)")

        imbalance = class_counts.max() / max(class_counts.min(), 1)
        print(f"Imbalance ratio: {imbalance:.2f}")

        # Simple bar plot
        plt.figure(figsize=(10, 5))
        class_counts.plot(kind="bar")
        plt.title("Class distribution")
        plt.ylabel("Count")
        plt.tight_layout()
        out_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_dir / "class_distribution.png", dpi=200)
        plt.close()

    # Save describe()
    with open(out_dir / "dataset_summary.txt", "w", encoding="utf-8") as f:
        f.write(df.describe(include="all", datetime_is_numeric=True).to_string())


def split_data(
    df: pd.DataFrame,
    label_col: str,
    test_size: float,
    val_size: float,
    out_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    from sklearn.model_selection import train_test_split

    labels = df[label_col]

    train_val, test = train_test_split(
        df,
        test_size=test_size,
        stratify=labels,
        random_state=42,
    )

    val_fraction_rel = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=val_fraction_rel,
        stratify=train_val[label_col],
        random_state=42,
    )

    print(
        f"Train={len(train)} ({len(train)/len(df):.1%}), "
        f"Val={len(val)} ({len(val)/len(df):.1%}), "
        f"Test={len(test)} ({len(test)/len(df):.1%})",
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / "train.csv", index=False)
    val.to_csv(out_dir / "val.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)

    return train, val, test


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------


def maybe_extract_features(df: pd.DataFrame, config, out_dir: Path) -> pd.DataFrame:
    """Extract engineered features if raw features not already present.

    Heuristic: if `pkt_rate` is not in the DataFrame, assume raw and run
    NetworkFeatureExtractor.
    """

    if "pkt_rate" in df.columns:
        return df

    print("Extracting engineered features with NetworkFeatureExtractor...")
    extractor = NetworkFeatureExtractor(
        window_size=config.preprocessing.window_size,
        max_payload_bytes=config.preprocessing.max_payload_bytes,
        use_graph_features=config.preprocessing.use_graph_features,
        use_payload_features=config.preprocessing.use_payload_features,
    )

    features = extractor.extract_features(df, data_format="csv")
    # Preserve label column if present
    if config.data.label_col in df.columns:
        features[config.data.label_col] = df[config.data.label_col].values

    # Save feature names
    with open(out_dir / "feature_names.txt", "w", encoding="utf-8") as f:
        for i, col in enumerate(features.columns, 1):
            f.write(f"{i}. {col}\n")

    return features


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare network traffic data for IDS")
    parser.add_argument("--input", required=True, help="Path to raw dataset (CSV)")
    parser.add_argument("--output", required=True, help="Output directory for processed data")
    parser.add_argument(
        "--dataset-type",
        default="generic",
        choices=["cicids2017", "unsw_nb15", "pcap", "generic"],
        help="Dataset type (affects cleaning and labels)",
    )
    parser.add_argument("--config", default="configs/advanced_model.yaml", help="Config file")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test fraction")
    parser.add_argument("--val-size", type=float, default=0.1, help="Validation fraction")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = load_config(args.config)
    label_col = config.data.label_col

    print("""\n==============================\n DATA PREPARATION PIPELINE\n==============================""")

    df = load_raw_data(args.input, args.dataset_type)
    analyze_dataset(df, label_col, out_dir)

    df_feats = maybe_extract_features(df, config, out_dir)

    train, val, test = split_data(
        df_feats,
        label_col=label_col,
        test_size=args.test_size,
        val_size=args.val_size,
        out_dir=out_dir,
    )

    # Metadata
    class_counts = train[label_col].value_counts()
    imbalance_ratio = float(class_counts.max() / max(class_counts.min(), 1))

    meta = {
        "dataset_type": args.dataset_type,
        "total_samples": int(len(df_feats)),
        "num_features": int(len(df_feats.columns) - 1),
        "num_classes": int(df_feats[label_col].nunique()) if label_col in df_feats.columns else 0,
        "classes": df_feats[label_col].unique().tolist() if label_col in df_feats.columns else [],
        "train_samples": int(len(train)),
        "val_samples": int(len(val)),
        "test_samples": int(len(test)),
        "imbalance_ratio": imbalance_ratio,
    }

    import json

    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("""\n==============================\n DATA PREPARATION COMPLETE\n==============================""")
    print(f"Output dir: {out_dir}")
    print("Files:")
    print("  - train.csv, val.csv, test.csv")
    print("  - metadata.json")
    print("  - feature_names.txt (if features were extracted)")
    print("  - class_distribution.png, dataset_summary.txt")


if __name__ == "__main__":
    main()
