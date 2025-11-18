#!/usr/bin/env python
"""Run benchmark comparison between the advanced IDS model and baselines."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ids_pipeline.config import load_config
from ids_pipeline.data import IDSTabularDataset, prepare_dataloaders
from ids_pipeline.train import _build_model_and_optim
from ids_pipeline.utils import get_device
from benchmarks.baselines import BaselineModels
from benchmarks.benchmark_suite import BenchmarkSuite


class TorchIDSWrapper:
    """Wrap the PyTorch IDS model with a sklearn-style .predict interface."""

    def __init__(self, model: torch.nn.Module, device: torch.device) -> None:
        self.model = model
        self.device = device
        self.model.to(self.device)
        self.model.eval()

    def predict(self, X: np.ndarray):  # type: ignore[override]
        with torch.no_grad():
            x_tensor = torch.from_numpy(X.astype("float32")).to(self.device)
            outputs = self.model(features=x_tensor)
            if "multiclass" in outputs:
                logits = outputs["multiclass"]
                preds = logits.argmax(dim=1).cpu().numpy()
            else:
                # Fallback to binary
                logits = outputs["binary"].squeeze(-1)
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).long().cpu().numpy()
        return preds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark IDS models against baselines")
    parser.add_argument("--model", required=True, help="Path to trained model (best_model.pt)")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--output", default="benchmark_results.json", help="Path to save JSON results")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = load_config(args.config)
    device = get_device(config.training.device)

    # Prepare data loaders to obtain feature dimensionality and labels
    train_loader, val_loader, test_loader, preprocessor, label_info = prepare_dataloaders(config)

    # Accumulate full train/test arrays for baselines
    def loader_to_arrays(loader):
        xs, ys = [], []
        for batch in loader:
            xs.append(batch["features"].numpy())
            ys.append(batch["y_multiclass"].numpy())
        return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

    X_train, y_train = loader_to_arrays(train_loader)
    X_test, y_test = loader_to_arrays(test_loader)

    # Build advanced IDS model architecture
    first_batch = next(iter(train_loader))
    input_dim = first_batch["features"].shape[1]
    num_classes = len(label_info.classes)

    # Dummy class_counts (only used for weighting); we recompute from y_train
    class_counts = np.bincount(y_train, minlength=num_classes)
    class_counts_t = torch.from_numpy(class_counts.astype("int64"))

    model, _, _, _ = _build_model_and_optim(config, input_dim, num_classes, class_counts_t)

    # Load trained weights
    ckpt = torch.load(args.model, map_location=device)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict, strict=False)

    # Evaluate your model directly on test set
    ids_wrapper = TorchIDSWrapper(model, device)
    y_pred_ids = ids_wrapper.predict(X_test)
    acc_ids = accuracy_score(y_test, y_pred_ids)
    f1_ids = f1_score(y_test, y_pred_ids, average="weighted")

    print("Your Advanced IDS:")
    print(f"  Accuracy      : {acc_ids:.4f}")
    print(f"  F1 (weighted) : {f1_ids:.4f}")

    # Train classical baselines on the same feature space
    print("\nTraining baseline models...")
    baselines = {
        "RandomForest": BaselineModels.random_forest(),
        "GradientBoosting": BaselineModels.gradient_boosting(),
        "LogisticRegression": BaselineModels.logistic_regression(),
    }

    for name, clf in baselines.items():
        print(f"  Fitting {name}...")
        clf.fit(X_train, y_train)

    # Optionally add XGBoost if available
    try:
        xgb = BaselineModels.xgboost()
        print("  Fitting XGBoost...")
        xgb.fit(X_train, y_train)
        baselines["XGBoost"] = xgb
    except RuntimeError as e:
        print(str(e))

    # Build benchmark suite
    suite = BenchmarkSuite()
    # Register your model as well for unified summary
    suite.register_model("Advanced IDS", ids_wrapper, is_torch=True)
    for name, clf in baselines.items():
        suite.register_model(name, clf)

    results = suite.run_benchmarks(X_test, y_test)

    # Store results including your model's direct metrics
    results["Advanced IDS"]["accuracy"] = float(acc_ids)
    results["Advanced IDS"]["f1_weighted"] = float(f1_ids)

    import json

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nBenchmark results saved to {args.output}")


if __name__ == "__main__":
    main()
