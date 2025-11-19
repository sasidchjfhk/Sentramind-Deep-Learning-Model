#!/usr/bin/env python
"""Comprehensive evaluation script for the IDS model."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ids_pipeline.config import load_config
from ids_pipeline.train import _build_model_and_optim  # reuse model construction
from ids_pipeline.utils import get_device
from evaluation.evaluator import ComprehensiveEvaluator
from evaluation.report_generator import EvaluationReportGenerator
from evaluation.visualizations import generate_all_visualizations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Comprehensive IDS evaluation")
    parser.add_argument("--model", required=True, help="Path to trained model (best_model.pt)")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--output", default="evaluation_results", help="Output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = load_config(args.config)
    device = get_device(config.training.device)

    # Load model checkpoint (handle PyTorch 2.6+ weights_only security change)
    try:
        ckpt = torch.load(args.model, map_location=device, weights_only=False)
    except Exception as e:
        print(f"Warning: Failed to load with weights_only=False: {e}")
        # Fallback for older PyTorch versions
        ckpt = torch.load(args.model, map_location=device)
    if "config" in ckpt:
        # Prefer the config stored with the model for consistency
        config = ckpt["config"]

    # Build model using the same helper as train_main
    # We only need the model; optimizer and losses are ignored here
    from ids_pipeline.data import prepare_dataloaders

    train_loader, _, _, preprocessor, label_info = prepare_dataloaders(config)
    first_batch = next(iter(train_loader))
    input_dim = first_batch["features"].shape[1]
    num_classes = len(label_info.classes)

    class_counts = torch.zeros(num_classes)  # unused but required by signature
    model, _, _, _ = _build_model_and_optim(config, input_dim, num_classes, class_counts)

    # Load trained weights
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict, strict=False)

    evaluator = ComprehensiveEvaluator(model, config, device=device)
    results = evaluator.evaluate_all()

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Visualizations
    generate_all_visualizations(results, output_dir)

    # HTML report
    report_path = output_dir / "evaluation_report.html"
    report_gen = EvaluationReportGenerator()
    report_gen.generate(results, str(report_path))

    # Save raw results
    import json

    with open(output_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"Evaluation complete. Report saved to {report_path}")


if __name__ == "__main__":
    main()
