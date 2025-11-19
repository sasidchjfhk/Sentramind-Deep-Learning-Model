#!/usr/bin/env python
"""Run the full IDS pipeline: pretrain -> train -> evaluate -> benchmark."""

from __future__ import annotations

import argparse
import subprocess


def run_step(cmd, description: str) -> None:
    print("\n" + "=" * 80)
    print(description)
    print("=" * 80)
    print("Command:", " ".join(cmd))
    print()

    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise SystemExit(f"Step failed: {description}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full advanced IDS pipeline")
    parser.add_argument("--config", default="configs/advanced_model.yaml", help="Config file path")
    parser.add_argument("--skip-pretrain", action="store_true", help="Skip self-supervised pretraining")
    parser.add_argument("--skip-eval", action="store_true", help="Skip comprehensive evaluation")
    parser.add_argument("--skip-benchmark", action="store_true", help="Skip baseline benchmarking")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(
        """\n"""
        "════════════════════════════════════════════════════════════════════════════\n"
        "  ADVANCED NETWORK IDS PIPELINE\n"
        "════════════════════════════════════════════════════════════════════════════\n"
    )

    # 1) Self-supervised pretraining
    if not args.skip_pretrain:
        run_step(
            ["python", "scripts/pretrain.py", "--config", args.config],
            "Step 1: Self-supervised pretraining",
        )

    # 2) Supervised training
    run_step(
        ["python", "scripts/train.py", "--config", args.config],
        "Step 2: Supervised training",
    )

    # 3) Comprehensive evaluation
    if not args.skip_eval:
        run_step(
            [
                "python",
                "scripts/evaluate.py",
                "--model",
                "runs/ids_advanced_model/best_model.pt",
                "--config",
                args.config,
                "--output",
                "evaluation_results",
            ],
            "Step 3: Comprehensive evaluation",
        )

    # 4) Benchmark against baselines
    if not args.skip_benchmark:
        run_step(
            [
                "python",
                "scripts/benchmark.py",
                "--model",
                "runs/ids_advanced_model/best_model.pt",
                "--config",
                args.config,
                "--output",
                "benchmark_results.json",
            ],
            "Step 4: Baseline benchmarking",
        )

    print(
        """\n"""
        "════════════════════════════════════════════════════════════════════════════\n"
        "  PIPELINE COMPLETED\n"
        "════════════════════════════════════════════════════════════════════════════\n"
        "Results:\n"
        "  - Training logs: runs/ids_advanced_model/\n"
        "  - Evaluation:    evaluation_results/evaluation_report.html\n"
        "  - Benchmarks:    benchmark_results.json\n"
    )


if __name__ == "__main__":
    main()
