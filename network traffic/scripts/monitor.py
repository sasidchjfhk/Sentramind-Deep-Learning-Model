#!/usr/bin/env python
"""
Script for monitoring model performance and drift.

This script creates a dashboard for monitoring model metrics
and detecting concept drift in input data and predictions.
"""

import argparse
import os
import sys
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ids_pipeline.config import load_config
from ids_pipeline.data import TabularPreprocessor
from ids_pipeline.monitoring import MetricsTracker, DistributionMonitor
from ids_pipeline.utils import get_device, set_random_seed


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Monitor IDS model performance and drift")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--data", type=str, required=True, help="Path to data with ground truth labels")
    parser.add_argument("--predictions", type=str, required=True, help="Path to predictions CSV")
    parser.add_argument("--output", type=str, default="monitoring", help="Directory to save monitoring artifacts")
    parser.add_argument("--set-reference", action="store_true", help="Set reference distributions for drift detection")
    return parser.parse_args()


def main() -> None:
    """Main entry point for monitoring."""
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Load config
    config = load_config(args.config)
    
    # Load data with ground truth
    print(f"Loading ground truth data from {args.data}")
    data_df = pd.read_csv(args.data)
    
    # Load predictions
    print(f"Loading predictions from {args.predictions}")
    pred_df = pd.read_csv(args.predictions)
    
    # Make sure we have matching data
    if len(data_df) != len(pred_df):
        print(f"WARNING: Data and predictions have different lengths ({len(data_df)} vs {len(pred_df)})")
        # Try to match by ID if possible
        if "flow_id" in data_df.columns and "flow_id" in pred_df.columns:
            print("Merging data and predictions by flow_id")
            merged_df = pd.merge(data_df, pred_df, on="flow_id", suffixes=("", "_pred"))
        else:
            print("Cannot match data and predictions, using first min(len(data), len(pred)) rows")
            n = min(len(data_df), len(pred_df))
            data_df = data_df.iloc[:n]
            pred_df = pred_df.iloc[:n]
            merged_df = pd.concat([data_df, pred_df], axis=1)
    else:
        merged_df = pd.concat([data_df, pred_df], axis=1)
    
    # Extract ground truth labels, predictions, and features
    label_col = config.data.label_col
    if label_col not in data_df.columns:
        print(f"ERROR: Label column '{label_col}' not found in data")
        return
    
    # Get binary ground truth
    y_true = (data_df[label_col] != config.data.benign_label).astype(int).values
    
    # Get binary predictions
    if "is_attack" in pred_df.columns:
        y_pred = pred_df["is_attack"].astype(int).values
    elif "attack_probability" in pred_df.columns:
        threshold = 0.5  # Could be configured
        y_pred = (pred_df["attack_probability"] > threshold).astype(int).values
    else:
        print("ERROR: No prediction column found in predictions CSV")
        return
    
    # Get prediction scores
    if "attack_probability" in pred_df.columns:
        y_score = pred_df["attack_probability"].values
    else:
        y_score = y_pred.astype(float)
    
    # Get features for drift detection
    preprocessor = TabularPreprocessor(config.data)
    preprocessor.fit(data_df)
    features = preprocessor.transform(data_df)
    feature_names = preprocessor.feature_cols_
    
    # Initialize metrics tracker
    metrics_tracker = MetricsTracker(
        log_dir=args.output,
        experiment_name=config.logging.experiment_name,
        alert_thresholds={
            "accuracy": 0.95,
            "precision": 0.95,
            "recall": 0.9,
            "f1": 0.9,
            "false_positive_rate": 0.01,
        }
    )
    
    # Initialize distribution monitor
    drift_monitor = DistributionMonitor(
        feature_names=feature_names,
        log_dir=args.output,
        experiment_name=config.logging.experiment_name,
        drift_threshold=0.1,
    )
    
    # Set reference distributions if requested
    if args.set_reference:
        print("Setting reference distributions for drift detection")
        drift_monitor.set_reference_distributions(features, y_score)
    
    # Update metrics
    timestamp = datetime.now()
    metrics = metrics_tracker.update_metrics(y_true, y_pred, y_score, timestamp)
    print("Performance metrics:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    # Compute drift
    drift_results = drift_monitor.compute_drift(features, y_score, timestamp)
    if "prediction_drift" in drift_results:
        print(f"Prediction drift: {drift_results['prediction_drift']:.4f}")
    
    # Generate plots
    print("Generating monitoring plots...")
    
    # Plot metrics over time
    metrics_fig = metrics_tracker.plot_metrics_over_time(
        metrics=["accuracy", "precision", "recall", "f1", "false_positive_rate"],
        save_path=os.path.join(args.output, "metrics_over_time.png")
    )
    
    # Plot drift over time
    if len(drift_monitor.distribution_history["timestamp"]) > 1:
        drift_fig = drift_monitor.plot_drift_over_time(
            save_path=os.path.join(args.output, "drift_over_time.png")
        )
    
    # Generate metrics report
    report = metrics_tracker.generate_metrics_report()
    
    # Save report to JSON
    with open(os.path.join(args.output, "metrics_report.json"), "w") as f:
        import json
        json.dump(report, f, indent=2)
    
    # Generate HTML report
    html_report = generate_html_report(
        metrics=report,
        drift_results=drift_results,
        alerts=metrics_tracker.alerts,
    )
    
    with open(os.path.join(args.output, "monitoring_report.html"), "w") as f:
        f.write(html_report)
    
    print(f"Monitoring artifacts saved to {args.output}")
    print(f"View the report at {os.path.join(args.output, 'monitoring_report.html')}")


def generate_html_report(
    metrics: Dict,
    drift_results: Dict,
    alerts: List[Dict],
) -> str:
    """
    Generate HTML report for monitoring.
    
    Args:
        metrics: Dictionary of metrics from MetricsTracker.generate_metrics_report
        drift_results: Dictionary of drift results
        alerts: List of alerts
        
    Returns:
        HTML report as string
    """
    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>IDS Model Monitoring Report</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; }
            h1, h2, h3 { color: #333; }
            table { border-collapse: collapse; width: 100%; margin-bottom: 20px; }
            th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
            th { background-color: #f2f2f2; }
            tr:nth-child(even) { background-color: #f9f9f9; }
            .good { color: green; }
            .warning { color: orange; }
            .critical { color: red; }
            .metric-card {
                border: 1px solid #ddd;
                border-radius: 4px;
                padding: 10px;
                margin: 10px;
                display: inline-block;
                width: 200px;
                text-align: center;
                background-color: #f9f9f9;
            }
            .metric-value {
                font-size: 24px;
                font-weight: bold;
                margin: 10px 0;
            }
            .trend-up:before { content: "↑ "; color: green; }
            .trend-down:before { content: "↓ "; color: red; }
            .trend-stable:before { content: "→ "; color: gray; }
            .section { margin-bottom: 30px; }
            .alert { 
                background-color: #ffe6e6; 
                border-left: 5px solid #ff4d4d; 
                padding: 10px;
                margin-bottom: 10px;
            }
            img { max-width: 100%; height: auto; border: 1px solid #ddd; }
        </style>
    </head>
    <body>
        <h1>IDS Model Monitoring Report</h1>
        <p>Generated on """ + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + """</p>
        
        <div class="section">
            <h2>Key Metrics</h2>
            <div>
    """
    
    # Add metric cards
    for metric_name, metric_data in metrics.items():
        if metric_name in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
            trend_class = "trend-stable"
            if metric_data["trend"] == "improving":
                trend_class = "trend-up"
            elif metric_data["trend"] == "degrading":
                trend_class = "trend-down"
            
            html += f"""
                <div class="metric-card">
                    <h3>{metric_name.capitalize()}</h3>
                    <div class="metric-value">{metric_data["current"]:.4f}</div>
                    <div class="{trend_class}">{metric_data["trend"]}</div>
                    <div>Min: {metric_data["min"]:.4f}</div>
                    <div>Avg: {metric_data["avg"]:.4f}</div>
                    <div>Max: {metric_data["max"]:.4f}</div>
                </div>
            """
    
    html += """
            </div>
        </div>
    """
    
    # Add alerts section
    html += """
        <div class="section">
            <h2>Alerts</h2>
    """
    
    if alerts:
        for alert in alerts:
            html += f"""
                <div class="alert">
                    <strong>{alert["timestamp"]}</strong><br>
                    {alert["message"]}
                </div>
            """
    else:
        html += "<p>No alerts at this time.</p>"
    
    html += """
        </div>
    """
    
    # Add drift section
    html += """
        <div class="section">
            <h2>Distribution Drift</h2>
    """
    
    if "prediction_drift" in drift_results:
        drift_class = "good"
        if drift_results["drift_detected"]:
            drift_class = "critical"
        
        html += f"""
            <p>Prediction Distribution Drift: <span class="{drift_class}">{drift_results["prediction_drift"]:.4f}</span></p>
        """
        
        if "feature_drift" in drift_results and drift_results["feature_drift"]:
            html += """
                <h3>Top Drifting Features</h3>
                <table>
                    <tr>
                        <th>Feature</th>
                        <th>Drift Score</th>
                    </tr>
            """
            
            # Sort features by drift score
            sorted_features = sorted(
                drift_results["feature_drift"].items(),
                key=lambda x: x[1],
                reverse=True
            )[:10]  # Top 10
            
            for feature_name, drift_score in sorted_features:
                drift_class = "good"
                if drift_score > 0.05:
                    drift_class = "warning"
                if drift_score > 0.1:
                    drift_class = "critical"
                    
                html += f"""
                    <tr>
                        <td>{feature_name}</td>
                        <td class="{drift_class}">{drift_score:.4f}</td>
                    </tr>
                """
                
            html += """
                </table>
            """
    else:
        html += "<p>No drift analysis available. Use --set-reference to establish reference distributions.</p>"
    
    html += """
        </div>
    """
    
    # Add visualizations section
    html += """
        <div class="section">
            <h2>Visualizations</h2>
            <div>
                <h3>Metrics Over Time</h3>
                <img src="metrics_over_time.png" alt="Metrics Over Time">
            </div>
            <div>
                <h3>Drift Over Time</h3>
                <img src="drift_over_time.png" alt="Drift Over Time">
            </div>
        </div>
    """
    
    html += """
    </body>
    </html>
    """
    
    return html


if __name__ == "__main__":
    main()
