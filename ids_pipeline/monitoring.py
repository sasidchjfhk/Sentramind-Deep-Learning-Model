"""
Monitoring utilities for IDS model deployment.

This module implements:
1. Performance metrics tracking over time
2. Data drift detection
3. Prediction distribution monitoring
4. Alert generation for anomalies in model behavior
"""

from __future__ import annotations

import datetime
import json
import logging
import os
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, average_precision_score
)
import torch
from torch.utils.tensorboard import SummaryWriter


class MetricsTracker:
    """
    Track model performance metrics over time.
    
    This class maintains a history of model performance metrics
    and provides utilities for visualization and alerting.
    """
    
    def __init__(
        self,
        log_dir: str,
        experiment_name: str,
        alert_thresholds: Optional[Dict[str, float]] = None,
    ):
        """
        Initialize the tracker.
        
        Args:
            log_dir: Directory to store logs and metrics
            experiment_name: Name of the experiment
            alert_thresholds: Dictionary of metric names to alert thresholds
        """
        self.log_dir = os.path.join(log_dir, experiment_name)
        os.makedirs(self.log_dir, exist_ok=True)
        
        self.alert_thresholds = alert_thresholds or {
            "accuracy": 0.9,
            "precision": 0.9,
            "recall": 0.9,
            "f1": 0.9,
            "roc_auc": 0.9,
            "pr_auc": 0.9,
            "false_positive_rate": 0.01,
        }
        
        # Initialize history
        self.history = {
            "timestamp": [],
            "accuracy": [],
            "precision": [],
            "recall": [],
            "f1": [],
            "roc_auc": [],
            "pr_auc": [],
            "false_positive_rate": [],
            "true_positive_rate": [],
            "true_negative_rate": [],
            "false_negative_rate": [],
        }
        
        # Batch history for storing per-batch metrics
        self.batch_metrics = []
        
        # TensorBoard writer
        self.writer = SummaryWriter(log_dir=self.log_dir)
        
        # Alert history
        self.alerts = []
        
        # Load existing history if available
        self._load_history()
        
    def _load_history(self) -> None:
        """Load existing metrics history if available."""
        history_path = os.path.join(self.log_dir, "metrics_history.json")
        if os.path.exists(history_path):
            try:
                with open(history_path, "r") as f:
                    self.history = json.load(f)
                print(f"Loaded metrics history with {len(self.history['timestamp'])} entries")
            except Exception as e:
                print(f"Error loading metrics history: {str(e)}")
                
    def _save_history(self) -> None:
        """Save metrics history to disk."""
        history_path = os.path.join(self.log_dir, "metrics_history.json")
        with open(history_path, "w") as f:
            json.dump(self.history, f)
    
    def update_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_score: np.ndarray,
        timestamp: Optional[datetime.datetime] = None,
    ) -> Dict[str, float]:
        """
        Update metrics with new predictions.
        
        Args:
            y_true: Ground truth labels (0/1)
            y_pred: Predicted labels (0/1)
            y_score: Predicted scores/probabilities
            timestamp: Optional timestamp (defaults to now)
            
        Returns:
            Dictionary of computed metrics
        """
        timestamp = timestamp or datetime.datetime.now()
        
        # Compute metrics
        metrics = self._compute_metrics(y_true, y_pred, y_score)
        
        # Update history
        self.history["timestamp"].append(timestamp.isoformat())
        for metric_name, metric_value in metrics.items():
            if metric_name in self.history:
                self.history[metric_name].append(metric_value)
        
        # Check for alerts
        alerts = self._check_alerts(metrics)
        if alerts:
            self.alerts.extend(alerts)
            
        # Log to TensorBoard
        global_step = len(self.history["timestamp"])
        for metric_name, metric_value in metrics.items():
            self.writer.add_scalar(f"metrics/{metric_name}", metric_value, global_step)
        
        # Save history
        self._save_history()
        
        return metrics
    
    def _compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_score: np.ndarray,
    ) -> Dict[str, float]:
        """
        Compute performance metrics.
        
        Args:
            y_true: Ground truth labels (0/1)
            y_pred: Predicted labels (0/1)
            y_score: Predicted scores/probabilities
            
        Returns:
            Dictionary of metrics
        """
        # Basic classification metrics
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        }
        
        # ROC AUC and PR AUC (if we have both classes)
        if len(np.unique(y_true)) > 1:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
            metrics["pr_auc"] = float(average_precision_score(y_true, y_score))
        else:
            metrics["roc_auc"] = 0.0
            metrics["pr_auc"] = 0.0
        
        # Confusion matrix metrics
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        
        # Avoid division by zero
        metrics["false_positive_rate"] = float(fp / max(fp + tn, 1))
        metrics["true_positive_rate"] = float(tp / max(tp + fn, 1))
        metrics["true_negative_rate"] = float(tn / max(tn + fp, 1))
        metrics["false_negative_rate"] = float(fn / max(fn + tp, 1))
        
        return metrics
    
    def _check_alerts(self, metrics: Dict[str, float]) -> List[Dict[str, str]]:
        """
        Check for alert conditions.
        
        Args:
            metrics: Dictionary of metric values
            
        Returns:
            List of alert dictionaries
        """
        alerts = []
        
        for metric_name, threshold in self.alert_thresholds.items():
            if metric_name not in metrics:
                continue
                
            metric_value = metrics[metric_name]
            
            # Check if metric is below threshold (for most metrics) or above (for error rates)
            if metric_name in ["false_positive_rate", "false_negative_rate"]:
                if metric_value > threshold:
                    alerts.append({
                        "timestamp": datetime.datetime.now().isoformat(),
                        "metric": metric_name,
                        "value": metric_value,
                        "threshold": threshold,
                        "message": f"{metric_name} exceeded threshold: {metric_value:.4f} > {threshold:.4f}"
                    })
            else:
                if metric_value < threshold:
                    alerts.append({
                        "timestamp": datetime.datetime.now().isoformat(),
                        "metric": metric_name,
                        "value": metric_value,
                        "threshold": threshold,
                        "message": f"{metric_name} below threshold: {metric_value:.4f} < {threshold:.4f}"
                    })
        
        return alerts
    
    def plot_metrics_over_time(
        self,
        metrics: Optional[List[str]] = None,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot metrics over time.
        
        Args:
            metrics: List of metrics to plot (defaults to all)
            save_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        metrics = metrics or ["accuracy", "precision", "recall", "f1"]
        
        # Convert timestamps to datetime objects
        timestamps = [datetime.datetime.fromisoformat(ts) for ts in self.history["timestamp"]]
        
        plt.figure(figsize=(12, 6))
        for metric in metrics:
            if metric in self.history and len(self.history[metric]) > 0:
                plt.plot(timestamps, self.history[metric], label=metric)
        
        plt.xlabel("Time")
        plt.ylabel("Metric Value")
        plt.title("Model Metrics Over Time")
        plt.legend()
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, bbox_inches="tight", dpi=300)
            
        return plt.gcf()
    
    def generate_metrics_report(self) -> Dict[str, Dict[str, float]]:
        """
        Generate a summary report of metrics.
        
        Returns:
            Dictionary with current, max, min, and average metrics
        """
        report = {}
        
        for metric_name in self.history:
            if metric_name == "timestamp":
                continue
                
            values = self.history[metric_name]
            if not values:
                continue
                
            report[metric_name] = {
                "current": values[-1],
                "max": max(values),
                "min": min(values),
                "avg": sum(values) / len(values),
                "trend": "stable"
            }
            
            # Calculate trend (improving, degrading, stable)
            if len(values) >= 3:
                recent = values[-3:]
                if metric_name in ["false_positive_rate", "false_negative_rate"]:
                    # For these metrics, lower is better
                    if recent[2] < recent[0]:
                        report[metric_name]["trend"] = "improving"
                    elif recent[2] > recent[0]:
                        report[metric_name]["trend"] = "degrading"
                else:
                    # For other metrics, higher is better
                    if recent[2] > recent[0]:
                        report[metric_name]["trend"] = "improving"
                    elif recent[2] < recent[0]:
                        report[metric_name]["trend"] = "degrading"
        
        return report


class DistributionMonitor:
    """
    Monitor data and prediction distributions over time.
    
    This class tracks feature distributions and prediction distributions
    to detect concept drift and model behavior changes.
    """
    
    def __init__(
        self,
        feature_names: List[str],
        log_dir: str,
        experiment_name: str,
        drift_threshold: float = 0.1,
    ):
        """
        Initialize the monitor.
        
        Args:
            feature_names: Names of input features
            log_dir: Directory to store logs
            experiment_name: Name of the experiment
            drift_threshold: KL divergence threshold for drift detection
        """
        self.feature_names = feature_names
        self.log_dir = os.path.join(log_dir, experiment_name, "drift")
        os.makedirs(self.log_dir, exist_ok=True)
        
        self.drift_threshold = drift_threshold
        
        # Reference distributions
        self.reference_feature_histograms = {}
        self.reference_prediction_histogram = None
        
        # Distribution history
        self.distribution_history = {
            "timestamp": [],
            "feature_drift_scores": [],
            "prediction_drift_score": [],
        }
        
        # TensorBoard writer
        self.writer = SummaryWriter(log_dir=self.log_dir)
        
        # Load reference distributions if available
        self._load_reference_distributions()
    
    def _load_reference_distributions(self) -> None:
        """Load reference distributions if available."""
        reference_path = os.path.join(self.log_dir, "reference_distributions.npz")
        if os.path.exists(reference_path):
            try:
                data = np.load(reference_path, allow_pickle=True)
                self.reference_feature_histograms = data["feature_histograms"].item()
                self.reference_prediction_histogram = data["prediction_histogram"]
                print("Loaded reference distributions")
            except Exception as e:
                print(f"Error loading reference distributions: {str(e)}")
                
    def _save_reference_distributions(self) -> None:
        """Save reference distributions to disk."""
        reference_path = os.path.join(self.log_dir, "reference_distributions.npz")
        np.savez(
            reference_path,
            feature_histograms=self.reference_feature_histograms,
            prediction_histogram=self.reference_prediction_histogram,
        )
    
    def set_reference_distributions(
        self,
        features: np.ndarray,
        predictions: np.ndarray,
    ) -> None:
        """
        Set reference distributions for drift detection.
        
        Args:
            features: Feature values as numpy array
            predictions: Model predictions/probabilities
        """
        # Compute feature histograms
        for i, feature_name in enumerate(self.feature_names):
            if i >= features.shape[1]:
                continue
                
            feature_values = features[:, i]
            hist, bins = np.histogram(feature_values, bins=20, density=True)
            self.reference_feature_histograms[feature_name] = (hist, bins)
        
        # Compute prediction histogram
        self.reference_prediction_histogram = np.histogram(predictions, bins=20, density=True)
        
        # Save reference distributions
        self._save_reference_distributions()
    
    def compute_drift(
        self,
        features: np.ndarray,
        predictions: np.ndarray,
        timestamp: Optional[datetime.datetime] = None,
    ) -> Dict[str, float]:
        """
        Compute drift metrics for features and predictions.
        
        Args:
            features: Current feature values
            predictions: Current model predictions
            timestamp: Optional timestamp
            
        Returns:
            Dictionary of drift scores
        """
        timestamp = timestamp or datetime.datetime.now()
        
        # Check if reference distributions are set
        if not self.reference_feature_histograms or self.reference_prediction_histogram is None:
            print("Reference distributions not set. Call set_reference_distributions first.")
            return {}
        
        # Compute feature drift
        feature_drift_scores = {}
        for i, feature_name in enumerate(self.feature_names):
            if i >= features.shape[1] or feature_name not in self.reference_feature_histograms:
                continue
                
            # Compute current histogram
            feature_values = features[:, i]
            ref_hist, ref_bins = self.reference_feature_histograms[feature_name]
            curr_hist, _ = np.histogram(feature_values, bins=ref_bins, density=True)
            
            # Compute KL divergence
            drift_score = self._kl_divergence(ref_hist, curr_hist)
            feature_drift_scores[feature_name] = drift_score
        
        # Compute prediction drift
        ref_hist, ref_bins = self.reference_prediction_histogram
        curr_hist, _ = np.histogram(predictions, bins=ref_bins, density=True)
        prediction_drift_score = self._kl_divergence(ref_hist, curr_hist)
        
        # Update history
        self.distribution_history["timestamp"].append(timestamp.isoformat())
        self.distribution_history["feature_drift_scores"].append(feature_drift_scores)
        self.distribution_history["prediction_drift_score"].append(prediction_drift_score)
        
        # Log to TensorBoard
        global_step = len(self.distribution_history["timestamp"])
        for feature_name, drift_score in feature_drift_scores.items():
            self.writer.add_scalar(f"drift/feature/{feature_name}", drift_score, global_step)
        self.writer.add_scalar("drift/prediction", prediction_drift_score, global_step)
        
        # Check for significant drift
        drift_detected = prediction_drift_score > self.drift_threshold
        if drift_detected:
            print(f"WARNING: Significant prediction drift detected! Score: {prediction_drift_score:.4f}")
            
            # Find features with highest drift
            top_drifting_features = sorted(
                feature_drift_scores.items(),
                key=lambda x: x[1],
                reverse=True,
            )[:5]
            
            print("Top drifting features:")
            for feature_name, drift_score in top_drifting_features:
                print(f"  {feature_name}: {drift_score:.4f}")
        
        return {
            "prediction_drift": prediction_drift_score,
            "feature_drift": feature_drift_scores,
            "drift_detected": drift_detected,
        }
    
    def _kl_divergence(self, p: np.ndarray, q: np.ndarray, epsilon: float = 1e-10) -> float:
        """
        Compute KL divergence between two distributions.
        
        Args:
            p: First distribution
            q: Second distribution
            epsilon: Small value to avoid division by zero
            
        Returns:
            KL divergence
        """
        # Add small epsilon to avoid zeros
        p = p + epsilon
        q = q + epsilon
        
        # Normalize
        p = p / p.sum()
        q = q / q.sum()
        
        # Compute KL divergence
        kl = np.sum(p * np.log(p / q))
        
        return float(kl)
    
    def plot_drift_over_time(
        self,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot drift metrics over time.
        
        Args:
            save_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure
        """
        timestamps = [datetime.datetime.fromisoformat(ts) for ts in self.distribution_history["timestamp"]]
        prediction_drift = self.distribution_history["prediction_drift_score"]
        
        plt.figure(figsize=(12, 8))
        
        # Plot prediction drift
        plt.subplot(2, 1, 1)
        plt.plot(timestamps, prediction_drift, label="Prediction Drift", color="red")
        plt.axhline(y=self.drift_threshold, color="k", linestyle="--", label="Threshold")
        plt.xlabel("Time")
        plt.ylabel("KL Divergence")
        plt.title("Prediction Distribution Drift")
        plt.legend()
        plt.grid(True)
        
        # Plot feature drift for top 5 features
        plt.subplot(2, 1, 2)
        
        # Aggregate feature drift across time
        feature_drift_agg = {}
        for feature_drift in self.distribution_history["feature_drift_scores"]:
            for feature_name, drift_score in feature_drift.items():
                if feature_name not in feature_drift_agg:
                    feature_drift_agg[feature_name] = []
                feature_drift_agg[feature_name].append(drift_score)
        
        # Calculate average drift per feature
        avg_drift = {
            f: sum(scores) / len(scores)
            for f, scores in feature_drift_agg.items()
            if scores
        }
        
        # Plot top 5 features
        top_features = sorted(avg_drift.items(), key=lambda x: x[1], reverse=True)[:5]
        for feature_name, _ in top_features:
            drift_scores = feature_drift_agg[feature_name]
            # Pad with zeros if needed
            if len(drift_scores) < len(timestamps):
                drift_scores = drift_scores + [0] * (len(timestamps) - len(drift_scores))
            plt.plot(timestamps, drift_scores[:len(timestamps)], label=feature_name)
        
        plt.xlabel("Time")
        plt.ylabel("KL Divergence")
        plt.title("Feature Distribution Drift (Top 5 Features)")
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, bbox_inches="tight", dpi=300)
            
        return plt.gcf()
