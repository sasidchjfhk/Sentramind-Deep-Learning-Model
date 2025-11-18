"""HTML report generation for IDS evaluation results.

This module turns the nested results produced by ComprehensiveEvaluator into a
single HTML report suitable for analyst / stakeholder review.
"""

from __future__ import annotations

from datetime import datetime
from typing import Dict

import numpy as np


class EvaluationReportGenerator:
    """Generate a compact but informative HTML evaluation report."""

    def __init__(self) -> None:
        pass

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def generate(self, results: Dict, output_path: str) -> None:
        html = self._build_html(results)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html)

    # ------------------------------------------------------------------
    # HTML helpers
    # ------------------------------------------------------------------
    def _build_html(self, results: Dict) -> str:
        standard = results.get("standard", {})
        cross = results.get("cross_dataset", {})
        zero_day = results.get("zero_day", {})
        adv = results.get("adversarial", {})
        temporal = results.get("temporal", {})

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>IDS Model Evaluation Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; }}
    h1, h2, h3 {{ color: #333; }}
    table {{ border-collapse: collapse; width: 100%; margin-bottom: 16px; }}
    th, td {{ border: 1px solid #ddd; padding: 6px 8px; text-align: left; }}
    th {{ background-color: #f5f5f5; }}
    tr:nth-child(even) {{ background-color: #fafafa; }}
    .good {{ color: #1a7f37; }}
    .warn {{ color: #b26b00; }}
    .bad {{ color: #b3261e; }}
    .metric-card {{ display: inline-block; border: 1px solid #ddd; border-radius: 4px; padding: 10px; margin: 6px; min-width: 180px; background: #fafafa; }}
    .metric-title {{ font-size: 14px; color: #555; }}
    .metric-value {{ font-size: 22px; font-weight: bold; }}
  </style>
</head>
<body>
  <h1>Network IDS Evaluation Report</h1>
  <p>Generated: {now_str}</p>

  {self._section_overview(standard, cross, zero_day, adv, temporal)}
  {self._section_standard(standard)}
  {self._section_cross_dataset(cross)}
  {self._section_zero_day(zero_day)}
  {self._section_adversarial(adv)}
  {self._section_temporal(temporal)}

</body>
</html>
"""

    # ------------------------------------------------------------------
    # Sections
    # ------------------------------------------------------------------
    def _section_overview(self, standard, cross, zero_day, adv, temporal) -> str:
        metrics = standard.get("metrics", {})
        acc = metrics.get("multiclass_accuracy", 0.0)
        f1_w = metrics.get("multiclass_f1_weighted", 0.0)
        fpr = metrics.get("binary_fpr", 0.0)

        cross_values = [m["f1_weighted"] for m in cross.values()] if cross else []
        avg_cross = float(np.mean(cross_values)) if cross_values else 0.0

        zero_values = [m["detection_rate"] for m in zero_day.values()] if zero_day else []
        avg_zero = float(np.mean(zero_values)) if zero_values else 0.0

        adv_pert = adv.get("perturbation", {})
        adv_scores = [m["f1_weighted"] for m in adv_pert.values()] if adv_pert else []
        adv_score = float(np.mean(adv_scores)) if adv_scores else 0.0

        trend = temporal.get("degradation_trend", 0.0) if temporal else 0.0
        stable = temporal.get("stable", True) if temporal else True

        overall_grade = self._overall_grade(acc, f1_w, avg_cross, avg_zero, adv_score, stable)

        return f"""
  <h2>Executive Summary</h2>
  <div>
    <div class="metric-card">
      <div class="metric-title">Test Accuracy</div>
      <div class="metric-value">{acc:.3f}</div>
    </div>
    <div class="metric-card">
      <div class="metric-title">F1 (Weighted)</div>
      <div class="metric-value">{f1_w:.3f}</div>
    </div>
    <div class="metric-card">
      <div class="metric-title">False Positive Rate</div>
      <div class="metric-value">{fpr:.3f}</div>
    </div>
    <div class="metric-card">
      <div class="metric-title">Cross-Dataset F1 (avg)</div>
      <div class="metric-value">{avg_cross:.3f}</div>
    </div>
    <div class="metric-card">
      <div class="metric-title">Zero-Day Detection (avg)</div>
      <div class="metric-value">{avg_zero:.3f}</div>
    </div>
    <div class="metric-card">
      <div class="metric-title">Adversarial Robustness (avg F1)</div>
      <div class="metric-value">{adv_score:.3f}</div>
    </div>
    <div class="metric-card">
      <div class="metric-title">Temporal Trend (F1 / window)</div>
      <div class="metric-value">{trend:+.4f}</div>
    </div>
    <div class="metric-card">
      <div class="metric-title">Overall Grade</div>
      <div class="metric-value">{overall_grade}</div>
    </div>
  </div>
"""

    def _section_standard(self, standard: Dict) -> str:
        if not standard:
            return "<h2>Standard Evaluation</h2><p>No data.</p>"

        metrics = standard.get("metrics", {})
        cm = standard.get("confusion_matrix")
        classes = standard.get("classes", [])
        per_class = standard.get("per_class", {})
        roc_auc_ovr = standard.get("roc_auc_ovr")

        rows = ""
        for metric, thresh in [
            ("multiclass_accuracy", 0.95),
            ("multiclass_f1_weighted", 0.90),
            ("multiclass_f1_macro", 0.85),
            ("binary_fpr", 0.05),
            ("binary_fnr", 0.05),
        ]:
            if metric not in metrics:
                continue
            v = metrics[metric]
            rows += f"<tr><td>{metric}</td><td>{v:.4f}</td><td>{self._status_tag(v, thresh, invert=('fpr' in metric or 'fnr' in metric))}</td></tr>"

        # Per-class table
        per_rows = ""
        for cls, m in per_class.items():
            per_rows += (
                f"<tr><td>{cls}</td><td>{m['precision']:.3f}</td>"
                f"<td>{m['recall']:.3f}</td><td>{m['f1']:.3f}</td><td>{m['support']}</td></tr>"
            )

        # Confusion matrix as HTML table
        cm_html = "<p>No confusion matrix.</p>"
        if cm is not None and classes:
            header = "".join(f"<th>{c}</th>" for c in classes)
            body_rows = ""
            for i, row in enumerate(cm):
                cells = "".join(f"<td>{int(v)}</td>" for v in row)
                body_rows += f"<tr><th>{classes[i]}</th>{cells}</tr>"
            cm_html = f"<table><tr><th></th>{header}</tr>{body_rows}</table>"

        roc_html = f"<p>ROC AUC (OVR): {roc_auc_ovr:.4f}</p>" if roc_auc_ovr is not None else ""

        return f"""
  <h2>1. Standard Evaluation</h2>
  <h3>Global Metrics</h3>
  <table>
    <tr><th>Metric</th><th>Value</th><th>Status</th></tr>
    {rows}
  </table>
  {roc_html}

  <h3>Per-Class Metrics</h3>
  <table>
    <tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr>
    {per_rows}
  </table>

  <h3>Confusion Matrix</h3>
  {cm_html}
"""

    def _section_cross_dataset(self, cross: Dict[str, Dict]) -> str:
        if not cross:
            return "<h2>2. Cross-Dataset Evaluation</h2><p>No cross-dataset configuration.</p>"

        rows = ""
        for name, m in cross.items():
            rows += (
                f"<tr><td>{name}</td><td>{m['accuracy']:.3f}</td>"
                f"<td>{m['f1_weighted']:.3f}</td><td>{m['degradation']:+.3f}</td>"
                f"<td>{self._status_tag(m['f1_weighted'], 0.75)}</td></tr>"
            )

        return f"""
  <h2>2. Cross-Dataset Evaluation</h2>
  <p>Measures generalization to datasets from different environments.</p>
  <table>
    <tr><th>Dataset</th><th>Accuracy</th><th>F1 (weighted)</th><th>ΔF1 vs Standard</th><th>Status</th></tr>
    {rows}
  </table>
"""

    def _section_zero_day(self, zero_day: Dict[str, Dict]) -> str:
        if not zero_day:
            return "<h2>3. Zero-Day Style Analysis</h2><p>No data.</p>"

        rows = ""
        for attack, m in zero_day.items():
            rows += (
                f"<tr><td>{attack}</td><td>{m['detection_rate']:.3f}</td>"
                f"<td>{m['avg_binary_confidence']:.3f}</td><td>{m['most_confused_with']}</td>"
                f"<td>{self._status_tag(m['detection_rate'], 0.7)}</td></tr>"
            )

        return f"""
  <h2>3. Zero-Day Style Analysis</h2>
  <p>How confidently the model flags different attack types as "attack" even
  without explicit zero-day training simulation.</p>
  <table>
    <tr><th>Attack Class</th><th>Detection Rate</th><th>Avg Binary Confidence</th><th>Most Confused With</th><th>Status</th></tr>
    {rows}
  </table>
"""

    def _section_adversarial(self, adv: Dict) -> str:
        if not adv:
            return "<h2>4. Adversarial Robustness</h2><p>No data.</p>"

        pert = adv.get("perturbation", {})
        rows = ""
        for eps_key, m in pert.items():
            rows += (
                f"<tr><td>{eps_key}</td><td>{m['f1_weighted']:.3f}</td>"
                f"<td>{m['degradation']:+.3f}</td><td>{m['evasion_rate']:.3f}</td></tr>"
            )

        return f"""
  <h2>4. Adversarial Robustness (Feature Perturbation)</h2>
  <table>
    <tr><th>Epsilon</th><th>F1 (weighted)</th><th>ΔF1 vs Clean</th><th>Evasion Rate</th></tr>
    {rows}
  </table>
"""

    def _section_temporal(self, temporal: Dict) -> str:
        if not temporal:
            return "<h2>5. Temporal Stability</h2><p>No temporal information.</p>"

        weekly = temporal.get("weekly_results", [])
        trend = temporal.get("degradation_trend", 0.0)
        stable = temporal.get("stable", True)

        rows = ""
        for w in weekly:
            rows += (
                f"<tr><td>{w['week_index']}</td><td>{w['start']}</td><td>{w['end']}</td>"
                f"<td>{w['accuracy']:.3f}</td><td>{w['f1_weighted']:.3f}</td><td>{w['samples']}</td></tr>"
            )

        status = "good" if stable else "warn"
        msg = "Stable" if stable else "Degrading"

        return f"""
  <h2>5. Temporal Stability</h2>
  <p class="{status}">Trend: {trend:+.4f} per window ({msg}).</p>
  <table>
    <tr><th>Window</th><th>Start</th><th>End</th><th>Accuracy</th><th>F1 (weighted)</th><th>Samples</th></tr>
    {rows}
  </table>
"""

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------
    def _status_tag(self, value: float, threshold: float, invert: bool = False) -> str:
        if invert:
            if value <= threshold:
                cls, label = "good", "Good"
            elif value <= threshold * 1.5:
                cls, label = "warn", "Acceptable"
            else:
                cls, label = "bad", "Needs Improvement"
        else:
            if value >= threshold:
                cls, label = "good", "Good"
            elif value >= threshold * 0.9:
                cls, label = "warn", "Acceptable"
            else:
                cls, label = "bad", "Needs Improvement"
        return f"<span class='{cls}'>{label}</span>"

    def _overall_grade(
        self,
        acc: float,
        f1_w: float,
        avg_cross: float,
        avg_zero: float,
        adv_score: float,
        stable: bool,
    ) -> str:
        score = 0.0
        score += f1_w * 40
        score += avg_cross * 20
        score += avg_zero * 15
        score += adv_score * 15
        score += (1.0 if stable else 0.7) * 10

        if score >= 90:
            return "A"
        if score >= 80:
            return "B"
        if score >= 70:
            return "C"
        if score >= 60:
            return "D"
        return "F"
