"""
Real-time Monitoring Dashboard for SSL-WSC.
Tracks model performance, accuracy drift, and label quality over time.
"""
import logging
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
from pathlib import Path
import json
import numpy as np
import pandas as pd
from collections import defaultdict

from ssl_wsc.config import ProjectConfig

logger = logging.getLogger(__name__)


class MonitoringDashboard:
    """Real-time monitoring dashboard for SSL-WSC model performance."""

    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg
        self.monitoring_dir = Path(cfg.ARTIFACTS_DIR) / "monitoring"
        self.monitoring_dir.mkdir(exist_ok=True)

        # Monitoring data storage
        self.performance_history = []
        self.drift_history = []
        self.label_quality_history = []

        # Thresholds for alerts
        self.accuracy_drift_threshold = 0.05  # 5% drop triggers alert
        self.label_quality_threshold = 0.8   # Below 80% quality triggers alert

        logger.info("Monitoring Dashboard initialized")

    def log_prediction(self, prediction_data: Dict[str, Any]):
        """
        Log a prediction for monitoring.

        Args:
            prediction_data: Dictionary containing prediction details
        """
        timestamp = datetime.now()

        log_entry = {
            'timestamp': timestamp.isoformat(),
            'prediction': prediction_data.get('prediction'),
            'confidence': prediction_data.get('confidence', 0),
            'true_label': prediction_data.get('true_label'),  # If available
            'model_version': prediction_data.get('model_version', 'unknown'),
            'input_features': prediction_data.get('input_features', {}),
            'prediction_time': prediction_data.get('prediction_time', 0)
        }

        # Save to file
        self._save_log_entry(log_entry)

        # Check for alerts
        alerts = self._check_alerts(log_entry)
        if alerts:
            self._trigger_alerts(alerts)

    def log_batch_performance(self, metrics: Dict[str, float], model_version: str = "latest"):
        """
        Log batch performance metrics.

        Args:
            metrics: Dictionary of performance metrics
            model_version: Version identifier for the model
        """
        timestamp = datetime.now()

        performance_entry = {
            'timestamp': timestamp.isoformat(),
            'model_version': model_version,
            'accuracy': metrics.get('accuracy', 0),
            'macro_f1': metrics.get('macro_f1', 0),
            'weighted_f1': metrics.get('weighted_f1', 0),
            'precision': metrics.get('precision', 0),
            'recall': metrics.get('recall', 0),
            'dataset_size': metrics.get('dataset_size', 0),
            'labeled_ratio': metrics.get('labeled_ratio', 0)
        }

        self.performance_history.append(performance_entry)
        self._save_performance_history()

        # Check for accuracy drift
        drift = self._calculate_accuracy_drift()
        if drift:
            self.drift_history.append({
                'timestamp': timestamp.isoformat(),
                'drift_score': drift,
                'baseline_accuracy': self._get_baseline_accuracy(),
                'current_accuracy': metrics.get('accuracy', 0)
            })

    def log_label_quality(self, quality_metrics: Dict[str, float]):
        """
        Log label quality assessment.

        Args:
            quality_metrics: Dictionary of label quality metrics
        """
        timestamp = datetime.now()

        quality_entry = {
            'timestamp': timestamp.isoformat(),
            'consistency_score': quality_metrics.get('consistency_score', 0),
            'agreement_rate': quality_metrics.get('agreement_rate', 0),
            'confidence_distribution': quality_metrics.get('confidence_distribution', {}),
            'label_entropy': quality_metrics.get('label_entropy', 0),
            'total_labels': quality_metrics.get('total_labels', 0)
        }

        self.label_quality_history.append(quality_entry)
        self._save_label_quality_history()

    def get_dashboard_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive dashboard summary.

        Returns:
            Dictionary containing dashboard metrics and alerts
        """
        return {
            'performance_summary': self._get_performance_summary(),
            'drift_analysis': self._get_drift_analysis(),
            'label_quality_summary': self._get_label_quality_summary(),
            'active_alerts': self._get_active_alerts(),
            'recommendations': self._get_monitoring_recommendations()
        }

    def _calculate_accuracy_drift(self) -> Optional[float]:
        """Calculate accuracy drift from baseline."""
        if len(self.performance_history) < 2:
            return None

        # Get recent performance (last 10 entries)
        recent_entries = self.performance_history[-10:]
        current_accuracy = np.mean([entry['accuracy'] for entry in recent_entries])

        # Get baseline (first 10 entries or all if less)
        baseline_entries = self.performance_history[:min(10, len(self.performance_history))]
        baseline_accuracy = np.mean([entry['accuracy'] for entry in baseline_entries])

        drift = baseline_accuracy - current_accuracy
        return drift if abs(drift) > self.accuracy_drift_threshold else None

    def _get_baseline_accuracy(self) -> float:
        """Get baseline accuracy for comparison."""
        if not self.performance_history:
            return 0.0

        baseline_entries = self.performance_history[:min(10, len(self.performance_history))]
        return np.mean([entry['accuracy'] for entry in baseline_entries])

    def _check_alerts(self, log_entry: Dict[str, Any]) -> List[str]:
        """Check for monitoring alerts."""
        alerts = []

        # Low confidence alert
        if log_entry.get('confidence', 1.0) < 0.3:
            alerts.append(f"Low confidence prediction: {log_entry.get('confidence', 0):.3f}")

        # Slow prediction alert
        if log_entry.get('prediction_time', 0) > 1.0:  # More than 1 second
            alerts.append(f"Slow prediction time: {log_entry.get('prediction_time', 0):.2f}s")

        return alerts

    def _trigger_alerts(self, alerts: List[str]):
        """Trigger monitoring alerts."""
        for alert in alerts:
            logger.warning(f"MONITORING ALERT: {alert}")
            # In production, this could send emails, Slack notifications, etc.

    def _get_performance_summary(self) -> Dict[str, Any]:
        """Get performance summary statistics."""
        if not self.performance_history:
            return {'status': 'no_data'}

        recent_entries = self.performance_history[-10:]  # Last 10 measurements

        return {
            'current_accuracy': np.mean([e['accuracy'] for e in recent_entries]),
            'accuracy_trend': self._calculate_trend([e['accuracy'] for e in recent_entries]),
            'avg_macro_f1': np.mean([e['macro_f1'] for e in recent_entries]),
            'avg_weighted_f1': np.mean([e['weighted_f1'] for e in recent_entries]),
            'total_measurements': len(self.performance_history),
            'latest_model_version': recent_entries[-1].get('model_version', 'unknown')
        }

    def _get_drift_analysis(self) -> Dict[str, Any]:
        """Get accuracy drift analysis."""
        if not self.drift_history:
            return {'status': 'no_drift_detected'}

        recent_drift = self.drift_history[-1] if self.drift_history else None

        return {
            'drift_score': recent_drift.get('drift_score', 0) if recent_drift else 0,
            'drift_direction': 'degrading' if recent_drift and recent_drift.get('drift_score', 0) > 0 else 'improving',
            'drift_magnitude': abs(recent_drift.get('drift_score', 0)) if recent_drift else 0,
            'baseline_accuracy': recent_drift.get('baseline_accuracy', 0) if recent_drift else 0,
            'current_accuracy': recent_drift.get('current_accuracy', 0) if recent_drift else 0
        }

    def _get_label_quality_summary(self) -> Dict[str, Any]:
        """Get label quality summary."""
        if not self.label_quality_history:
            return {'status': 'no_quality_data'}

        recent_quality = self.label_quality_history[-1] if self.label_quality_history else {}

        return {
            'consistency_score': recent_quality.get('consistency_score', 0),
            'agreement_rate': recent_quality.get('agreement_rate', 0),
            'label_entropy': recent_quality.get('label_entropy', 0),
            'quality_status': 'good' if recent_quality.get('consistency_score', 0) > self.label_quality_threshold else 'needs_attention'
        }

    def _get_active_alerts(self) -> List[str]:
        """Get list of active monitoring alerts."""
        alerts = []

        # Check performance alerts
        perf_summary = self._get_performance_summary()
        if perf_summary.get('current_accuracy', 1.0) < 0.7:
            alerts.append("Low model accuracy detected")

        # Check drift alerts
        drift_analysis = self._get_drift_analysis()
        if drift_analysis.get('drift_magnitude', 0) > self.accuracy_drift_threshold:
            alerts.append(f"Accuracy drift detected: {drift_analysis.get('drift_magnitude', 0):.3f}")

        # Check label quality alerts
        quality_summary = self._get_label_quality_summary()
        if quality_summary.get('quality_status') == 'needs_attention':
            alerts.append("Label quality issues detected")

        return alerts

    def _get_monitoring_recommendations(self) -> List[str]:
        """Get monitoring recommendations."""
        recommendations = []

        # Performance recommendations
        perf_summary = self._get_performance_summary()
        if perf_summary.get('accuracy_trend') == 'decreasing':
            recommendations.append("Consider retraining model - accuracy is trending downward")

        # Drift recommendations
        drift_analysis = self._get_drift_analysis()
        if drift_analysis.get('drift_magnitude', 0) > self.accuracy_drift_threshold:
            recommendations.append("Investigate data distribution changes - accuracy drift detected")

        # Label quality recommendations
        quality_summary = self._get_label_quality_summary()
        if quality_summary.get('quality_status') == 'needs_attention':
            recommendations.append("Review labeling process - label quality needs improvement")

        if not recommendations:
            recommendations.append("Model performance is stable - continue monitoring")

        return recommendations

    def _calculate_trend(self, values: List[float]) -> str:
        """Calculate trend direction from values."""
        if len(values) < 3:
            return 'insufficient_data'

        # Simple linear trend
        x = np.arange(len(values))
        slope = np.polyfit(x, values, 1)[0]

        if slope > 0.001:
            return 'increasing'
        elif slope < -0.001:
            return 'decreasing'
        else:
            return 'stable'

    def _save_log_entry(self, entry: Dict[str, Any]):
        """Save prediction log entry to file."""
        log_file = self.monitoring_dir / "prediction_logs.jsonl"
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry) + '\n')

    def _save_performance_history(self):
        """Save performance history to file."""
        perf_file = self.monitoring_dir / "performance_history.json"
        with open(perf_file, 'w', encoding='utf-8') as f:
            json.dump(self.performance_history, f, indent=2)

    def _save_label_quality_history(self):
        """Save label quality history to file."""
        quality_file = self.monitoring_dir / "label_quality_history.json"
        with open(quality_file, 'w', encoding='utf-8') as f:
            json.dump(self.label_quality_history, f, indent=2)


def create_monitoring_demo(cfg: ProjectConfig) -> Dict[str, Any]:
    """
    Create demo for monitoring dashboard.

    Args:
        cfg: Project configuration

    Returns:
        Status of monitoring setup
    """
    logger.info("Creating monitoring dashboard demo...")

    dashboard = MonitoringDashboard(cfg)

    # Simulate some monitoring data
    demo_metrics = {
        'accuracy': 0.85,
        'macro_f1': 0.82,
        'weighted_f1': 0.84,
        'precision': 0.86,
        'recall': 0.83,
        'dataset_size': 1000,
        'labeled_ratio': 0.2
    }

    dashboard.log_batch_performance(demo_metrics)

    demo_quality = {
        'consistency_score': 0.88,
        'agreement_rate': 0.85,
        'confidence_distribution': {'high': 0.6, 'medium': 0.3, 'low': 0.1},
        'label_entropy': 1.2,
        'total_labels': 200
    }

    dashboard.log_label_quality(demo_quality)

    summary = dashboard.get_dashboard_summary()

    return {
        'status': 'monitoring_active',
        'dashboard_summary': summary,
        'features': [
            'Real-time performance tracking',
            'Accuracy drift detection',
            'Label quality monitoring',
            'Automated alerts',
            'Performance recommendations'
        ],
        'description': 'Monitoring dashboard is active and tracking model performance metrics.'
    }
