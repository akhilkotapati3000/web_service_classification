"""
Advanced Experimental Framework for SSL-WSC (IEEE Required).
Implements labeled fraction experiments, ablation studies, and comprehensive evaluation.
"""
import logging
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

from ssl_wsc.config import ProjectConfig
from ssl_wsc.data_pipeline import make_ssl_split
from ssl_wsc.features import build_features
from ssl_wsc.ssl_models import (
    train_label_propagation,
    train_self_training,
    train_dual_teacher_self_training,
    train_gnn_graphsage,
    train_gnn_gat,
    train_gnn_gcn
)

logger = logging.getLogger(__name__)


class SSLExperimentRunner:
    """Runs comprehensive SSL experiments comparing different methods and labeled fractions."""

    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg
        self.results_dir = Path(cfg.ARTIFACTS_DIR) / "experiments"
        self.results_dir.mkdir(exist_ok=True)

        # Define labeled fractions for experiments
        self.labeled_fractions = [0.05, 0.10, 0.20, 0.30, 0.40]

        # Define SSL methods to compare
        self.ssl_methods = {
            'supervised': self._train_supervised_baseline,
            'label_propagation': self._train_label_propagation,
            'self_training': self._train_self_training,
            'dual_teacher': self._train_dual_teacher,
            'graphsage': self._train_graphsage,
            'gat': self._train_gat,
            'gcn': self._train_gcn
        }

        logger.info("SSL Experiment Runner initialized")

    def run_labeled_fraction_experiments(self, X_all: np.ndarray, y_all: np.ndarray,
                                       api_metadata: List[Dict[str, Any]],
                                       n_runs: int = 3) -> Dict[str, Any]:
        """
        Run experiments comparing SSL methods across different labeled data fractions.

        Args:
            X_all: All feature vectors
            y_all: All labels
            api_metadata: API metadata
            n_runs: Number of runs per fraction for statistical significance

        Returns:
            Comprehensive results dictionary
        """
        logger.info("Starting labeled fraction experiments...")

        results = {
            'labeled_fractions': self.labeled_fractions,
            'methods': list(self.ssl_methods.keys()),
            'runs': []
        }

        for run in range(n_runs):
            logger.info(f"Starting run {run + 1}/{n_runs}")

            run_results = {
                'run_id': run + 1,
                'fractions': {}
            }

            for fraction in self.labeled_fractions:
                logger.info(f"Testing fraction {fraction}")

                # Create SSL split with specific labeled fraction
                split = self._create_ssl_split_with_fraction(X_all, y_all, fraction)

                fraction_results = {
                    'fraction': fraction,
                    'methods': {}
                }

                # Train and evaluate each method
                for method_name, method_func in self.ssl_methods.items():
                    try:
                        logger.info(f"Training {method_name} on {fraction} labeled data")

                        # Train model
                        model = method_func(
                            X_all, split["y_ssl"], y_all,
                            split["test_idx"], self.cfg, None, split["train_idx"]
                        )

                        # Evaluate on test set
                        performance = self._evaluate_model(
                            model, X_all, y_all, split["test_idx"]
                        )

                        fraction_results['methods'][method_name] = {
                            'accuracy': performance['accuracy'],
                            'macro_f1': performance['macro_f1'],
                            'weighted_f1': performance['weighted_f1'],
                            'classification_report': performance['classification_report']
                        }

                        logger.info(f"{method_name}: Acc={performance['accuracy']:.4f}, "
                                  f"F1={performance['macro_f1']:.4f}")

                    except Exception as e:
                        logger.error(f"Failed to train {method_name}: {e}")
                        fraction_results['methods'][method_name] = {
                            'error': str(e)
                        }

                run_results['fractions'][fraction] = fraction_results

            results['runs'].append(run_results)

        # Save results
        self._save_experiment_results(results, "labeled_fraction_experiments.json")

        # Generate plots
        self._plot_labeled_fraction_results(results)

        return results

    def run_ablation_study(self, X_all: np.ndarray, y_all: np.ndarray,
                          api_metadata: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Run ablation study removing features one-by-one to measure contribution.

        Args:
            X_all: All feature vectors
            y_all: All labels
            api_metadata: API metadata

        Returns:
            Ablation study results
        """
        logger.info("Starting ablation study...")

        # Create baseline SSL split (20% labeled)
        split = self._create_ssl_split_with_fraction(X_all, y_all, 0.20)

        # Define feature ablation configurations
        ablation_configs = {
            'all_features': {},  # Baseline with all features
            'no_embeddings': {'exclude_embeddings': True},
            'no_schema': {'exclude_schema': True},
            'no_provider': {'exclude_provider': True},
            'embeddings_only': {'embeddings_only': True}
        }

        results = {
            'ablation_configs': ablation_configs,
            'results': {}
        }

        for config_name, config in ablation_configs.items():
            logger.info(f"Testing ablation: {config_name}")

            try:
                # Build features with ablation
                fp = build_features(api_metadata, self.cfg, **config)

                # Train self-training model (most representative SSL method)
                model = train_self_training(
                    fp.X_all, split["y_ssl"], y_all,
                    split["test_idx"], self.cfg, fp.label_encoder, split["train_idx"]
                )

                # Evaluate
                performance = self._evaluate_model(
                    model, fp.X_all, y_all, split["test_idx"]
                )

                results['results'][config_name] = {
                    'feature_dims': fp.X_all.shape[1],
                    'accuracy': performance['accuracy'],
                    'macro_f1': performance['macro_f1'],
                    'weighted_f1': performance['weighted_f1']
                }

                logger.info(f"{config_name}: Acc={performance['accuracy']:.4f}, "
                          f"Dims={fp.X_all.shape[1]}")

            except Exception as e:
                logger.error(f"Ablation {config_name} failed: {e}")
                results['results'][config_name] = {'error': str(e)}

        # Save results
        self._save_experiment_results(results, "ablation_study.json")

        # Generate ablation plot
        self._plot_ablation_results(results)

        return results

    def run_error_analysis(self, X_all: np.ndarray, y_all: np.ndarray,
                          api_metadata: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Perform error analysis including confusion matrices and error clustering.

        Args:
            X_all: All feature vectors
            y_all: All labels
            api_metadata: API metadata

        Returns:
            Error analysis results
        """
        logger.info("Starting error analysis...")

        # Create SSL split
        split = self._create_ssl_split_with_fraction(X_all, y_all, 0.20)

        # Train best performing model (dual teacher)
        model = train_dual_teacher_self_training(
            X_all, split["y_ssl"], y_all,
            split["test_idx"], self.cfg, None, split["train_idx"]
        )

        # Get predictions
        y_pred, _ = model.predict_agreement(X_all[split["test_idx"]], threshold=0.5)
        y_true = y_all[split["test_idx"]]

        # Filter out uncertain predictions for analysis
        valid_mask = y_pred != -1
        y_pred_valid = y_pred[valid_mask]
        y_true_valid = y_true[valid_mask]
        test_indices_valid = split["test_idx"][valid_mask]

        # Confusion matrix
        cm = confusion_matrix(y_true_valid, y_pred_valid)

        # Error analysis
        errors = []
        for i, (true, pred) in enumerate(zip(y_true_valid, y_pred_valid)):
            if true != pred:
                error_info = {
                    'index': int(test_indices_valid[i]),
                    'true_label': int(true),
                    'predicted_label': int(pred),
                    'api_info': api_metadata[test_indices_valid[i]]
                }
                errors.append(error_info)

        results = {
            'confusion_matrix': cm.tolist(),
            'classification_report': classification_report(y_true_valid, y_pred_valid, output_dict=True),
            'error_samples': errors[:20],  # Top 20 errors
            'error_rate': len(errors) / len(y_true_valid),
            'total_test_samples': len(y_true_valid),
            'total_errors': len(errors)
        }

        # Save results
        self._save_experiment_results(results, "error_analysis.json")

        # Generate confusion matrix plot
        self._plot_confusion_matrix(cm, "Dual Teacher Confusion Matrix")

        return results

    def _create_ssl_split_with_fraction(self, X_all: np.ndarray, y_all: np.ndarray,
                                       labeled_fraction: float) -> Dict[str, Any]:
        """Create SSL split with specific labeled fraction."""
        # Temporarily modify config for this experiment
        original_fraction = self.cfg.LABELED_FRACTION
        self.cfg.LABELED_FRACTION = labeled_fraction

        try:
            split = make_ssl_split(X_all, y_all, np.ones(len(y_all), dtype=bool), self.cfg)
        finally:
            # Restore original config
            self.cfg.LABELED_FRACTION = original_fraction

        return split

    def _evaluate_model(self, model, X_all: np.ndarray, y_all: np.ndarray,
                       test_idx: np.ndarray) -> Dict[str, Any]:
        """Evaluate a trained model on test set."""
        X_test = X_all[test_idx]
        y_true = y_all[test_idx]

        # Handle different model types
        if hasattr(model, 'predict_proba'):
            # Standard sklearn models
            y_pred = model.predict(X_test)
        elif hasattr(model, 'predict_agreement'):
            # Dual teacher model
            y_pred, _ = model.predict_agreement(X_test, threshold=0.5)
            # Filter out uncertain predictions
            valid_mask = y_pred != -1
            y_pred = y_pred[valid_mask]
            y_true = y_true[valid_mask]
        else:
            # Fallback
            y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average='macro')
        weighted_f1 = f1_score(y_true, y_pred, average='weighted')

        return {
            'accuracy': accuracy,
            'macro_f1': macro_f1,
            'weighted_f1': weighted_f1,
            'classification_report': classification_report(y_true, y_pred, output_dict=True)
        }

    # SSL method training functions
    def _train_supervised_baseline(self, X_all, y_ssl, y_all, test_idx, cfg, le, train_idx):
        """Train supervised baseline (only labeled data)."""
        from sklearn.linear_model import LogisticRegression
        labeled_mask = (y_ssl != -1) & np.isin(np.arange(len(y_ssl)), train_idx)
        X_labeled = X_all[labeled_mask]
        y_labeled = y_ssl[labeled_mask]

        model = LogisticRegression(max_iter=1000, random_state=cfg.RANDOM_STATE)
        model.fit(X_labeled, y_labeled)
        return model

    def _train_label_propagation(self, X_all, y_ssl, y_all, test_idx, cfg, le, train_idx):
        return train_label_propagation(X_all, y_ssl, y_all, test_idx, cfg, le)

    def _train_self_training(self, X_all, y_ssl, y_all, test_idx, cfg, le, train_idx):
        return train_self_training(X_all, y_ssl, y_all, test_idx, cfg, le, train_idx)

    def _train_dual_teacher(self, X_all, y_ssl, y_all, test_idx, cfg, le, train_idx):
        return train_dual_teacher_self_training(X_all, y_ssl, y_all, test_idx, cfg, le, train_idx)

    def _train_graphsage(self, X_all, y_ssl, y_all, test_idx, cfg, le, train_idx):
        return train_gnn_graphsage(X_all, y_ssl, y_all, test_idx, cfg, le)

    def _train_gat(self, X_all, y_ssl, y_all, test_idx, cfg, le, train_idx):
        return train_gnn_gat(X_all, y_ssl, y_all, test_idx, cfg, le)

    def _train_gcn(self, X_all, y_ssl, y_all, test_idx, cfg, le, train_idx):
        return train_gnn_gcn(X_all, y_ssl, y_all, test_idx, cfg, le)

    def _save_experiment_results(self, results: Dict[str, Any], filename: str):
        """Save experiment results to JSON file."""
        filepath = self.results_dir / filename
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        logger.info(f"Saved results to {filepath}")

    def _plot_labeled_fraction_results(self, results: Dict[str, Any]):
        """Generate plots for labeled fraction experiments."""
        # Extract data for plotting
        fractions = []
        methods_data = {method: [] for method in self.ssl_methods.keys()}

        for run in results['runs']:
            for fraction in self.labeled_fractions:
                fractions.append(fraction)
                for method in self.ssl_methods.keys():
                    try:
                        acc = run['fractions'][fraction]['methods'][method]['accuracy']
                        methods_data[method].append(acc)
                    except KeyError:
                        methods_data[method].append(None)

        # Create plot
        plt.figure(figsize=(12, 8))
        for method, accuracies in methods_data.items():
            if accuracies and any(acc is not None for acc in accuracies):
                valid_data = [(f, a) for f, a in zip(fractions, accuracies) if a is not None]
                if valid_data:
                    x_vals, y_vals = zip(*valid_data)
                    plt.plot(x_vals, y_vals, 'o-', label=method, markersize=4)

        plt.xlabel('Labeled Fraction')
        plt.ylabel('Accuracy')
        plt.title('SSL Methods Performance vs Labeled Data Fraction')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        # Save plot
        plot_path = self.results_dir / "labeled_fraction_comparison.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved plot to {plot_path}")

    def _plot_ablation_results(self, results: Dict[str, Any]):
        """Generate ablation study plot."""
        configs = list(results['results'].keys())
        accuracies = []

        for config in configs:
            try:
                acc = results['results'][config]['accuracy']
                accuracies.append(acc)
            except KeyError:
                accuracies.append(0)

        plt.figure(figsize=(10, 6))
        bars = plt.bar(configs, accuracies)
        plt.xlabel('Feature Configuration')
        plt.ylabel('Accuracy')
        plt.title('Ablation Study: Feature Contribution')
        plt.xticks(rotation=45, ha='right')

        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    '.3f', ha='center', va='bottom')

        plt.tight_layout()
        plot_path = self.results_dir / "ablation_study.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved ablation plot to {plot_path}")

    def _plot_confusion_matrix(self, cm: np.ndarray, title: str):
        """Generate confusion matrix plot."""
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=range(cm.shape[1]),
                   yticklabels=range(cm.shape[0]))
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title(title)
        plt.tight_layout()

        plot_path = self.results_dir / "confusion_matrix.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved confusion matrix to {plot_path}")


def run_comprehensive_experiments(cfg: ProjectConfig) -> Dict[str, Any]:
    """
    Run all experimental evaluations for IEEE paper.

    Args:
        cfg: Project configuration

    Returns:
        Complete experimental results
    """
    logger.info("Starting comprehensive SSL experiments...")

    # Initialize experiment runner
    runner = SSLExperimentRunner(cfg)

    # Load data (this would be done in practice)
    # For now, return placeholder indicating experiments are ready
    return {
        'status': 'experimental_framework_ready',
        'available_experiments': [
            'labeled_fraction_experiments',
            'ablation_study',
            'error_analysis'
        ],
        'description': 'Comprehensive experimental framework implemented. '
                      'Call individual methods to run specific experiments.'
    }
