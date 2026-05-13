"""
Active Learning Dashboard for SSL-WSC.
Implements uncertainty sampling and human-in-the-loop labeling interface.
"""
import logging
from typing import List, Dict, Any, Tuple, Optional, Set
import numpy as np
from sklearn.metrics import accuracy_score, classification_report

from ssl_wsc.config import ProjectConfig

logger = logging.getLogger(__name__)


class UncertaintySampler:
    """Uncertainty sampling strategies for active learning."""

    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg
        self.rng = np.random.RandomState(cfg.RANDOM_STATE)

    def least_confident_sampling(self, probabilities: np.ndarray, n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Select samples with lowest prediction confidence.

        Args:
            probabilities: (N, C) prediction probabilities
            n_samples: Number of samples to select

        Returns:
            indices: Selected sample indices
            scores: Uncertainty scores (lower = more uncertain)
        """
        # Confidence = max probability
        confidences = np.max(probabilities, axis=1)
        # Uncertainty = 1 - confidence (higher = more uncertain)
        uncertainties = 1 - confidences

        # Select top uncertain samples
        uncertain_indices = np.argsort(-uncertainties)[:n_samples]
        return uncertain_indices, uncertainties[uncertain_indices]

    def margin_sampling(self, probabilities: np.ndarray, n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Select samples with smallest margin between top two predictions.

        Args:
            probabilities: (N, C) prediction probabilities
            n_samples: Number of samples to select

        Returns:
            indices: Selected sample indices
            scores: Margin scores (lower = smaller margin = more uncertain)
        """
        # Sort probabilities for each sample
        sorted_probs = np.sort(probabilities, axis=1)
        # Margin = difference between top two predictions
        margins = sorted_probs[:, -1] - sorted_probs[:, -2]

        # Select samples with smallest margins (most uncertain)
        uncertain_indices = np.argsort(margins)[:n_samples]
        return uncertain_indices, margins[uncertain_indices]

    def entropy_sampling(self, probabilities: np.ndarray, n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Select samples with highest prediction entropy.

        Args:
            probabilities: (N, C) prediction probabilities
            n_samples: Number of samples to select

        Returns:
            indices: Selected sample indices
            scores: Entropy scores (higher = more uncertain)
        """
        # Calculate entropy: -sum(p * log p) for each sample
        # Add small epsilon to avoid log(0)
        eps = 1e-10
        log_probs = np.log(probabilities + eps)
        entropies = -np.sum(probabilities * log_probs, axis=1)

        # Select samples with highest entropy
        uncertain_indices = np.argsort(-entropies)[:n_samples]
        return uncertain_indices, entropies[uncertain_indices]

    def consensus_uncertainty(self, model_predictions: List[np.ndarray], n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Select samples where multiple models disagree most.

        Args:
            model_predictions: List of (N, C) prediction arrays from different models
            n_samples: Number of samples to select

        Returns:
            indices: Selected sample indices
            scores: Consensus uncertainty scores
        """
        if len(model_predictions) < 2:
            raise ValueError("Need at least 2 models for consensus uncertainty")

        # Get predicted classes from each model
        predicted_classes = []
        for preds in model_predictions:
            classes = np.argmax(preds, axis=1)
            predicted_classes.append(classes)

        predicted_classes = np.array(predicted_classes)  # (n_models, N)

        # Calculate disagreement score for each sample
        # disagreement = 1 - (most_common_class_count / n_models)
        disagreement_scores = []
        for i in range(predicted_classes.shape[1]):
            classes_for_sample = predicted_classes[:, i]
            unique, counts = np.unique(classes_for_sample, return_counts=True)
            most_common_count = np.max(counts)
            disagreement = 1 - (most_common_count / len(model_predictions))
            disagreement_scores.append(disagreement)

        disagreement_scores = np.array(disagreement_scores)

        # Select samples with highest disagreement
        uncertain_indices = np.argsort(-disagreement_scores)[:n_samples]
        return uncertain_indices, disagreement_scores[uncertain_indices]


class ActiveLearningManager:
    """Manages active learning workflow and labeling interface."""

    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg
        self.sampler = UncertaintySampler(cfg)

        # Track labeled and unlabeled data
        self.labeled_indices: Set[int] = set()
        self.unlabeled_indices: Set[int] = set()
        self.labels: Dict[int, int] = {}  # index -> label

        # Store original data for retraining
        self.X_pool = None
        self.y_pool = None
        self.api_metadata = None

        # Current model performance tracking
        self.performance_history = []

        logger.info("Active Learning Manager initialized")

    def initialize_pool(self, X_all: np.ndarray, y_all: np.ndarray,
                       initial_labeled_indices: np.ndarray,
                       api_metadata: List[Dict[str, Any]]):
        """
        Initialize the active learning pool with data.

        Args:
            X_all: All feature vectors (N, D)
            y_all: All labels (N,) - -1 for unlabeled
            initial_labeled_indices: Indices of initially labeled samples
            api_metadata: API metadata for display
        """
        self.X_pool = X_all.copy()
        self.y_pool = y_all.copy()
        self.api_metadata = api_metadata

        self.labeled_indices = set(initial_labeled_indices)
        self.unlabeled_indices = set(range(len(X_all))) - self.labeled_indices

        # Initialize labels dictionary
        for idx in initial_labeled_indices:
            if y_all[idx] != -1:
                self.labels[idx] = y_all[idx]

        logger.info(f"Initialized pool with {len(self.labeled_indices)} labeled, "
                   f"{len(self.unlabeled_indices)} unlabeled samples")

    def get_uncertain_samples(self, model, vectorizer, n_samples: int = 10,
                            strategy: str = 'entropy') -> List[Dict[str, Any]]:
        """
        Get most uncertain samples for labeling using specified strategy.

        Args:
            model: Trained classifier
            vectorizer: Feature vectorizer
            n_samples: Number of samples to suggest
            strategy: Uncertainty sampling strategy ('entropy', 'margin', 'least_confident', 'consensus')

        Returns:
            List of uncertain samples with metadata
        """
        if not self.unlabeled_indices:
            return []

        unlabeled_list = list(self.unlabeled_indices)
        X_unlabeled = self.X_pool[unlabeled_list]

        # Get predictions from model
        try:
            probabilities = model.predict_proba(X_unlabeled)
        except AttributeError:
            # Fallback for models without predict_proba
            predictions = model.predict(X_unlabeled)
            # Create dummy probabilities (this is not ideal but allows continuation)
            n_classes = len(np.unique(list(self.labels.values())))
            probabilities = np.zeros((len(predictions), n_classes))
            probabilities[np.arange(len(predictions)), predictions] = 1.0

        # Apply uncertainty sampling strategy
        if strategy == 'entropy':
            indices, scores = self.sampler.entropy_sampling(probabilities, n_samples)
        elif strategy == 'margin':
            indices, scores = self.sampler.margin_sampling(probabilities, n_samples)
        elif strategy == 'least_confident':
            indices, scores = self.sampler.least_confident_sampling(probabilities, n_samples)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        # Convert back to original indices
        original_indices = [unlabeled_list[i] for i in indices]

        # Prepare results
        uncertain_samples = []
        for i, (orig_idx, score) in enumerate(zip(original_indices, scores)):
            sample_info = {
                'index': orig_idx,
                'uncertainty_score': float(score),
                'strategy': strategy,
                'rank': i + 1,
                'api_info': self.api_metadata[orig_idx] if self.api_metadata else {},
                'text_preview': self._get_text_preview(orig_idx)
            }
            uncertain_samples.append(sample_info)

        return uncertain_samples

    def add_label(self, sample_index: int, label: int) -> bool:
        """
        Add a human-provided label to the pool.

        Args:
            sample_index: Index of the sample to label
            label: Human-provided label

        Returns:
            True if label was added successfully
        """
        if sample_index not in self.unlabeled_indices:
            logger.warning(f"Sample {sample_index} is not in unlabeled pool")
            return False

        # Move from unlabeled to labeled
        self.unlabeled_indices.remove(sample_index)
        self.labeled_indices.add(sample_index)
        self.labels[sample_index] = label

        # Update the pool labels
        self.y_pool[sample_index] = label

        logger.info(f"Added label {label} for sample {sample_index}")
        return True

    def get_current_performance(self, model, test_indices: np.ndarray) -> Dict[str, Any]:
        """
        Evaluate current model performance on held-out test set.

        Args:
            model: Trained classifier
            test_indices: Indices of test samples

        Returns:
            Performance metrics
        """
        X_test = self.X_pool[test_indices]
        y_test = self.y_pool[test_indices]

        try:
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)

            # Get detailed classification report
            report = classification_report(y_test, y_pred, output_dict=True)

            performance = {
                'accuracy': accuracy,
                'macro_f1': report['macro avg']['f1-score'],
                'weighted_f1': report['weighted avg']['f1-score'],
                'labeled_samples': len(self.labeled_indices),
                'unlabeled_samples': len(self.unlabeled_indices)
            }

            self.performance_history.append(performance)
            return performance

        except Exception as e:
            logger.error(f"Performance evaluation failed: {e}")
            return {'error': str(e)}

    def get_pool_statistics(self) -> Dict[str, Any]:
        """Get statistics about the current labeling pool."""
        return {
            'total_samples': len(self.X_pool) if self.X_pool is not None else 0,
            'labeled_samples': len(self.labeled_indices),
            'unlabeled_samples': len(self.unlabeled_indices),
            'label_distribution': self._get_label_distribution(),
            'performance_history': self.performance_history[-5:]  # Last 5 evaluations
        }

    def _get_label_distribution(self) -> Dict[str, int]:
        """Get distribution of labels in labeled pool."""
        if not self.labels:
            return {}

        distribution = {}
        for label in self.labels.values():
            distribution[label] = distribution.get(label, 0) + 1

        return distribution

    def _get_text_preview(self, index: int, max_length: int = 100) -> str:
        """Get text preview for a sample."""
        if not self.api_metadata or index >= len(self.api_metadata):
            return "No preview available"

        api_info = self.api_metadata[index]
        text = api_info.get('description', '') or api_info.get('title', '')

        if len(text) > max_length:
            text = text[:max_length] + "..."

        return text

    def export_labeled_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Export current labeled data for retraining.

        Returns:
            X_labeled: Labeled feature vectors
            y_labeled: Labels
        """
        labeled_list = list(self.labeled_indices)
        X_labeled = self.X_pool[labeled_list]
        y_labeled = np.array([self.labels[idx] for idx in labeled_list])

        return X_labeled, y_labeled


def simulate_active_learning_round(
    active_manager: ActiveLearningManager,
    model,
    vectorizer,
    n_samples_to_label: int = 5,
    strategy: str = 'entropy'
) -> Dict[str, Any]:
    """
    Simulate one round of active learning (for testing/demo purposes).

    Args:
        active_manager: Active learning manager
        model: Current model
        vectorizer: Feature vectorizer
        n_samples_to_label: How many samples to "label" in this round
        strategy: Uncertainty sampling strategy

    Returns:
        Summary of the active learning round
    """
    # Get uncertain samples
    uncertain_samples = active_manager.get_uncertain_samples(
        model, vectorizer, n_samples_to_label, strategy
    )

    # Simulate labeling (in real scenario, this would be done by humans)
    labeled_count = 0
    for sample in uncertain_samples:
        # Simulate human labeling by using "true" labels if available
        true_label = active_manager.y_pool[sample['index']]
        if true_label != -1:  # Only label if we have ground truth
            active_manager.add_label(sample['index'], true_label)
            labeled_count += 1

    return {
        'samples_suggested': len(uncertain_samples),
        'samples_labeled': labeled_count,
        'strategy_used': strategy,
        'pool_stats': active_manager.get_pool_statistics()
    }
