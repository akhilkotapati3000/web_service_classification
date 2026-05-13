"""
Ensemble Classification Engine for SSL-WSC.
Combines multiple models with soft voting for improved performance.
"""
import logging
from typing import Dict, List, Any, Tuple, Optional
import numpy as np
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, classification_report

from ssl_wsc.config import ProjectConfig

logger = logging.getLogger(__name__)


class EnsembleClassifier:
    """
    Ensemble classifier combining multiple models with soft voting.
    Uses LogisticRegression, SVM, and RandomForest for diversity.
    """

    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg
        self.trained = False
        self.ensemble = None
        self.base_models = {}

    def _create_base_models(self) -> Dict[str, Any]:
        """Create base models for the ensemble."""
        models = {
            'logistic_regression': LogisticRegression(
                random_state=self.cfg.RANDOM_STATE,
                max_iter=1000,
                class_weight='balanced'
            ),
            'svm': SVC(
                random_state=self.cfg.RANDOM_STATE,
                probability=True,  # Required for soft voting
                class_weight='balanced',
                kernel='rbf',
                C=1.0
            ),
            'random_forest': RandomForestClassifier(
                random_state=self.cfg.RANDOM_STATE,
                n_estimators=100,
                class_weight='balanced',
                max_depth=10
            )
        }
        return models

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> 'EnsembleClassifier':
        """
        Train the ensemble classifier.

        Args:
            X_train: Training features
            y_train: Training labels

        Returns:
            Self for method chaining
        """
        logger.info("Training ensemble classifier...")

        # Create base models
        self.base_models = self._create_base_models()

        # Create voting classifier with soft voting
        self.ensemble = VotingClassifier(
            estimators=[
                ('lr', self.base_models['logistic_regression']),
                ('svm', self.base_models['svm']),
                ('rf', self.base_models['random_forest'])
            ],
            voting='soft'  # Use probability-based voting
        )

        # Train the ensemble
        self.ensemble.fit(X_train, y_train)
        self.trained = True

        logger.info("Ensemble classifier trained successfully")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions using the ensemble."""
        if not self.trained or self.ensemble is None:
            raise ValueError("Ensemble classifier not trained")
        return self.ensemble.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get prediction probabilities from the ensemble."""
        if not self.trained or self.ensemble is None:
            raise ValueError("Ensemble classifier not trained")
        return self.ensemble.predict_proba(X)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """
        Evaluate the ensemble on test data.

        Args:
            X_test: Test features
            y_test: Test labels

        Returns:
            Evaluation metrics
        """
        if not self.trained:
            raise ValueError("Ensemble classifier not trained")

        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)

        # Overall metrics
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)

        # Individual model performance
        individual_scores = {}
        for name, model in self.base_models.items():
            model_pred = model.predict(X_test)
            individual_scores[name] = {
                'accuracy': accuracy_score(y_test, model_pred),
                'predictions': model_pred
            }

        # Cross-validation scores for robustness
        cv_scores = {}
        for name, model in self.base_models.items():
            scores = cross_val_score(model, X_test, y_test, cv=3, scoring='accuracy')
            cv_scores[name] = {
                'mean_cv_score': scores.mean(),
                'std_cv_score': scores.std(),
                'cv_scores': scores.tolist()
            }

        results = {
            'ensemble_accuracy': accuracy,
            'ensemble_predictions': y_pred,
            'ensemble_probabilities': y_proba,
            'classification_report': report,
            'individual_model_scores': individual_scores,
            'cross_validation_scores': cv_scores,
            'ensemble_advantage': accuracy - max([s['accuracy'] for s in individual_scores.values()])
        }

        logger.info(f"Ensemble accuracy: {accuracy:.4f}")
        logger.info(f"Ensemble advantage over best individual model: {results['ensemble_advantage']:.4f}")

        return results


def train_ensemble_classifier(
    X_all: np.ndarray,
    y_ssl: np.ndarray,
    y_all: np.ndarray,
    test_idx: np.ndarray,
    cfg: ProjectConfig,
    label_encoder: Any,
    train_idx: np.ndarray
) -> EnsembleClassifier:
    """
    Train an ensemble classifier for SSL-WSC.

    Args:
        X_all: All feature vectors
        y_ssl: SSL labels (-1 for unlabeled)
        y_all: True labels (for evaluation)
        test_idx: Test set indices
        cfg: Configuration
        label_encoder: Label encoder
        train_idx: Training set indices

    Returns:
        Trained ensemble classifier
    """
    logger.info("Training ensemble SSL classifier...")

    # Get labeled training data
    train_mask = np.isin(np.arange(len(X_all)), train_idx)
    labeled_mask = (y_ssl != -1) & train_mask

    X_train = X_all[labeled_mask]
    y_train = y_ssl[labeled_mask]

    if len(X_train) == 0:
        logger.warning("No labeled training data available for ensemble")
        return None

    # Train ensemble
    ensemble = EnsembleClassifier(cfg)
    ensemble.fit(X_train, y_train)

    # Evaluate on test set
    X_test = X_all[test_idx]
    y_test = y_all[test_idx]

    eval_results = ensemble.evaluate(X_test, y_test)
    logger.info(f"Ensemble test accuracy: {eval_results['ensemble_accuracy']:.4f}")

    return ensemble
