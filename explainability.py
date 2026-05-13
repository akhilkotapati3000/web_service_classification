"""
Explainability module for SSL-WSC models.
Provides SHAP-based explanations for model predictions.
"""
import logging
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class SSLExplainer:
    """SHAP-based explainer for SSL models."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.explainer = None
        self.background_data = None
        self.is_initialized = False

    def initialize_explainer(self, model, background_data: np.ndarray):
        """
        Initialize SHAP explainer with background data.

        Args:
            model: Trained sklearn model
            background_data: Background dataset for SHAP
        """
        try:
            import shap

            # Use TreeExplainer for tree-based models, LinearExplainer for linear models
            if hasattr(model, 'feature_importances_'):
                self.explainer = shap.TreeExplainer(model, background_data)
            elif hasattr(model, 'coef_'):
                self.explainer = shap.LinearExplainer(model, background_data)
            else:
                # Fallback to KernelExplainer
                self.explainer = shap.KernelExplainer(model.predict_proba, background_data[:50])

            self.background_data = background_data
            self.is_initialized = True
            logger.info("SHAP explainer initialized successfully")

        except ImportError:
            logger.warning("SHAP not available, explanations will be limited")
            self.is_initialized = False
        except Exception as e:
            logger.error(f"Failed to initialize SHAP explainer: {e}")
            self.is_initialized = False

    def explain_prediction(self, text: str, vectorizer, model, label_encoder) -> Dict[str, Any]:
        """
        Generate explanation for a single prediction.

        Args:
            text: Input text to explain
            vectorizer: Text vectorizer
            model: Trained model
            label_encoder: Label encoder

        Returns:
            Dictionary with explanation results
        """
        if not self.is_initialized:
            return {'error': 'Explainer not initialized'}

        try:
            # Transform text to features
            X = vectorizer.transform([text])

            # Get prediction
            pred_proba = model.predict_proba(X)[0]
            pred_class = np.argmax(pred_proba)
            pred_label = label_encoder.inverse_transform([pred_class])[0]
            confidence = float(np.max(pred_proba))

            # Generate SHAP values
            if self.explainer is not None:
                try:
                    shap_values = self.explainer.shap_values(X)

                    # For multi-class, shap_values is a list
                    if isinstance(shap_values, list):
                        shap_values = shap_values[pred_class]  # Use values for predicted class

                    # Get feature names
                    feature_names = getattr(vectorizer, 'get_feature_names_out', lambda: [f'feature_{i}' for i in range(X.shape[1])])()

                    # Get top contributing features
                    feature_importance = {}
                    if len(shap_values.shape) > 1:
                        shap_values = shap_values[0]  # First sample

                    for i, (name, value) in enumerate(zip(feature_names, shap_values)):
                        if abs(float(value)) > 1e-6:  # Only include non-zero contributions
                            feature_importance[name] = float(value)

                    # Sort by absolute importance
                    sorted_features = sorted(feature_importance.items(), key=lambda x: abs(x[1]), reverse=True)
                    top_features = dict(sorted_features[:10])
                except Exception as shap_error:
                    logger.warning(f"SHAP explanation failed: {shap_error}")
                    top_features = {}
            else:
                top_features = {}

            # Mock similar APIs (in a real implementation, this would use the recommender)
            similar_apis = []

            # Mock confidence curve
            confidence_curve = {
                'mean': confidence,
                'min': confidence * 0.8,
                'max': min(confidence * 1.2, 1.0)
            }

            return {
                'prediction': pred_label,
                'confidence': confidence,
                'feature_importance': top_features,
                'similar_apis': similar_apis,
                'confidence_curve': confidence_curve
            }

        except Exception as e:
            logger.error(f"Explanation failed: {e}")
            return {'error': f'Explanation failed: {str(e)}'}


def create_mock_explanation(text: str) -> Dict[str, Any]:
    """
    Create a mock explanation when SHAP is not available.

    Args:
        text: Input text

    Returns:
        Mock explanation dictionary
    """
    return {
        'prediction': 'mock_category',
        'confidence': 0.5,
        'feature_importance': {'mock_feature_1': 0.3, 'mock_feature_2': -0.2},
        'similar_apis': [],
        'confidence_curve': {'mean': 0.5, 'min': 0.4, 'max': 0.6}
    }
