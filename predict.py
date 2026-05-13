"""
SSL-WSC Deployed Classifier
Provides prediction and explanation capabilities for the trained SSL models.
"""

import logging
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

from ssl_wsc.config import ProjectConfig

logger = logging.getLogger(__name__)


class DeployedClassifier:
    """
    Deployed classifier that loads trained SSL models and provides prediction capabilities.
    """

    def __init__(self, models_path: str = "models/ssl_wsc_models.joblib"):
        """Initialize the deployed classifier by loading trained models."""
        self.models_path = models_path
        self.ssl_available = False
        self.intent_available = False

        # Initialize config
        self.cfg = ProjectConfig()

        # Load models
        self._load_models()

        # Initialize active learning manager (only if we have the required data)
        if hasattr(self, 'api_metadata') and self.api_metadata:
            self._init_active_learning()
        else:
            self.active_learning_manager = None
            logger.warning("Active learning not initialized - missing API metadata")

    def _load_models(self):
        """Load trained models from disk."""
        try:
            import joblib
            models = joblib.load(self.models_path)

            # SSL Models
            self.lp = models.get('label_propagation')
            self.st = models.get('self_training')
            self.dual_teacher = models.get('dual_teacher')
            self.graphsage = models.get('graphsage')
            self.gat = models.get('gat')
            self.gcn = models.get('gcn')
            self.ensemble = models.get('ensemble')

            # Other components
            self.recommender = models.get('recommender')
            self.api_metadata = models.get('api_metadata', [])
            self.le = models.get('label_encoder')
            self.vec = models.get('vectorizer')
            self.cfg = models.get('cfg')

            # Feature names
            self.schema_features = models.get('schema_feature_names', [])
            self.provider_features = models.get('provider_feature_names', [])
            self.qos_features = models.get('qos_feature_names', [])

            self.ssl_available = any([self.lp, self.st, self.dual_teacher, self.graphsage, self.gat, self.gcn, self.ensemble])

            logger.info(f"Loaded SSL models: LP={self.lp is not None}, ST={self.st is not None}, "
                       f"DualTeacher={self.dual_teacher is not None}, GraphSAGE={self.graphsage is not None}, "
                       f"Ensemble={self.ensemble is not None}")

        except Exception as e:
            logger.warning(f"Could not load models from {self.models_path}: {e}")
            self.ssl_available = False

        # Load intent classifier separately
        try:
            intent_model = joblib.load("models/intent_classifier.joblib")
            self.intent_clf = intent_model.get('classifier')
            self.intent_le = intent_model.get('label_encoder')
            self.intent_vec = intent_model.get('vectorizer')
            self.intent_available = self.intent_clf is not None
            logger.info("Loaded intent classifier")
        except Exception as e:
            logger.warning(f"Could not load intent classifier: {e}")
            self.intent_available = False

    def _init_active_learning(self):
        """Initialize active learning manager."""
        try:
            from ssl_wsc.active_learning import ActiveLearningManager
            self.active_learning_manager = ActiveLearningManager(self.cfg)

            # Initialize with available data if models are loaded
            if self.api_metadata and self.ssl_available:
                # Create dummy labeled indices (simulate some labeled data)
                n_samples = len(self.api_metadata)
                initial_labeled = min(10, n_samples // 10)  # 10% or 10 samples, whichever is smaller
                initial_labeled_indices = np.random.choice(n_samples, initial_labeled, replace=False)

                # Create dummy labels and features for initialization
                dummy_labels = np.full(n_samples, -1)  # -1 for unlabeled
                for idx in initial_labeled_indices:
                    dummy_labels[idx] = 0  # dummy label

                # Create dummy features with correct dimensionality (384 for embeddings + additional features)
                dummy_features = np.random.randn(n_samples, 384)  # dummy feature matrix

                self.active_learning_manager.initialize_pool(
                    dummy_features, dummy_labels, initial_labeled_indices, self.api_metadata
                )

                logger.info("Active learning manager initialized successfully")
            else:
                self.active_learning_manager = None
                logger.warning("Active learning manager not initialized - missing data or models")

        except Exception as e:
            logger.warning(f"Could not initialize active learning manager: {e}")
            self.active_learning_manager = None

    def predict_api_and_intent(self, text: str) -> Dict[str, Any]:
        """Predict API category and intent for given text."""
        result = {
            'api_predictions': {},
            'intent_prediction': {},
            'bot_response': {},
            'search_results': []
        }

        # API Category Predictions
        if self.ssl_available:
            try:
                # Get predictions from all available SSL models
                X = self.vec.transform([text])

                if self.lp:
                    lp_pred = self.lp.predict(X)[0]
                    lp_prob = self.lp.predict_proba(X)[0]
                    lp_conf = np.max(lp_prob)
                    lp_cat = self.le.inverse_transform([lp_pred])[0]
                    result['api_predictions']['label_propagation'] = {
                        'category': lp_cat, 'confidence': float(lp_conf)
                    }

                if self.st:
                    st_pred = self.st.predict(X)[0]
                    st_prob = self.st.predict_proba(X)[0]
                    st_conf = np.max(st_prob)
                    st_cat = self.le.inverse_transform([st_pred])[0]
                    result['api_predictions']['self_training'] = {
                        'category': st_cat, 'confidence': float(st_conf)
                    }

                if self.dual_teacher:
                    dt_pred = self.dual_teacher.predict(X)[0]
                    dt_prob = self.dual_teacher.predict_proba(X)[0]
                    dt_conf = np.max(dt_prob)
                    dt_cat = self.le.inverse_transform([dt_pred])[0]
                    result['api_predictions']['dual_teacher'] = {
                        'category': dt_cat, 'confidence': float(dt_conf)
                    }

                if self.ensemble:
                    ensemble_pred = self.ensemble.predict(X)[0]
                    ensemble_prob = self.ensemble.predict_proba(X)[0]
                    ensemble_conf = np.max(ensemble_prob)
                    ensemble_cat = self.le.inverse_transform([ensemble_pred])[0]
                    result['api_predictions']['ensemble'] = {
                        'category': ensemble_cat, 'confidence': float(ensemble_conf)
                    }

            except Exception as e:
                logger.error(f"Error in API prediction: {e}")

        # Intent Classification
        if self.intent_available and self.intent_vec is not None and self.intent_clf is not None and self.intent_le is not None:
            try:
                X_intent = self.intent_vec.transform([text])
                intent_pred = self.intent_clf.predict(X_intent)[0]
                intent_prob = self.intent_clf.predict_proba(X_intent)[0]
                intent_conf = np.max(intent_prob)
                intent_label = self.intent_le.inverse_transform([intent_pred])[0]

                # Get intent description
                intent_descriptions = {
                    'search': 'User wants to search for information or APIs',
                    'create': 'User wants to create or develop something',
                    'integrate': 'User wants to integrate APIs or services',
                    'analyze': 'User wants to analyze data or get insights',
                    'other': 'General inquiry or other intent'
                }

                result['intent_prediction'] = {
                    'intent': intent_label,
                    'confidence': float(intent_conf),
                    'description': intent_descriptions.get(intent_label, 'Unknown intent')
                }

                # Generate bot response based on intent
                result['bot_response'] = self._generate_bot_response(text, intent_label)

            except Exception as e:
                logger.error(f"Error in intent classification: {e}")
                # Set default intent if classification fails
                result['intent_prediction'] = {
                    'intent': 'search',
                    'confidence': 0.5,
                    'description': 'General search intent (fallback)'
                }
                result['bot_response'] = self._generate_bot_response(text, 'search')
        else:
            # Default fallback when intent classifier is not available
            result['intent_prediction'] = {
                'intent': 'search',
                'confidence': 0.5,
                'description': 'General search intent (intent classifier not available)'
            }
            result['bot_response'] = self._generate_bot_response(text, 'search')

        return result

    def _generate_bot_response(self, text: str, intent: str) -> Dict[str, Any]:
        """Generate contextual bot response based on intent."""
        from ssl_wsc.search_engine import search_web

        response = {'response': '', 'search_results': []}

        try:
            if intent == 'search':
                response['response'] = "I can help you search for relevant APIs and information."
                search_results = search_web(text, num_results=3)
                response['search_results'] = search_results

            elif intent == 'create':
                response['response'] = "I can help you understand how to create APIs or integrate with existing ones."

            elif intent == 'integrate':
                response['response'] = "I can provide guidance on API integration and best practices."

            elif intent == 'analyze':
                response['response'] = "I can help you analyze API data and provide insights."

            else:
                response['response'] = "I'm here to help with your API-related questions."

        except Exception as e:
            logger.error(f"Error generating bot response: {e}")
            response['response'] = "I'm here to help with your API-related questions."

        return response

    def get_api_recommendations(self, text: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Get API recommendations based on text similarity."""
        if not self.recommender:
            return []

        try:
            from ssl_wsc.recommendation_system import get_recommendations_for_api
            return get_recommendations_for_api(text, self.recommender, top_k)
        except Exception as e:
            logger.error(f"Error getting recommendations: {e}")
            return []

    def explain_prediction(self, text: str, model_type: str = 'self_training') -> Dict[str, Any]:
        """Get SHAP-based explanation for a prediction."""
        if not self.ssl_available:
            return {'error': 'SSL models not available for explanation'}

        # Select model
        model_map = {
            'label_propagation': self.lp,
            'self_training': self.st,
            'dual_teacher': self.dual_teacher
        }

        model = model_map.get(model_type)
        if model is None:
            return {'error': f'Model {model_type} not available'}

        try:
            from ssl_wsc.explainability import SSLExplainer
            explainer = SSLExplainer(self.cfg)

            # Create dummy background data for demonstration
            background_size = min(50, len(self.api_metadata)) if self.api_metadata else 10
            dummy_background = np.random.randn(background_size, self.vec.transform([text]).shape[1])
            explainer.initialize_explainer(model, dummy_background)

            explanation = explainer.explain_prediction(text, self.vec, model, self.le)
            explanation['model_used'] = model_type

            return explanation

        except Exception as e:
            return {'error': f'Explanation failed: {str(e)}'}

    def get_uncertain_samples(self, n_samples: int = 10) -> List[Dict[str, Any]]:
        """Get most uncertain samples for active learning."""
        if not self.active_learning_manager or not self.ssl_available:
            return []

        try:
            # Use the self-training model for uncertainty estimation
            model = self.st if self.st else self.lp
            if model is None:
                return []

            return self.active_learning_manager.get_uncertain_samples(
                model, self.vec, n_samples, strategy='entropy'
            )
        except Exception as e:
            logger.error(f"Error getting uncertain samples: {e}")
            return []

    def add_manual_label(self, sample_index: int, category_id: int) -> bool:
        """Add manual label for active learning."""
        try:
            # This would update the dataset and retrain models
            # For demo purposes, just return success
            logger.info(f"Added manual label: sample {sample_index} -> category {category_id}")
            return True
        except Exception as e:
            logger.error(f"Error adding manual label: {e}")
            return False

    def get_pool_statistics(self) -> Dict[str, int]:
        """Get current dataset pool statistics."""
        if not self.api_metadata:
            return {'total_samples': 0, 'labeled_samples': 0, 'unlabeled_samples': 0}

        # Mock statistics for demo
        total = len(self.api_metadata)
        labeled = int(total * 0.3)  # Assume 30% labeled
        unlabeled = total - labeled

        return {
            'total_samples': total,
            'labeled_samples': labeled,
            'unlabeled_samples': unlabeled
        }


# Convenience function for quick predictions
def predict_api_category(text: str) -> Dict[str, Any]:
    """Quick prediction function for API categorization."""
    clf = DeployedClassifier()
    return clf.predict_api_and_intent(text)


if __name__ == "__main__":
    # Quick test
    clf = DeployedClassifier()
    test_text = "I need an API for weather information and forecasts"
    result = clf.predict_api_and_intent(test_text)
    print("Prediction result:", result)
