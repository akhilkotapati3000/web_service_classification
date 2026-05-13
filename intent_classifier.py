# ssl_wsc/intent_classifier.py
import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import joblib

from .config import ProjectConfig

logger = logging.getLogger(__name__)

@dataclass
class IntentConfig:
    """Configuration for intent classification"""
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    categories: List[str] = None

    def __post_init__(self):
        if self.categories is None:
            self.categories = [
                "shopping", "booking", "search", "information",
                "entertainment", "food", "travel", "health",
                "finance", "education", "technology", "other"
            ]

class IntentClassifier:
    """Classifies user intents and provides relevant information"""

    def __init__(self, cfg: Optional[ProjectConfig] = None):
        self.cfg = cfg or ProjectConfig()
        self.intent_cfg = IntentConfig()
        # Load encoder on CPU to avoid meta tensor issues
        self.encoder = SentenceTransformer(self.intent_cfg.model_name, device='cpu')
        self.label_encoder = LabelEncoder()
        self.classifier = LogisticRegression(random_state=42, max_iter=1000)
        self.is_trained = False

        # Load pre-trained model if exists
        self._load_model()

    def _load_model(self):
        """Load trained intent classification model"""
        try:
            model_path = f"{self.cfg.MODELS_DIR}/intent_classifier.joblib"
            bundle = joblib.load(model_path)
            self.classifier = bundle['classifier']
            self.label_encoder = bundle['label_encoder']
            self.is_trained = True
            logger.info("Loaded pre-trained intent classifier")
        except FileNotFoundError:
            logger.info("No pre-trained intent classifier found")
        except Exception as e:
            logger.error(f"Error loading intent classifier: {e}")

    def _get_training_data(self) -> Tuple[List[str], List[str]]:
        """Generate synthetic training data for intent classification"""
        training_examples = {
            "shopping": [
                "I want to buy a watch", "looking for shoes", "need to purchase laptop",
                "buy groceries", "shopping for clothes", "want to buy phone",
                "looking for electronics", "need new furniture", "buy books online"
            ],
            "booking": [
                "book a hotel room", "reserve a table", "book flight tickets",
                "make a reservation", "book movie tickets", "reserve hotel",
                "book restaurant", "schedule appointment", "book tickets"
            ],
            "search": [
                "find information about", "search for", "look up", "find details on",
                "search information", "find out about", "look for information"
            ],
            "information": [
                "what is", "tell me about", "explain", "how does work",
                "what are the benefits", "give information on", "learn about"
            ],
            "entertainment": [
                "watch movies", "listen to music", "play games", "watch videos",
                "entertainment options", "fun activities", "leisure time"
            ],
            "food": [
                "find restaurants", "order food", "cooking recipes", "food delivery",
                "restaurant recommendations", "what to eat", "food places"
            ],
            "travel": [
                "plan trip", "travel destinations", "vacation ideas", "tourist spots",
                "travel information", "places to visit", "travel planning"
            ],
            "health": [
                "health tips", "medical information", "fitness advice", "healthcare",
                "wellness", "medical help", "health services"
            ],
            "finance": [
                "banking services", "investment advice", "financial planning",
                "money management", "loans", "insurance", "financial help"
            ],
            "education": [
                "learn new skills", "educational resources", "courses", "training",
                "study materials", "educational content", "learning"
            ],
            "technology": [
                "tech gadgets", "software help", "technical support", "programming",
                "computer help", "tech news", "technology information"
            ],
            "other": [
                "general questions", "miscellaneous", "other topics", "various",
                "different subjects", "random queries", "uncategorized"
            ]
        }

        texts = []
        labels = []

        for category, examples in training_examples.items():
            texts.extend(examples)
            labels.extend([category] * len(examples))

        return texts, labels

    def train(self):
        """Train the intent classifier"""
        logger.info("Training intent classifier...")

        texts, labels = self._get_training_data()

        # Encode labels
        self.label_encoder.fit(self.intent_cfg.categories)
        y_encoded = self.label_encoder.transform(labels)

        # Generate embeddings
        X = self.encoder.encode(texts)

        # Train classifier
        self.classifier.fit(X, y_encoded)
        self.is_trained = True

        # Save model
        self._save_model()

        logger.info(f"Trained intent classifier with {len(self.intent_cfg.categories)} categories")

    def _save_model(self):
        """Save trained model"""
        import os
        os.makedirs(self.cfg.MODELS_DIR, exist_ok=True)

        model_path = f"{self.cfg.MODELS_DIR}/intent_classifier.joblib"
        bundle = {
            'classifier': self.classifier,
            'label_encoder': self.label_encoder
        }
        joblib.dump(bundle, model_path)
        logger.info(f"Saved intent classifier to {model_path}")

    def predict_intent(self, text: str) -> Tuple[str, float]:
        """Predict intent category and confidence"""
        if not self.is_trained:
            self.train()

        # Generate embedding
        X = self.encoder.encode([text])

        # Predict
        pred_encoded = self.classifier.predict(X)[0]
        pred_label = self.label_encoder.inverse_transform([pred_encoded])[0]

        # Get confidence
        probs = self.classifier.predict_proba(X)[0]
        confidence = float(probs[pred_encoded])

        return pred_label, confidence

    def get_intent_description(self, intent: str) -> str:
        """Get description for an intent category"""
        descriptions = {
            "shopping": "Product shopping and purchases",
            "booking": "Reservations and bookings",
            "search": "General search queries",
            "information": "Informational requests",
            "entertainment": "Entertainment and leisure",
            "food": "Food and dining",
            "travel": "Travel and tourism",
            "health": "Health and wellness",
            "finance": "Financial services",
            "education": "Educational content",
            "technology": "Technology and gadgets",
            "other": "Miscellaneous queries"
        }
        return descriptions.get(intent, "General query")
