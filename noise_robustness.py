"""
Security & Noise Robustness Module for SSL-WSC.
Tests model robustness against noisy and adversarial descriptions.
"""
import logging
from typing import Dict, List, Any, Tuple, Optional
import numpy as np
import random
from sklearn.metrics import accuracy_score, classification_report

from ssl_wsc.config import ProjectConfig

logger = logging.getLogger(__name__)


class NoiseInjector:
    """
    Injects various types of noise into text data for robustness testing.
    """

    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg
        self.random_state = np.random.RandomState(cfg.RANDOM_STATE)

        # Common typos and adversarial substitutions
        self.typo_dict = {
            'api': ['aip', 'ap1', 'apie'],
            'data': ['dta', 'datta', 'daa'],
            'user': ['usr', 'usre', 'usrer'],
            'service': ['servce', 'servise', 'srvce'],
            'request': ['reqest', 'requst', 'reqeust'],
            'response': ['respnse', 'respone', 'responce'],
            'authentication': ['authentcation', 'authentiction', 'authetication'],
            'authorization': ['authoriztion', 'authorizaton', 'autorization']
        }

        self.adversarial_dict = {
            'api': ['interface', 'endpoint', 'gateway'],
            'data': ['information', 'content', 'payload'],
            'user': ['client', 'consumer', 'customer'],
            'service': ['platform', 'system', 'application'],
            'request': ['query', 'call', 'invocation'],
            'response': ['reply', 'output', 'result']
        }

    def inject_random_typos(self, text: str, typo_rate: float = 0.1) -> str:
        """Inject random typos into text."""
        if not text or len(text.split()) < 2:
            return text

        words = text.split()
        noisy_words = []

        for word in words:
            if self.random_state.random() < typo_rate:
                # Simple typo: swap two adjacent characters
                if len(word) > 3:
                    idx = self.random_state.randint(0, len(word) - 2)
                    word_list = list(word)
                    word_list[idx], word_list[idx + 1] = word_list[idx + 1], word_list[idx]
                    word = ''.join(word_list)
            noisy_words.append(word)

        return ' '.join(noisy_words)

    def inject_adversarial_substitutions(self, text: str, adv_rate: float = 0.1) -> str:
        """Replace words with adversarial synonyms."""
        if not text:
            return text

        words = text.split()
        noisy_words = []

        for word in words:
            word_lower = word.lower()
            if word_lower in self.adversarial_dict and self.random_state.random() < adv_rate:
                # Replace with random adversarial synonym
                synonyms = self.adversarial_dict[word_lower]
                replacement = self.random_state.choice(synonyms)
                # Preserve original capitalization
                if word[0].isupper():
                    replacement = replacement.capitalize()
                noisy_words.append(replacement)
            else:
                noisy_words.append(word)

        return ' '.join(noisy_words)

    def inject_missing_words(self, text: str, missing_rate: float = 0.2) -> str:
        """Remove random words to simulate missing information."""
        if not text or len(text.split()) <= 3:  # Don't remove from very short texts
            return text

        words = text.split()
        keep_mask = self.random_state.random(len(words)) > missing_rate
        noisy_words = [word for word, keep in zip(words, keep_mask) if keep]

        return ' '.join(noisy_words) if noisy_words else text

    def inject_structural_noise(self, text: str, noise_rate: float = 0.1) -> str:
        """Add structural noise like extra whitespace or case changes."""
        if not text:
            return text

        # Add extra whitespace
        if self.random_state.random() < noise_rate:
            words = text.split()
            noisy_words = []
            for word in words:
                if self.random_state.random() < 0.3:  # 30% chance for each word
                    word = '  ' + word + '  '  # Add extra spaces
                noisy_words.append(word)
            text = ' '.join(noisy_words)

        # Random case changes
        if self.random_state.random() < noise_rate:
            chars = list(text)
            for i in range(len(chars)):
                if self.random_state.random() < 0.05:  # 5% chance per character
                    if chars[i].islower():
                        chars[i] = chars[i].upper()
                    elif chars[i].isupper():
                        chars[i] = chars[i].lower()
            text = ''.join(chars)

        return text

    def create_noisy_dataset(
        self,
        texts: List[str],
        noise_types: List[str] = None,
        noise_rate: float = 0.1
    ) -> List[str]:
        """
        Create a noisy version of the dataset.

        Args:
            texts: Original text descriptions
            noise_types: Types of noise to apply ['typo', 'adversarial', 'missing', 'structural']
            noise_rate: Rate of noise injection

        Returns:
            Noisy text descriptions
        """
        if noise_types is None:
            noise_types = ['typo', 'adversarial', 'missing', 'structural']

        noisy_texts = []

        for text in texts:
            noisy_text = text

            # Apply each noise type sequentially
            if 'typo' in noise_types:
                noisy_text = self.inject_random_typos(noisy_text, noise_rate)
            if 'adversarial' in noise_types:
                noisy_text = self.inject_adversarial_substitutions(noisy_text, noise_rate)
            if 'missing' in noise_types:
                noisy_text = self.inject_missing_words(noisy_text, noise_rate)
            if 'structural' in noise_types:
                noisy_text = self.inject_structural_noise(noisy_text, noise_rate)

            noisy_texts.append(noisy_text)

        return noisy_texts


class AdversarialAttacker:
    """
    Generates adversarial examples to test model robustness.
    """

    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg
        self.random_state = np.random.RandomState(cfg.RANDOM_STATE)

    def create_adversarial_examples(
        self,
        texts: List[str],
        n_examples: int = 5
    ) -> List[str]:
        """
        Create adversarial examples by combining misleading elements.

        Args:
            texts: Original texts
            n_examples: Number of adversarial examples per text

        Returns:
            Adversarial examples
        """
        adversarial_texts = []

        misleading_phrases = [
            "free unlimited access",
            "premium enterprise solution",
            "revolutionary breakthrough technology",
            "cutting-edge innovation",
            "world-class performance",
            "industry-leading standards",
            "next-generation platform",
            "comprehensive full-stack service"
        ]

        for text in texts[:n_examples]:  # Limit to avoid too many examples
            # Create adversarial version by prepending misleading phrases
            misleading_phrase = self.random_state.choice(misleading_phrases)
            adv_text = f"{misleading_phrase} {text}"
            adversarial_texts.append(adv_text)

        return adversarial_texts


def evaluate_noise_robustness(
    cfg: ProjectConfig,
    texts: List[str],
    vectorizer: Any,
    model: Any,
    label_encoder: Any,
    noise_types: List[str] = None,
    noise_rates: List[float] = None
) -> Dict[str, Any]:
    """
    Evaluate model robustness against various types of noise.

    Args:
        cfg: Project configuration
        texts: Test text descriptions
        vectorizer: Text vectorizer
        model: Trained model
        label_encoder: Label encoder
        noise_types: Types of noise to test
        noise_rates: Rates of noise to test

    Returns:
        Robustness evaluation results
    """
    if noise_types is None:
        noise_types = ['typo', 'adversarial', 'missing', 'structural']
    if noise_rates is None:
        noise_rates = [0.05, 0.1, 0.15, 0.2]

    logger.info("Evaluating noise robustness...")

    # Get clean predictions
    X_clean = vectorizer.transform(texts)
    y_clean_pred = model.predict(X_clean)
    clean_accuracy = accuracy_score(np.zeros(len(texts)), y_clean_pred)  # Dummy labels for comparison

    robustness_results = {
        'clean_accuracy': clean_accuracy,
        'noise_analysis': {},
        'adversarial_analysis': {},
        'summary': {}
    }

    noise_injector = NoiseInjector(cfg)

    # Test different noise types and rates
    for noise_type in noise_types:
        robustness_results['noise_analysis'][noise_type] = {}

        for rate in noise_rates:
            # Create noisy dataset
            noisy_texts = noise_injector.create_noisy_dataset(
                texts, noise_types=[noise_type], noise_rate=rate
            )

            # Get predictions on noisy data
            X_noisy = vectorizer.transform(noisy_texts)
            y_noisy_pred = model.predict(X_noisy)

            # Calculate accuracy drop
            noisy_accuracy = accuracy_score(np.zeros(len(texts)), y_noisy_pred)
            accuracy_drop = clean_accuracy - noisy_accuracy

            robustness_results['noise_analysis'][noise_type][f'rate_{rate}'] = {
                'accuracy': noisy_accuracy,
                'accuracy_drop': accuracy_drop,
                'robustness_score': max(0, 1 - accuracy_drop)  # 1.0 = perfectly robust
            }

            logger.info(f"{noise_type} noise (rate={rate}): accuracy={noisy_accuracy:.4f}, drop={accuracy_drop:.4f}")

    # Test adversarial examples
    attacker = AdversarialAttacker(cfg)
    adv_texts = attacker.create_adversarial_examples(texts, n_examples=min(10, len(texts)))

    if adv_texts:
        X_adv = vectorizer.transform(adv_texts)
        y_adv_pred = model.predict(X_adv)
        adv_accuracy = accuracy_score(np.zeros(len(adv_texts)), y_adv_pred)
        adv_accuracy_drop = clean_accuracy - adv_accuracy

        robustness_results['adversarial_analysis'] = {
            'accuracy': adv_accuracy,
            'accuracy_drop': adv_accuracy_drop,
            'robustness_score': max(0, 1 - adv_accuracy_drop)
        }

        logger.info(f"Adversarial examples: accuracy={adv_accuracy:.4f}, drop={adv_accuracy_drop:.4f}")

    # Summary statistics
    all_robustness_scores = []
    for noise_type, rates_data in robustness_results['noise_analysis'].items():
        for rate_data in rates_data.values():
            all_robustness_scores.append(rate_data['robustness_score'])

    if robustness_results['adversarial_analysis']:
        all_robustness_scores.append(robustness_results['adversarial_analysis']['robustness_score'])

    robustness_results['summary'] = {
        'average_robustness_score': np.mean(all_robustness_scores),
        'min_robustness_score': np.min(all_robustness_scores),
        'max_robustness_score': np.max(all_robustness_scores),
        'robustness_std': np.std(all_robustness_scores)
    }

    logger.info(f"Average robustness score: {robustness_results['summary']['average_robustness_score']:.4f}")

    return robustness_results
