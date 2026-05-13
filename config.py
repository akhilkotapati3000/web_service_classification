# ssl_wsc/config.py
from dataclasses import dataclass, field
from typing import Tuple, List

@dataclass
class ProjectConfig:
    # Data source
    API_LIST_URL: str = "https://api.apis.guru/v2/list.json"

    # Dataset
    MAX_APIS: int | None = 3000         # None = use all
    MIN_LABEL_COUNT: int = 10           # drop rare categories
    RANDOM_STATE: int = 42
    TEST_SIZE: float = 0.2
    UNLABELED_FRACTION: float = 0.7     # hide labels for SSL

    # Embeddings (Sentence-Transformers)
    SENTENCE_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"

    # (kept for compatibility; not used anymore for TF-IDF)
    TFIDF_MAX_FEATURES: int = 8000
    TFIDF_NGRAM_RANGE: Tuple[int, int] = (1, 2)

    # Label Propagation
    LP_GAMMA: float = 20.0
    LP_MAX_ITER: int = 1000

    # Self-Training (advanced pseudo-labeling)
    ST_THRESHOLD_START: float = 0.9      # initial confidence threshold
    ST_THRESHOLD_MIN: float = 0.6        # minimum allowed threshold
    ST_MAX_ITER: int = 15                # SSL iterations
    ST_MAX_NEW_PER_CLASS: int = 40       # pseudo-labeled samples per class per iter

    # Paths
    MODELS_DIR: str = "models"
    ARTIFACTS_DIR: str = "artifacts"

    # Multi-modal features
    USE_SCHEMA_FEATURES: bool = True      # Extract OpenAPI schema features
    USE_PROVIDER_FEATURES: bool = True    # Extract provider-level features

    # Logging / debug
    VERBOSE: bool = True

    # Ensemble Classification Engine
    USE_ENSEMBLE: bool = True
    ENSEMBLE_MODELS: List[str] = field(default_factory=lambda: ["logistic", "svm", "rf"])  # logistic, svm, rf, gbm
    ENSEMBLE_VOTING: str = "soft"  # soft or hard

    # Curriculum Learning Strategy
    CURRICULUM_START_THRESHOLD: float = 0.95  # Start with very high confidence
    CURRICULUM_END_THRESHOLD: float = 0.6     # End with minimum threshold
    CURRICULUM_STEPS: int = 10                 # Number of curriculum steps

    # Hybrid SSL Decision Strategy
    HYBRID_AGREEMENT_THRESHOLD: float = 0.8   # Minimum agreement confidence
    USE_GRAPH_PROPAGATION: bool = True        # Enable graph-based validation

    # Performance & Scalability Analysis
    MEASURE_PERFORMANCE: bool = True
    LOG_MEMORY_USAGE: bool = True
    LOG_TIMING: bool = True

    # Security & Noise Robustness
    NOISE_INJECTION_RATE: float = 0.1         # Fraction of samples to perturb
    ADVERSARIAL_PERTURBATIONS: bool = True    # Enable adversarial text attacks

    # Google Dataset Integration
    GOOGLE_DATASET_SEARCH_URL: str = "https://datasetsearch.research.google.com"
    GOOGLE_CLOUD_PUBLIC_DATASETS_URL: str = "https://cloud.google.com/public-datasets"
    KAGGLE_API_DATASETS_URL: str = "https://www.kaggle.com/datasets"
    USE_GOOGLE_DATASETS: bool = True          # Enable Google dataset integration
    GOOGLE_DATASET_MAX_RESULTS: int = 1000    # Maximum results to fetch
    GOOGLE_DATASET_CACHE_DIR: str = "data/google_datasets"  # Cache directory
