 # ssl_wsc/features.py
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from .config import ProjectConfig

logger = logging.getLogger(__name__)


class EmbeddingVectorizer:
    """
    Wrapper around SentenceTransformer model so that:
    - It can be used like a 'vectorizer' with .transform()
    - It can be safely saved/loaded (we only store model_name,
      and reload the actual model on unpickle).
    """

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._load_model()

    def _load_model(self):
        from sentence_transformers import SentenceTransformer
        import torch
        logger.info("Loading sentence-transformer model: %s", self.model_name)
        # Set default device to CPU to avoid meta tensor issues
        original_device = torch.get_default_device()
        torch.set_default_device(torch.device('cpu'))
        try:
            self._model = SentenceTransformer(self.model_name)
        finally:
            torch.set_default_device(original_device)

    def transform(self, texts: list[str]) -> np.ndarray:
        # Returns dense embeddings (N x D)
        return self._model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        )

    # Make it joblib/pickle friendly (store only model_name)
    def __getstate__(self):
        return {"model_name": self.model_name}

    def __setstate__(self, state):
        self.model_name = state["model_name"]
        self._load_model()


@dataclass
class FeaturePack:
    X_all: np.ndarray              # dense embeddings + numeric features (N x D)
    y_all: np.ndarray              # int labels or -1
    y_original: np.ndarray         # original string labels (or None)
    label_encoder: LabelEncoder
    vectorizer: EmbeddingVectorizer
    labeled_mask: np.ndarray       # bool array
    schema_feature_names: list[str]  # names of schema features
    provider_feature_names: list[str]  # names of provider features
    qos_feature_names: list[str]   # names of QoS features


def _extract_numeric_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str], list[str], list[str]]:
    """
    Extract and concatenate numeric features from schema, provider, and QoS features.
    Returns: (feature_matrix, schema_names, provider_names, qos_names)
    """
    schema_features = []
    provider_features = []
    qos_features = []

    # Collect all schema feature names
    schema_names = set()
    for features in df["schema_features"]:
        if isinstance(features, dict):
            schema_names.update(features.keys())

    # Collect all provider feature names
    provider_names = set()
    for features in df["provider_features"]:
        if isinstance(features, dict):
            provider_names.update(features.keys())

    # Collect all QoS feature names
    qos_names = set()
    if "qos_features" in df.columns:
        for features in df["qos_features"]:
            if isinstance(features, dict):
                qos_names.update(features.keys())

    schema_names = sorted(list(schema_names))
    provider_names = sorted(list(provider_names))
    qos_names = sorted(list(qos_names))

    # Build feature matrix
    for idx, row in df.iterrows():
        # Schema features
        schema_row = []
        for name in schema_names:
            value = row["schema_features"].get(name, 0) if isinstance(row["schema_features"], dict) else 0
            schema_row.append(float(value))
        schema_features.append(schema_row)

        # Provider features
        provider_row = []
        for name in provider_names:
            value = row["provider_features"].get(name, 0) if isinstance(row["provider_features"], dict) else 0
            provider_row.append(float(value))
        provider_features.append(provider_row)

        # QoS features
        qos_row = []
        for name in qos_names:
            if "qos_features" in df.columns and isinstance(row.get("qos_features"), dict):
                value = row["qos_features"].get(name, 0)
            else:
                value = 0
            qos_row.append(float(value))
        qos_features.append(qos_row)

    # Combine all features
    feature_arrays = []
    if schema_features:
        feature_arrays.append(np.array(schema_features))
    if provider_features:
        feature_arrays.append(np.array(provider_features))
    if qos_features and any(qos_features):
        feature_arrays.append(np.array(qos_features))

    if feature_arrays:
        numeric_features = np.hstack(feature_arrays)
    else:
        numeric_features = np.empty((len(df), 0))

    return numeric_features, schema_names, provider_names, qos_names


def build_features(df: pd.DataFrame, cfg: ProjectConfig) -> FeaturePack:
    texts = df["text"].astype(str).tolist()

    # Build embeddings
    embedder = EmbeddingVectorizer(cfg.SENTENCE_MODEL_NAME)
    logger.info("Encoding %d texts into sentence embeddings ...", len(texts))
    X_embeddings = embedder.transform(texts)   # shape: (N, D)

    # Extract numeric features
    logger.info("Extracting multi-modal numeric features ...")
    X_numeric, schema_names, provider_names, qos_names = _extract_numeric_features(df)

    # Concatenate embeddings with numeric features
    if X_numeric.shape[1] > 0:
        X_all = np.hstack([X_embeddings, X_numeric])
        logger.info("Combined features: embeddings %s + numeric %s = %s",
                    X_embeddings.shape, X_numeric.shape, X_all.shape)
    else:
        X_all = X_embeddings
        logger.info("No numeric features found, using embeddings only: %s", X_all.shape)

    # Encode labels
    y_original = df["label"].to_numpy()
    labeled_mask = ~pd.isna(y_original)

    le = LabelEncoder()
    if labeled_mask.sum() == 0:
        raise RuntimeError("No labeled data after filtering!")

    le.fit(y_original[labeled_mask])

    y_all = np.full(shape=len(df), fill_value=-1, dtype=int)
    y_all[labeled_mask] = le.transform(y_original[labeled_mask])

    logger.info(
        "Final feature matrix: %s | labeled: %d | unlabeled: %d",
        X_all.shape,
        labeled_mask.sum(),
        (~labeled_mask).sum(),
    )
    logger.info("Schema features: %d | Provider features: %d",
                len(schema_names), len(provider_names))

    return FeaturePack(
        X_all=X_all,
        y_all=y_all,
        y_original=y_original,
        label_encoder=le,
        vectorizer=embedder,
        labeled_mask=labeled_mask,
        schema_feature_names=schema_names,
        provider_feature_names=provider_names,
        qos_feature_names=qos_names,
    )
