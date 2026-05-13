# ssl_wsc/data_pipeline.py
import logging
from typing import Dict, Any

import numpy as np
import pandas as pd

from ssl_wsc.config import ProjectConfig

logger = logging.getLogger(__name__)


def filter_labels(df: pd.DataFrame, cfg: ProjectConfig) -> pd.DataFrame:
    """
    Remove categories with very few samples.
    Improves model stability and accuracy.
    """
    labeled_df = df[df["label"].notna()]

    if labeled_df.empty:
        logger.warning("No labeled data found.")
        return df

    label_counts = labeled_df["label"].value_counts()
    valid_labels = label_counts[label_counts >= cfg.MIN_LABEL_COUNT].index

    filtered_df = df[
        df["label"].isin(valid_labels) | df["label"].isna()
    ].reset_index(drop=True)

    logger.info(
        "Label filtering complete: %d labels kept, dataset size = %d",
        len(valid_labels),
        len(filtered_df),
    )
    return filtered_df


def make_ssl_split(
    X_all,
    y_all: np.ndarray,
    labeled_mask: np.ndarray,
    cfg: ProjectConfig,
) -> Dict[str, Any]:
    """
    Create train/test split and hide a fraction of labels
    for semi-supervised learning.
    """
    from sklearn.model_selection import train_test_split

    indices = np.arange(len(y_all))
    labeled_indices = indices[labeled_mask]

    y_labeled = y_all[labeled_mask]

    (
        _,
        _,
        train_idx,
        test_idx,
    ) = train_test_split(
        labeled_indices,
        labeled_indices,
        test_size=cfg.TEST_SIZE,
        random_state=cfg.RANDOM_STATE,
        stratify=y_labeled,
    )

    # Create SSL labels
    y_ssl = y_all.copy()
    rng = np.random.RandomState(cfg.RANDOM_STATE)

    hide_count = int(len(train_idx) * cfg.UNLABELED_FRACTION)
    if hide_count > 0:
        hidden = rng.choice(train_idx, hide_count, replace=False)
        y_ssl[hidden] = -1

    logger.info(
        "SSL split: Train labeled=%d (hid %d), Test labeled=%d",
        len(train_idx),
        hide_count,
        len(test_idx),
    )

    return {
        "train_idx": train_idx,
        "test_idx": test_idx,
        "y_ssl": y_ssl,
    }
