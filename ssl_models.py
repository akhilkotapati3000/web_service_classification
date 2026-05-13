def _basic_self_training_loop(
    X_all: np.ndarray,
    y_ssl: np.ndarray,
    train_idx: np.ndarray,
    cfg: ProjectConfig,
    n_classes: int,
) -> Tuple[LogisticRegression, np.ndarray]:
    """
    Custom pseudo-labeling:
    - Trains a LogisticRegression on currently labeled data.
    - Predicts on unlabeled training points.
    - For each class, picks up to ST_MAX_NEW_PER_CLASS most confident samples
      above a dynamic threshold.
    - Adds them to labeled set, lowers threshold gradually.
    """
    rng = np.random.RandomState(cfg.RANDOM_STATE)
    y_work = y_ssl.copy()

    # Only allow pseudo-labeling inside training set
    N = X_all.shape[0]
    in_train_mask = np.zeros(N, dtype=bool)
    in_train_mask[train_idx] = True

    threshold = cfg.ST_THRESHOLD_START

    clf = LogisticRegression(
        max_iter=1000,
        n_jobs=-1,
        class_weight="balanced",
        multi_class="auto",
    )

    for it in range(cfg.ST_MAX_ITER):
        labeled_mask = (y_work != -1) & in_train_mask
        unlabeled_mask = (y_work == -1) & in_train_mask

        labeled_idx = np.where(labeled_mask)[0]
        unlabeled_idx = np.where(unlabeled_mask)[0]

        if len(labeled_idx) == 0 or len(unlabeled_idx) == 0:
            logger.info("ST iter %d: no labeled/unlabeled left, stopping.", it)
            break

        logger.info(
            "ST iter %d: labeled=%d, unlabeled=%d, threshold=%.3f",
            it,
            len(labeled_idx),
            len(unlabeled_idx),
            threshold,
        )

        # Train on current labeled set
        clf.fit(X_all[labeled_idx], y_work[labeled_idx])

        # Predict probabilities on unlabeled pool
        probs = clf.predict_proba(X_all[unlabeled_idx])
        preds = np.argmax(probs, axis=1)
        max_conf = probs.max(axis=1)

        newly_labeled_total = 0

        # Class-balanced selection
        for c in range(n_classes):
            class_mask = preds == c
            candidate_idx = np.where(class_mask & (max_conf >= threshold))[0]
            if candidate_idx.size == 0:
                continue

            # Sort candidates of this class by confidence descending
            sort_order = np.argsort(-max_conf[candidate_idx])
            candidate_idx = candidate_idx[sort_order]

            # Pick top-k for this class
            k = min(cfg.ST_MAX_NEW_PER_CLASS, candidate_idx.size)
            chosen_local = candidate_idx[:k]

            chosen_global_idx = unlabeled_idx[chosen_local]

            y_work[chosen_global_idx] = c
            newly_labeled_total += k

        logger.info(
            "ST iter %d: pseudo-labeled %d new samples",
            it,
            newly_labeled_total,
        )

        if newly_labeled_total == 0:
            # If nothing new was added, relax threshold once
            if threshold > cfg.ST_THRESHOLD_MIN:
                threshold = max(cfg.ST_THRESHOLD_MIN, threshold - 0.05)
                logger.info(
                    "No new samples; relaxing threshold to %.3f and continuing",
                    threshold,
                )
                continue
            else:
                logger.info("Threshold at minimum and no new labels; stopping ST.")
                break

        # Slightly relax threshold for next iteration
        if threshold > cfg.ST_THRESHOLD_MIN:
            threshold = max(cfg.ST_THRESHOLD_MIN, threshold - 0.02)

    # Final fit on all labeled data (train set + pseudo-labeled inside train)
    final_labeled_idx = np.where((y_work != -1) & in_train_mask)[0]
    logger.info(
        "Final Self-Training fit on %d labeled samples.", len(final_labeled_idx)
    )
    clf.fit(X_all[final_labeled_idx], y_work[final_labeled_idx])

    return clf, y_work
=======
def _advanced_self_training_loop(
    X_all: np.ndarray,
    y_ssl: np.ndarray,
    train_idx: np.ndarray,
    cfg: ProjectConfig,
    n_classes: int,
) -> Tuple[LogisticRegression, np.ndarray]:
    """
    Custom pseudo-labeling with Curriculum Learning Strategy:
    - Starts with very high-confidence samples (easy examples)
    - Gradually relaxes threshold to include harder examples
    - Trains a LogisticRegression on currently labeled data.
    - Predicts on unlabeled training points.
    - For each class, picks up to ST_MAX_NEW_PER_CLASS most confident samples
      above a dynamic threshold.
    - Adds them to labeled set, lowers threshold gradually.
    """
    rng = np.random.RandomState(cfg.RANDOM_STATE)
    y_work = y_ssl.copy()

    # Only allow pseudo-labeling inside training set
    N = X_all.shape[0]
    in_train_mask = np.zeros(N, dtype=bool)
    in_train_mask[train_idx] = True

    # Curriculum Learning: Start with very high confidence, gradually decrease
    threshold_range = np.linspace(
        cfg.CURRICULUM_START_THRESHOLD,
        cfg.CURRICULUM_END_THRESHOLD,
        cfg.CURRICULUM_STEPS
    )

    clf = LogisticRegression(
        max_iter=1000,
        n_jobs=-1,
        class_weight="balanced",
        multi_class="auto",
    )

    curriculum_step = 0

    for it in range(cfg.ST_MAX_ITER):
        labeled_mask = (y_work != -1) & in_train_mask
        unlabeled_mask = (y_work == -1) & in_train_mask

        labeled_idx = np.where(labeled_mask)[0]
        unlabeled_idx = np.where(unlabeled_mask)[0]

        if len(labeled_idx) == 0 or len(unlabeled_idx) == 0:
            logger.info("ST iter %d: no labeled/unlabeled left, stopping.", it)
            break

        # Curriculum threshold: start strict, gradually relax
        if curriculum_step < len(threshold_range):
            threshold = threshold_range[curriculum_step]
            curriculum_step += 1
        else:
            threshold = cfg.ST_THRESHOLD_MIN

        logger.info(
            "ST iter %d: labeled=%d, unlabeled=%d, threshold=%.3f (curriculum step %d/%d)",
            it,
            len(labeled_idx),
            len(unlabeled_idx),
            threshold,
            min(curriculum_step, len(threshold_range)),
            len(threshold_range)
        )

        # Train on current labeled set
        clf.fit(X_all[labeled_idx], y_work[labeled_idx])

        # Predict probabilities on unlabeled pool
        probs = clf.predict_proba(X_all[unlabeled_idx])
        preds = np.argmax(probs, axis=1)
        max_conf = probs.max(axis=1)

        newly_labeled_total = 0

        # Class-balanced selection
        for c in range(n_classes):
            class_mask = preds == c
            candidate_idx = np.where(class_mask & (max_conf >= threshold))[0]
            if candidate_idx.size == 0:
                continue

            # Sort candidates of this class by confidence descending
            sort_order = np.argsort(-max_conf[candidate_idx])
            candidate_idx = candidate_idx[sort_order]

            # Pick top-k for this class
            k = min(cfg.ST_MAX_NEW_PER_CLASS, candidate_idx.size)
            chosen_local = candidate_idx[:k]

            chosen_global_idx = unlabeled_idx[chosen_local]

            y_work[chosen_global_idx] = c
            newly_labeled_total += k

        logger.info(
            "ST iter %d: pseudo-labeled %d new samples",
            it,
            newly_labeled_total,
        )

        if newly_labeled_total == 0:
            # If nothing new was added, relax threshold once
            if threshold > cfg.ST_THRESHOLD_MIN:
                threshold = max(cfg.ST_THRESHOLD_MIN, threshold - 0.05)
                logger.info(
                    "No new samples; relaxing threshold to %.3f and continuing",
                    threshold,
                )
                continue
            else:
                logger.info("Threshold at minimum and no new labels; stopping ST.")
                break

        # Slightly relax threshold for next iteration (fallback)
        if threshold > cfg.ST_THRESHOLD_MIN:
            threshold = max(cfg.ST_THRESHOLD_MIN, threshold - 0.02)

    # Final fit on all labeled data (train set + pseudo-labeled inside train)
    final_labeled_idx = np.where((y_work != -1) & in_train_mask)[0]
    logger.info(
        "Final Self-Training fit on %d labeled samples.", len(final_labeled_idx)
    )
    clf.fit(X_all[final_labeled_idx], y_work[final_labeled_idx])

    return clf, y_work
