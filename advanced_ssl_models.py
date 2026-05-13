X_all: np.ndarray,
    y_ssl: np.ndarray,
    train_idx: np.ndarray,
    cfg: ProjectConfig,
    n_classes: int,
    text_augmenter: Optional[TextAugmenter] = None
) -> Tuple[DualTeacherModel, np.ndarray]:
    """
    Advanced Self-Training with dual-teacher model and consistency training.
    """
    rng = np.random.RandomState(cfg.RANDOM_STATE)
    y_work = y_ssl.copy()

    # Only allow pseudo-labeling inside training set
    N = X_all.shape[0]
    in_train_mask = np.zeros(N, dtype=bool)
    in_train_mask[train_idx] = True

    threshold = cfg.ST_THRESHOLD_START

    dual_teacher = DualTeacherModel(cfg)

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

        # Train dual-teacher on current labeled set
        dual_teacher.fit(X_all[labeled_idx], y_work[labeled_idx])

        # Get dual-teacher predictions on unlabeled pool
        predictions, confidences = dual_teacher.predict_agreement(X_all[unlabeled_idx], threshold)

        newly_labeled_total = 0

        # Class-balanced selection with agreement-based pseudo-labeling
        for c in range(n_classes):
            class_mask = predictions == c
            candidate_idx = np.where(class_mask)[0]
            if candidate_idx.size == 0:
                continue

            # Sort candidates of this class by confidence descending
            sort_order = np.argsort(-confidences[candidate_idx])
            candidate_idx = candidate_idx[sort_order]

            # Pick top-k for this class
            k = min(cfg.ST_MAX_NEW_PER_CLASS, candidate_idx.size)
            chosen_local = candidate_idx[:k]

            chosen_global_idx = unlabeled_idx[chosen_local]

            # Apply consistency check if augmenter available
            if text_augmenter is not None:
                consistent_predictions = _check_consistency(
                    dual_teacher, chosen_global_idx, X_all, text_augmenter, cfg
                )
                chosen_global_idx = chosen_global_idx[consistent_predictions]

            y_work[chosen_global_idx] = c
            newly_labeled_total += len(chosen_global_idx)

        logger.info(
            "ST iter %d: pseudo-labeled %d new samples with dual-teacher agreement",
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
        "Final Dual-Teacher Self-Training fit on %d labeled samples.", len(final_labeled_idx)
    )
    dual_teacher.fit(X_all[final_labeled_idx], y_work[final_labeled_idx])

    return dual_teacher, y_work
=======
def _advanced_self_training_loop_dual_teacher(
    X_all: np.ndarray,
    y_ssl: np.ndarray,
    train_idx: np.ndarray,
    cfg: ProjectConfig,
    n_classes: int,
    text_augmenter: Optional[TextAugmenter] = None,
    label_propagation_model: Optional[Any] = None
) -> Tuple[DualTeacherModel, np.ndarray]:
    """
    Advanced Self-Training with Hybrid SSL Decision Strategy:
    - Dual-teacher model (classifier agreement)
    - Graph-based label propagation validation
    - Only accepts pseudo-labels when both classifier and graph agree
    """
    rng = np.random.RandomState(cfg.RANDOM_STATE)
    y_work = y_ssl.copy()

    # Only allow pseudo-labeling inside training set
    N = X_all.shape[0]
    in_train_mask = np.zeros(N, dtype=bool)
    in_train_mask[train_idx] = True

    threshold = cfg.ST_THRESHOLD_START

    dual_teacher = DualTeacherModel(cfg)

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

        # Train dual-teacher on current labeled set
        dual_teacher.fit(X_all[labeled_idx], y_work[labeled_idx])

        # Get dual-teacher predictions on unlabeled pool
        dt_predictions, dt_confidences = dual_teacher.predict_agreement(X_all[unlabeled_idx], threshold)

        # Get graph propagation predictions if available
        if cfg.USE_GRAPH_PROPAGATION and label_propagation_model is not None:
            # Update label propagation with current labeled data
            y_ssl_current = y_work.copy()
            label_propagation_model.fit(X_all, y_ssl_current)
            lp_predictions = label_propagation_model.predict(X_all[unlabeled_idx])
            lp_confidences = np.ones(len(lp_predictions)) * 0.9  # Assume high confidence for LP
        else:
            lp_predictions = dt_predictions
            lp_confidences = dt_confidences

        # Hybrid decision: Only accept when classifier and graph agree
        agreement_mask = (dt_predictions == lp_predictions) & (dt_predictions != -1) & (lp_predictions != -1)
        final_predictions = np.full(len(unlabeled_idx), -1, dtype=int)
        final_predictions[agreement_mask] = dt_predictions[agreement_mask]
        final_confidences = np.zeros(len(unlabeled_idx))
        final_confidences[agreement_mask] = (dt_confidences[agreement_mask] + lp_confidences[agreement_mask]) / 2

        newly_labeled_total = 0

        # Class-balanced selection with hybrid agreement
        for c in range(n_classes):
            class_mask = final_predictions == c
            candidate_idx = np.where(class_mask)[0]
            if candidate_idx.size == 0:
                continue

            # Sort candidates of this class by confidence descending
            sort_order = np.argsort(-final_confidences[candidate_idx])
            candidate_idx = candidate_idx[sort_order]

            # Pick top-k for this class
            k = min(cfg.ST_MAX_NEW_PER_CLASS, candidate_idx.size)
            chosen_local = candidate_idx[:k]

            chosen_global_idx = unlabeled_idx[chosen_local]

            # Apply consistency check if augmenter available
            if text_augmenter is not None:
                consistent_predictions = _check_consistency(
                    dual_teacher, chosen_global_idx, X_all, text_augmenter, cfg
                )
                chosen_global_idx = chosen_global_idx[consistent_predictions]

            y_work[chosen_global_idx] = c
            newly_labeled_total += len(chosen_global_idx)

        logger.info(
            "ST iter %d: pseudo-labeled %d new samples with hybrid SSL agreement",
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
        "Final Hybrid SSL Self-Training fit on %d labeled samples.", len(final_labeled_idx)
    )
    dual_teacher.fit(X_all[final_labeled_idx], y_work[final_labeled_idx])

    return dual_teacher, y_work
