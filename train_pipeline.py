# ssl_wsc/train_pipeline.py
import logging
import os
from pathlib import Path

import joblib

from ssl_wsc.config import ProjectConfig
from ssl_wsc.api_client import fetch_api_list, build_dataset
from ssl_wsc.data_pipeline import filter_labels, make_ssl_split
from ssl_wsc.features import build_features

from ssl_wsc.ssl_models import (
    train_label_propagation,
    train_self_training,
    train_dual_teacher_self_training,
    train_gnn_graphsage,
    train_gnn_gat,
    train_gnn_gcn
)
from ssl_wsc.recommendation_system import build_api_recommendations

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def run_training(cfg: ProjectConfig | None = None) -> None:
    if cfg is None:
        cfg = ProjectConfig()

    Path(cfg.MODELS_DIR).mkdir(exist_ok=True)
    Path(cfg.ARTIFACTS_DIR).mkdir(exist_ok=True)

    # 1. Data
    api_list = fetch_api_list(cfg)
    df = build_dataset(api_list, cfg)
    df = filter_labels(df, cfg)

    # 2. Features (embeddings)
    fp = build_features(df, cfg)

    # 3. SSL split
    split = make_ssl_split(fp.X_all, fp.y_all, fp.labeled_mask, cfg)

    # 4a. Label Propagation
    lp_model = train_label_propagation(
        fp.X_all,
        split["y_ssl"],
        fp.y_all,
        split["test_idx"],
        cfg,
        fp.label_encoder,
    )

    # 4b. Advanced Self-Training (note extra train_idx argument)
    st_model = train_self_training(
        fp.X_all,
        split["y_ssl"],
        fp.y_all,
        split["test_idx"],
        cfg,
        fp.label_encoder,
        split["train_idx"],
    )

    # 4c. Dual-Teacher Self-Training
    dt_model = train_dual_teacher_self_training(
        fp.X_all,
        split["y_ssl"],
        fp.y_all,
        split["test_idx"],
        cfg,
        fp.label_encoder,
        split["train_idx"],
    )

    # 4d. Graph Neural Networks
    graphsage_model = train_gnn_graphsage(
        fp.X_all,
        split["y_ssl"],
        fp.y_all,
        split["test_idx"],
        cfg,
        fp.label_encoder,
    )

    gat_model = train_gnn_gat(
        fp.X_all,
        split["y_ssl"],
        fp.y_all,
        split["test_idx"],
        cfg,
        fp.label_encoder,
    )

    gcn_model = train_gnn_gcn(
        fp.X_all,
        split["y_ssl"],
        fp.y_all,
        split["test_idx"],
        cfg,
        fp.label_encoder,
    )

    # 4f. Ensemble Classification Engine
    if cfg.USE_ENSEMBLE:
        ensemble_model = train_ensemble_classifier(
            fp.X_all,
            split["y_ssl"],
            fp.y_all,
            split["test_idx"],
            cfg,
            fp.label_encoder,
            split["train_idx"],
        )
    else:
        ensemble_model = None

    # 4g. Build API Recommendations
    recommender = build_api_recommendations(fp.X_all, df, cfg)

    # 5. Performance & Scalability Analysis
    if cfg.MEASURE_PERFORMANCE:
        performance_report = run_comprehensive_performance_analysis(
            cfg,
            df['description'].tolist(),
            fp.vectorizer,
            st_model,  # Use self-training model for analysis
            fp.X_all[split["train_idx"]],
            split["y_ssl"][split["train_idx"]],
            fp.X_all[split["test_idx"]]
        )
        logger.info("Performance Analysis Report:\n%s", performance_report)

    # 6. Security & Noise Robustness Analysis
    if cfg.ADVERSARIAL_PERTURBATIONS:
        noise_report = evaluate_noise_robustness(
            cfg,
            df['description'].tolist()[:500],  # Use subset for efficiency
            fp.vectorizer,
            st_model,
            fp.label_encoder
        )
        logger.info("Noise Robustness Report:\n%s", noise_report)

    # 5. Save models + vectorizer + config + feature names
    models = {
        "label_propagation": lp_model,
        "self_training": st_model,
        "dual_teacher": dt_model,
        "graphsage": graphsage_model,
        "gat": gat_model,
        "gcn": gcn_model,
        "ensemble": ensemble_model,
        "recommender": recommender,
        "api_metadata": df.to_dict('records'),
        "label_encoder": fp.label_encoder,
        "vectorizer": fp.vectorizer,   # EmbeddingVectorizer
        "schema_feature_names": fp.schema_feature_names,
        "provider_feature_names": fp.provider_feature_names,
        "qos_feature_names": fp.qos_feature_names,
        "cfg": cfg,
    }

    model_path = os.path.join(cfg.MODELS_DIR, "ssl_wsc_models.joblib")
    joblib.dump(models, model_path)
    logger.info("Saved trained models to %s", model_path)


if __name__ == "__main__":
    run_training()
