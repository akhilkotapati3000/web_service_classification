# ssl_wsc/api_client.py
import json
import logging
import random
from typing import Dict, Any, Optional, List

import pandas as pd
import requests

from .config import ProjectConfig

logger = logging.getLogger(__name__)


def fetch_api_list(cfg: ProjectConfig) -> Dict[str, Any]:
    """
    Fetch the API directory metadata from APIs.guru.
    Uses official endpoint:
    https://api.apis.guru/v2/list.json
    """
    logger.info("Fetching API list from APIs.guru...")
    response = requests.get(cfg.API_LIST_URL, timeout=60)
    response.raise_for_status()
    data = response.json()
    logger.info("Fetched %d APIs", len(data))
    return data


def _select_version(api_entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Select preferred version if available, otherwise latest version.
    """
    versions = api_entry.get("versions", {})
    if not versions:
        return None

    preferred = api_entry.get("preferred")
    if preferred and preferred in versions:
        return versions[preferred]

    # fallback: choose last sorted version
    return versions[sorted(versions.keys())[-1]]


def _safe_join(value) -> str:
    """
    Safely join list fields into a string.
    """
    if isinstance(value, list):
        return " ".join(map(str, value))
    if value is None:
        return ""
    return str(value)


def _extract_schema_features(spec: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract schema features from OpenAPI specification.
    Returns numeric features for multi-modal classification.
    """
    features = {
        "num_endpoints": 0,
        "num_paths": 0,
        "avg_path_depth": 0,
        "num_parameters": 0,
        "has_auth": 0,
        "response_complexity": 0,
        "http_methods": {"get": 0, "post": 0, "put": 0, "delete": 0, "patch": 0}
    }

    try:
        paths = spec.get("paths", {})
        if not paths:
            return features

        features["num_paths"] = len(paths)
        total_depth = 0
        total_params = 0
        total_responses = 0

        for path, methods in paths.items():
            if not isinstance(methods, dict):
                continue

            # Path depth (number of segments)
            path_depth = len([seg for seg in path.split("/") if seg])
            total_depth += path_depth

            # HTTP methods
            for method in ["get", "post", "put", "delete", "patch"]:
                if method in methods:
                    features["http_methods"][method] += 1
                    features["num_endpoints"] += 1

                    endpoint = methods[method]
                    if isinstance(endpoint, dict):
                        # Parameters
                        params = endpoint.get("parameters", [])
                        if isinstance(params, list):
                            total_params += len(params)

                        # Responses complexity
                        responses = endpoint.get("responses", {})
                        if isinstance(responses, dict):
                            total_responses += len(responses)

        # Average calculations
        if features["num_paths"] > 0:
            features["avg_path_depth"] = total_depth / features["num_paths"]

        features["num_parameters"] = total_params

        # Authentication
        security = spec.get("security", [])
        if security:
            features["has_auth"] = 1

        features["response_complexity"] = total_responses

        # Convert http_methods to separate features
        for method, count in features["http_methods"].items():
            features[f"http_{method}"] = count
        del features["http_methods"]

    except Exception as e:
        logger.warning("Error extracting schema features: %s", str(e))

    return features


def _extract_provider_features(provider: str, api_list: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract provider-level features.
    """
    features = {
        "provider_api_count": 0,
        "provider_reputation": 0.5,  # Default neutral
        "provider_category_diversity": 0
    }

    try:
        # Count APIs by this provider
        provider_apis = [k for k in api_list.keys() if k.startswith(f"{provider}:")]
        features["provider_api_count"] = len(provider_apis)

        # Category diversity (simplified)
        categories = set()
        for api_key in provider_apis[:10]:  # Sample first 10
            if api_key in api_list:
                api_entry = api_list[api_key]
                version_entry = _select_version(api_entry)
                if version_entry:
                    info = version_entry.get("info", {})
                    cats = info.get("x-apisguru-categories", [])
                    if isinstance(cats, list):
                        categories.update(cats)

        features["provider_category_diversity"] = len(categories)

        # Simple reputation score based on API count and diversity
        features["provider_reputation"] = min(1.0, (features["provider_api_count"] * 0.1 + features["provider_category_diversity"] * 0.2))

    except Exception as e:
        logger.warning("Error extracting provider features: %s", str(e))

    return features


def build_dataset(api_list: Dict[str, Any], cfg: ProjectConfig) -> pd.DataFrame:
    """
    Build dataset from APIs.guru metadata with multi-modal features.

    Output columns:
    - provider
    - api_name
    - text        (combined metadata)
    - label       (from x-apisguru-categories, if available)
    - schema_features (dict of numeric features)
    - provider_features (dict of provider-level features)
    """
    rows: List[dict] = []
    items = list(api_list.items())

    # Limit dataset size if configured
    if cfg.MAX_APIS is not None:
        random.seed(cfg.RANDOM_STATE)
        items = random.sample(items, min(cfg.MAX_APIS, len(items)))

    for full_key, api_entry in items:
        provider = full_key.split(":", 1)[0]
        api_name = full_key.split(":", 1)[1] if ":" in full_key else full_key

        version_entry = _select_version(api_entry)
        if not version_entry:
            continue

        info = version_entry.get("info", {})
        if not isinstance(info, dict):
            continue

        title = info.get("title", "")
        desc = info.get("description", "")
        tags = _safe_join(info.get("x-tags", []))
        categories = info.get("x-apisguru-categories", [])
        categories_text = _safe_join(categories)
        provider_name = info.get("x-providerName", "")
        service_name = info.get("x-serviceName", "")

        text = " ".join(
            part for part in [
                title,
                desc,
                tags,
                categories_text,
                provider_name,
                service_name,
                provider,
                api_name,
            ] if part
        )

        label = categories[0] if isinstance(categories, list) and categories else None

        # Extract multi-modal features
        schema_features = {}
        provider_features = {}

        # Schema features from OpenAPI spec
        spec = version_entry.get("swagger") or version_entry.get("openapi")
        if spec and isinstance(spec, dict):
            schema_features = _extract_schema_features(spec)

        # Provider features
        provider_features = _extract_provider_features(provider, api_list)

        rows.append({
            "provider": provider,
            "api_name": api_name,
            "text": text,
            "label": label,
            "raw_info": json.dumps(info),
            "schema_features": schema_features,
            "provider_features": provider_features,
        })

    df = pd.DataFrame(rows)
    logger.info(
        "Dataset built: %d total | %d labeled | %d unlabeled",
        len(df),
        df["label"].notna().sum(),
        df["label"].isna().sum(),
    )
    logger.info("Multi-modal features extracted: schema (%d features), provider (%d features)",
                len(schema_features) if schema_features else 0,
                len(provider_features) if provider_features else 0)
    return df
