"""
API Recommendation System using k-NN search in embedding space.
Provides similar API recommendations based on semantic similarity.
"""
import logging
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_similarity

from ssl_wsc.config import ProjectConfig

logger = logging.getLogger(__name__)


class APIRecommender:
    """API recommendation system using embedding-based similarity."""

    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg
        self.api_embeddings = None
        self.api_metadata = None
        self.nn_model = None
        self.is_trained = False

    def fit(self, api_embeddings: np.ndarray, api_metadata: List[Dict[str, Any]]):
        """
        Train the recommendation system.

        Args:
            api_embeddings: (N, D) array of API embeddings
            api_metadata: List of API metadata dictionaries
        """
        logger.info("Training API recommender with %d APIs", len(api_metadata))

        self.api_embeddings = api_embeddings
        self.api_metadata = api_metadata

        # Build k-NN model for efficient similarity search
        self.nn_model = NearestNeighbors(
            n_neighbors=min(10, len(api_embeddings)),
            metric='cosine',
            algorithm='auto'
        )
        self.nn_model.fit(api_embeddings)
        self.is_trained = True

        logger.info("API recommender trained successfully")

    def recommend_similar(self, query_embedding: np.ndarray, top_k: int = 5,
                         exclude_indices: Optional[List[int]] = None) -> List[Dict[str, Any]]:
        """
        Recommend similar APIs based on embedding similarity.

        Args:
            query_embedding: (D,) or (1, D) embedding vector
            top_k: Number of recommendations to return
            exclude_indices: Indices to exclude from recommendations

        Returns:
            List of recommended APIs with similarity scores
        """
        if not self.is_trained:
            logger.warning("Recommender not trained, returning empty recommendations")
            return []

        # Ensure query_embedding is 2D
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        # Find k nearest neighbors
        distances, indices = self.nn_model.kneighbors(
            query_embedding,
            n_neighbors=min(top_k + (len(exclude_indices) if exclude_indices else 0), len(self.api_embeddings))
        )

        # Flatten results (take first row since we have one query)
        distances = distances[0]
        indices = indices[0]

        # Filter out excluded indices
        if exclude_indices:
            mask = np.isin(indices, exclude_indices, invert=True)
            indices = indices[mask]
            distances = distances[mask]

        # Take top_k after filtering
        indices = indices[:top_k]
        distances = distances[:top_k]

        # Convert distances to similarities (cosine similarity = 1 - cosine distance)
        similarities = 1 - distances

        # Build recommendations
        recommendations = []
        for idx, similarity in zip(indices, similarities):
            api_info = self.api_metadata[idx].copy()
            api_info['similarity_score'] = float(similarity)
            api_info['rank'] = len(recommendations) + 1
            recommendations.append(api_info)

        return recommendations

    def recommend_by_category(self, category: str, top_k: int = 5,
                            exclude_api_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        Recommend APIs from the same category.

        Args:
            category: Target category
            top_k: Number of recommendations
            exclude_api_ids: API IDs to exclude

        Returns:
            List of recommended APIs
        """
        if not self.is_trained:
            return []

        # Find APIs in the same category
        category_apis = []
        for i, api in enumerate(self.api_metadata):
            if api.get('category') == category:
                if exclude_api_ids and api.get('id') in exclude_api_ids:
                    continue
                category_apis.append((i, api))

        # Sort by some relevance score (could be based on popularity, ratings, etc.)
        # For now, just return first top_k
        recommendations = []
        for i, (idx, api) in enumerate(category_apis[:top_k]):
            api_info = api.copy()
            api_info['similarity_score'] = 1.0  # Same category
            api_info['rank'] = i + 1
            recommendations.append(api_info)

        return recommendations

    def get_api_info(self, api_id: str) -> Optional[Dict[str, Any]]:
        """Get metadata for a specific API by ID."""
        for api in self.api_metadata:
            if api.get('id') == api_id:
                return api
        return None

    def get_popular_apis(self, top_k: int = 5, category: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Get most popular APIs (based on available metrics).

        Args:
            top_k: Number of APIs to return
            category: Filter by category (optional)

        Returns:
            List of popular APIs
        """
        if not self.is_trained:
            return []

        # Filter by category if specified
        apis = self.api_metadata
        if category:
            apis = [api for api in apis if api.get('category') == category]

        # Sort by some popularity metric (number of endpoints, provider reputation, etc.)
        # For now, use number of endpoints as proxy for popularity
        sorted_apis = sorted(
            apis,
            key=lambda x: x.get('num_endpoints', 0),
            reverse=True
        )

        recommendations = []
        for i, api in enumerate(sorted_apis[:top_k]):
            api_info = api.copy()
            api_info['popularity_rank'] = i + 1
            recommendations.append(api_info)

        return recommendations


def build_api_recommendations(
    api_embeddings: np.ndarray,
    api_metadata: List[Dict[str, Any]],
    cfg: ProjectConfig
) -> APIRecommender:
    """
    Build and train API recommendation system.

    Args:
        api_embeddings: API embeddings matrix
        api_metadata: API metadata list
        cfg: Configuration

    Returns:
        Trained API recommender
    """
    recommender = APIRecommender(cfg)
    recommender.fit(api_embeddings, api_metadata)
    return recommender


def get_recommendations_for_text(
    text: str,
    vectorizer: Any,
    recommender: APIRecommender,
    top_k: int = 5
) -> Dict[str, Any]:
    """
    Get API recommendations for a text query.

    Args:
        text: Input text
        vectorizer: Text vectorizer
        recommender: Trained recommender
        top_k: Number of recommendations

    Returns:
        Dictionary with recommendations and metadata
    """
    # Get embedding for the text
    text_embedding = vectorizer.transform([text])

    # Get similar APIs
    similar_apis = recommender.recommend_similar(text_embedding, top_k=top_k)

    return {
        'query_text': text,
        'recommendations': similar_apis,
        'total_recommendations': len(similar_apis)
    }


def get_recommendations_for_api(
    api_id: str,
    recommender: APIRecommender,
    top_k: int = 5
) -> Dict[str, Any]:
    """
    Get recommendations similar to a specific API.

    Args:
        api_id: API identifier
        recommender: Trained recommender
        top_k: Number of recommendations

    Returns:
        Dictionary with recommendations
    """
    # Get the API's metadata and embedding
    api_info = recommender.get_api_info(api_id)
    if not api_info:
        return {
            'api_id': api_id,
            'error': 'API not found',
            'recommendations': []
        }

    # Find the embedding index
    api_idx = None
    for i, api in enumerate(recommender.api_metadata):
        if api.get('id') == api_id:
            api_idx = i
            break

    if api_idx is None:
        return {
            'api_id': api_id,
            'error': 'API embedding not found',
            'recommendations': []
        }

    # Get similar APIs (excluding the query API)
    api_embedding = recommender.api_embeddings[api_idx:api_idx+1]
    similar_apis = recommender.recommend_similar(
        api_embedding,
        top_k=top_k,
        exclude_indices=[api_idx]
    )

    return {
        'query_api': api_info,
        'recommendations': similar_apis,
        'total_recommendations': len(similar_apis)
    }
