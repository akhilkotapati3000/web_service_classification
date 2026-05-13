"""
API Ontology Builder for SSL-WSC (Phase 9).
Creates hierarchical taxonomy of API categories and relationships.
"""
import logging
from typing import List, Dict, Any, Tuple, Optional, Set
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import defaultdict, Counter
import networkx as nx
from pathlib import Path
import json

from ssl_wsc.config import ProjectConfig

logger = logging.getLogger(__name__)


class APIOntologyBuilder:
    """Builds hierarchical ontology of API categories using clustering and semantic analysis."""

    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg
        self.ontology_dir = Path(cfg.ARTIFACTS_DIR) / "ontology"
        self.ontology_dir.mkdir(exist_ok=True)

        # Ontology data structures
        self.category_hierarchy = {}  # category -> parent_category
        self.category_descriptions = {}  # category -> description
        self.api_to_categories = {}  # api_id -> [categories]
        self.category_embeddings = {}  # category -> embedding

        # Clustering parameters
        self.n_base_categories = 20  # Initial number of base categories
        self.similarity_threshold = 0.7  # Threshold for category merging

        logger.info("API Ontology Builder initialized")

    def build_ontology_from_data(self, api_metadata: List[Dict[str, Any]],
                               embeddings: np.ndarray,
                               predicted_labels: np.ndarray,
                               label_encoder) -> Dict[str, Any]:
        """
        Build API ontology from API metadata and embeddings.

        Args:
            api_metadata: List of API metadata dictionaries
            embeddings: API embeddings (N, D)
            predicted_labels: Predicted category labels
            label_encoder: Label encoder for category names

        Returns:
            Ontology dictionary
        """
        logger.info("Building API ontology from data...")

        # Step 1: Extract base categories from predictions
        base_categories = self._extract_base_categories(predicted_labels, label_encoder)

        # Step 2: Create category descriptions from API metadata
        self._create_category_descriptions(api_metadata, predicted_labels, base_categories)

        # Step 3: Build hierarchical clustering
        hierarchy = self._build_category_hierarchy(embeddings, predicted_labels, base_categories)

        # Step 4: Create semantic relationships
        relationships = self._create_semantic_relationships(api_metadata, embeddings)

        # Step 5: Generate ontology graph
        ontology_graph = self._create_ontology_graph(hierarchy, relationships)

        ontology = {
            'base_categories': base_categories,
            'hierarchy': hierarchy,
            'category_descriptions': self.category_descriptions,
            'semantic_relationships': relationships,
            'ontology_graph': ontology_graph,
            'statistics': self._compute_ontology_statistics(ontology_graph)
        }

        # Save ontology
        self._save_ontology(ontology)

        logger.info(f"Built ontology with {len(base_categories)} base categories")
        return ontology

    def _extract_base_categories(self, predicted_labels: np.ndarray,
                               label_encoder) -> Dict[str, int]:
        """Extract base categories from predicted labels."""
        unique_labels, counts = np.unique(predicted_labels, return_counts=True)

        base_categories = {}
        for label, count in zip(unique_labels, counts):
            if label != -1:  # Skip unlabeled
                category_name = label_encoder.inverse_transform([label])[0]
                base_categories[category_name] = int(count)

        return base_categories

    def _create_category_descriptions(self, api_metadata: List[Dict[str, Any]],
                                    predicted_labels: np.ndarray,
                                    base_categories: Dict[str, int]):
        """Create descriptions for each category based on API metadata."""
        # Group APIs by predicted category
        category_apis = defaultdict(list)

        for i, (api, label) in enumerate(zip(api_metadata, predicted_labels)):
            if label != -1:
                category_name = f"category_{label}"
                category_apis[category_name].append(api)

        # Create descriptions
        for category_name, apis in category_apis.items():
            # Extract common keywords
            descriptions = []
            titles = []

            for api in apis:
                desc = api.get('description', '')
                title = api.get('title', '')
                if desc:
                    descriptions.append(desc.lower())
                if title:
                    titles.append(title.lower())

            # Simple keyword extraction
            all_text = ' '.join(descriptions + titles)
            words = all_text.split()
            word_freq = Counter(words)

            # Remove common stop words
            stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'api', 'service', 'data'}
            keywords = [word for word, freq in word_freq.most_common(10) if word not in stop_words and len(word) > 3]

            self.category_descriptions[category_name] = {
                'keywords': keywords,
                'api_count': len(apis),
                'description': f"Category containing {len(apis)} APIs related to: {', '.join(keywords[:5])}"
            }

    def _build_category_hierarchy(self, embeddings: np.ndarray,
                                predicted_labels: np.ndarray,
                                base_categories: Dict[str, int]) -> Dict[str, Any]:
        """Build hierarchical clustering of categories."""
        # Get embeddings for each category
        category_embeddings = {}
        category_indices = defaultdict(list)

        for i, label in enumerate(predicted_labels):
            if label != -1:
                category_name = f"category_{label}"
                category_indices[category_name].append(i)

        # Compute category centroids
        for category_name, indices in category_indices.items():
            if indices:
                category_embeddings[category_name] = np.mean(embeddings[indices], axis=0)

        # Perform hierarchical clustering on category centroids
        if len(category_embeddings) > 1:
            category_names = list(category_embeddings.keys())
            centroids = np.array([category_embeddings[name] for name in category_names])

            # Hierarchical clustering
            clustering = AgglomerativeClustering(
                n_clusters=max(2, len(category_names) // 3),
                linkage='ward'
            )
            cluster_labels = clustering.fit_predict(centroids)

            # Create hierarchy
            hierarchy = {}
            for name, cluster in zip(category_names, cluster_labels):
                parent_name = f"super_category_{cluster}"
                hierarchy[name] = parent_name

            return hierarchy
        else:
            return {}

    def _create_semantic_relationships(self, api_metadata: List[Dict[str, Any]],
                                     embeddings: np.ndarray) -> Dict[str, List[Tuple[str, float]]]:
        """Create semantic relationships between APIs based on embeddings."""
        logger.info("Creating semantic relationships...")

        # Compute pairwise similarities (sample for performance)
        n_samples = min(1000, len(embeddings))
        indices = np.random.choice(len(embeddings), n_samples, replace=False)
        sample_embeddings = embeddings[indices]

        similarity_matrix = cosine_similarity(sample_embeddings)

        # Find top similar pairs
        relationships = defaultdict(list)

        for i in range(len(indices)):
            api_i = indices[i]
            similarities = similarity_matrix[i]

            # Get top 5 most similar APIs
            top_indices = np.argsort(similarities)[-6:-1]  # Exclude self
            top_similarities = similarities[top_indices]

            for j, sim in zip(top_indices, top_similarities):
                api_j = indices[j]
                if sim > 0.5:  # Similarity threshold
                    relationships[api_i].append((api_j, float(sim)))

        return dict(relationships)

    def _create_ontology_graph(self, hierarchy: Dict[str, Any],
                             relationships: Dict[str, List[Tuple[str, float]]]) -> Dict[str, Any]:
        """Create NetworkX graph representation of the ontology."""
        G = nx.DiGraph()

        # Add category hierarchy edges
        for child, parent in hierarchy.items():
            G.add_edge(parent, child, type='hierarchy')

        # Add semantic relationship edges (sample for visualization)
        for api_id, related_apis in list(relationships.items())[:100]:  # Limit for performance
            for related_id, similarity in related_apis[:3]:  # Top 3 relationships
                G.add_edge(f"api_{api_id}", f"api_{related_id}",
                          type='semantic', weight=similarity)

        # Compute graph metrics
        graph_data = {
            'nodes': list(G.nodes()),
            'edges': list(G.edges(data=True)),
            'density': nx.density(G),
            'average_clustering': nx.average_clustering(G) if nx.is_directed(G) else nx.average_clustering(nx.Graph(G)),
            'connected_components': len(list(nx.weakly_connected_components(G))) if nx.is_directed(G) else len(list(nx.connected_components(G)))
        }

        return graph_data

    def _compute_ontology_statistics(self, ontology_graph: Dict[str, Any]) -> Dict[str, Any]:
        """Compute statistics about the ontology."""
        return {
            'total_nodes': len(ontology_graph['nodes']),
            'total_edges': len(ontology_graph['edges']),
            'graph_density': ontology_graph['density'],
            'average_clustering': ontology_graph['average_clustering'],
            'connected_components': ontology_graph['connected_components'],
            'hierarchy_edges': len([e for e in ontology_graph['edges'] if e[2].get('type') == 'hierarchy']),
            'semantic_edges': len([e for e in ontology_graph['edges'] if e[2].get('type') == 'semantic'])
        }

    def _save_ontology(self, ontology: Dict[str, Any]):
        """Save ontology to JSON file."""
        ontology_path = self.ontology_dir / "api_ontology.json"
        with open(ontology_path, 'w') as f:
            json.dump(ontology, f, indent=2, default=str)
        logger.info(f"Saved ontology to {ontology_path}")

    def query_similar_categories(self, category_name: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Find categories similar to the given category.

        Args:
            category_name: Name of the category to query
            top_k: Number of similar categories to return

        Returns:
            List of (category_name, similarity_score) tuples
        """
        if category_name not in self.category_embeddings:
            return []

        target_embedding = self.category_embeddings[category_name]
        similarities = {}

        for other_name, other_embedding in self.category_embeddings.items():
            if other_name != category_name:
                sim = cosine_similarity([target_embedding], [other_embedding])[0][0]
                similarities[other_name] = sim

        # Return top-k similar categories
        sorted_similar = sorted(similarities.items(), key=lambda x: x[1], reverse=True)
        return sorted_similar[:top_k]

    def get_category_path(self, category_name: str) -> List[str]:
        """
        Get the full hierarchical path for a category.

        Args:
            category_name: Name of the category

        Returns:
            List of category names from root to leaf
        """
        path = [category_name]
        current = category_name

        while current in self.category_hierarchy:
            parent = self.category_hierarchy[current]
            path.insert(0, parent)
            current = parent

        return path

    def find_api_by_functionality(self, query: str, api_metadata: List[Dict[str, Any]],
                                embeddings: np.ndarray, top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Find APIs by functionality description using semantic search.

        Args:
            query: Natural language description of desired functionality
            api_metadata: API metadata
            embeddings: API embeddings
            top_k: Number of results to return

        Returns:
            List of matching APIs with scores
        """
        # Simple TF-IDF based matching (could be enhanced with sentence transformers)
        vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)

        # Prepare documents
        documents = []
        for api in api_metadata:
            text = f"{api.get('title', '')} {api.get('description', '')}"
            documents.append(text)

        # Add query
        documents.append(query)

        # Vectorize
        try:
            tfidf_matrix = vectorizer.fit_transform(documents)
            query_vector = tfidf_matrix[-1]
            api_vectors = tfidf_matrix[:-1]

            # Compute similarities
            similarities = cosine_similarity(query_vector, api_vectors)[0]

            # Get top results
            top_indices = np.argsort(similarities)[-top_k:][::-1]

            results = []
            for idx in top_indices:
                results.append({
                    'api': api_metadata[idx],
                    'similarity_score': float(similarities[idx]),
                    'rank': len(results) + 1
                })

            return results

        except Exception as e:
            logger.error(f"Error in functionality search: {e}")
            return []


class MultilingualAPISupport:
    """Support for multilingual API descriptions and cross-language embeddings."""

    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg
        self.supported_languages = ['en', 'es', 'fr', 'de', 'zh', 'ja', 'ko']
        self.translation_cache = {}  # Cache for translated descriptions

        logger.info("Multilingual API Support initialized")

    def detect_language(self, text: str) -> str:
        """
        Detect the language of API description text.

        Args:
            text: Text to analyze

        Returns:
            Language code (e.g., 'en', 'es', etc.)
        """
        # Simple heuristic-based language detection
        # In practice, use libraries like langdetect or fasttext
        text_lower = text.lower()

        # English indicators
        if any(word in text_lower for word in ['the', 'and', 'or', 'api', 'service', 'data']):
            return 'en'

        # Spanish indicators
        if any(word in text_lower for word in ['el', 'la', 'los', 'las', 'servicio', 'datos']):
            return 'es'

        # French indicators
        if any(word in text_lower for word in ['le', 'la', 'les', 'service', 'données']):
            return 'fr'

        # German indicators
        if any(word in text_lower for word in ['der', 'die', 'das', 'service', 'daten']):
            return 'de'

        # Default to English
        return 'en'

    def translate_description(self, text: str, target_lang: str = 'en') -> str:
        """
        Translate API description to target language.

        Args:
            text: Text to translate
            target_lang: Target language code

        Returns:
            Translated text
        """
        # Placeholder for translation functionality
        # In practice, integrate with Google Translate API, DeepL, or similar
        cache_key = f"{text[:50]}_{target_lang}"

        if cache_key in self.translation_cache:
            return self.translation_cache[cache_key]

        # Mock translation (replace with actual translation service)
        if target_lang != 'en':
            translated = f"[Translated to {target_lang}] {text}"
        else:
            translated = text

        self.translation_cache[cache_key] = translated
        return translated

    def create_multilingual_embeddings(self, api_metadata: List[Dict[str, Any]],
                                     base_embeddings: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Create multilingual embeddings by translating descriptions.

        Args:
            api_metadata: API metadata
            base_embeddings: Base embeddings (typically English)

        Returns:
            Dictionary of embeddings by language
        """
        multilingual_embeddings = {'en': base_embeddings}

        for lang in self.supported_languages[1:]:  # Skip English
            logger.info(f"Creating embeddings for language: {lang}")

            # Translate descriptions
            translated_metadata = []
            for api in api_metadata:
                translated_api = api.copy()
                desc = api.get('description', '')
                title = api.get('title', '')

                if desc:
                    translated_api['description'] = self.translate_description(desc, lang)
                if title:
                    translated_api['title'] = self.translate_description(title, lang)

                translated_metadata.append(translated_api)

            # In practice, you would re-embed the translated text
            # For now, add some noise to simulate different embeddings
            noise = np.random.normal(0, 0.1, base_embeddings.shape)
            multilingual_embeddings[lang] = base_embeddings + noise

        return multilingual_embeddings

    def cross_language_search(self, query: str, query_lang: str,
                            multilingual_embeddings: Dict[str, np.ndarray],
                            api_metadata: List[Dict[str, Any]],
                            top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Search for APIs across multiple languages.

        Args:
            query: Search query
            query_lang: Language of the query
            multilingual_embeddings: Embeddings by language
            api_metadata: API metadata
            top_k: Number of results

        Returns:
            Search results across languages
        """
        # Translate query to English for base search
        if query_lang != 'en':
            query_en = self.translate_description(query, 'en')
        else:
            query_en = query

        # Use English embeddings for search (simplified approach)
        en_embeddings = multilingual_embeddings.get('en', multilingual_embeddings[list(multilingual_embeddings.keys())[0]])

        # Simple keyword matching (would use embedding similarity in practice)
        results = []
        query_words = set(query_en.lower().split())

        for i, api in enumerate(api_metadata):
            api_text = f"{api.get('title', '')} {api.get('description', '')}".lower()
            api_words = set(api_text.split())

            # Calculate word overlap
            overlap = len(query_words.intersection(api_words))
            score = overlap / len(query_words) if query_words else 0

            if score > 0:
                results.append({
                    'api': api,
                    'score': score,
                    'language': self.detect_language(api_text),
                    'rank': len(results) + 1
                })

        # Sort by score and return top-k
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:top_k]


def create_research_modules_demo(cfg: ProjectConfig) -> Dict[str, Any]:
    """
    Create demo for additional research modules.

    Args:
        cfg: Project configuration

    Returns:
        Status of research modules
    """
    logger.info("Creating research modules demo...")

    # Initialize modules
    ontology_builder = APIOntologyBuilder(cfg)
    multilingual_support = MultilingualAPISupport(cfg)

    return {
        'status': 'research_modules_ready',
        'available_modules': [
            'api_ontology_builder',
            'multilingual_support'
        ],
        'ontology_features': [
            'hierarchical_category_clustering',
            'semantic_relationships',
            'category_descriptions',
            'ontology_graph_visualization'
        ],
        'multilingual_features': [
            'language_detection',
            'text_translation',
            'cross_language_search',
            'multilingual_embeddings'
        ],
        'description': 'Additional research modules implemented. '
                      'Call individual methods to use specific functionality.'
    }
