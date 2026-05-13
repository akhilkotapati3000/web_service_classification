# ssl_wsc/search_engine.py
import logging
import requests
import json
from typing import Dict, Any, List, Optional
from ssl_wsc.config import ProjectConfig
from duckduckgo_search import DDGS
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

logger = logging.getLogger(__name__)


def search_web(query: str, num_results: int = 5) -> List[Dict[str, str]]:
    """
    Search the web for a given query and return formatted results.

    Args:
        query: The search query string
        num_results: Number of results to return (default: 5)

    Returns:
        List of dictionaries containing search results with keys: title, link, snippet
    """
    try:
        # Get SerpAPI key from environment
        serpapi_key = os.getenv('SERPAPI_API_KEY')
        if not serpapi_key:
            logger.warning("SERPAPI_API_KEY not found, falling back to Google search URL")
            return [{"title": "Search on Google", "link": f"https://www.google.com/search?q={query.replace(' ', '+')}", "snippet": "Click to search on Google"}]

        # Perform search using SerpAPI
        params = {
            "engine": "google",
            "q": query,
            "api_key": serpapi_key,
            "num": num_results,
            "hl": "en",  # Language: English
            "gl": "us"   # Country: US
        }

        response = requests.get("https://serpapi.com/search", params=params)
        results = response.json()

        # Extract organic results
        organic_results = results.get("organic_results", [])

        # Format results for display
        formatted_results = []
        for result in organic_results[:num_results]:
            formatted_results.append({
                "title": result.get("title", ""),
                "link": result.get("link", ""),
                "snippet": result.get("snippet", "")[:150] + "..." if result.get("snippet") else ""
            })

        return formatted_results if formatted_results else [{"title": "No results found", "link": "", "snippet": "Try a different search query"}]

    except Exception as e:
        logger.error(f"Error fetching search results: {e}")
        # Fallback to Google search URL
        return [{"title": "Search on Google", "link": f"https://www.google.com/search?q={query.replace(' ', '+')}", "snippet": "Click to search on Google"}]


class BotResponse:
    """Generates bot responses with search results based on user intent"""

    def __init__(self, cfg: ProjectConfig | None = None):
        self.cfg = cfg or ProjectConfig()

    def generate_response(self, text: str, intent: str, confidence: float) -> Dict[str, Any]:
        """
        Generate a comprehensive bot response including text response and search results
        """
        # Generate text response based on intent
        response_text = self._generate_text_response(text, intent, confidence)

        # Generate search results (mock implementation for now)
        search_results = self._generate_search_results(text, intent)

        return {
            'response': response_text,
            'search_results': search_results
        }

    def _generate_text_response(self, text: str, intent: str, confidence: float) -> str:
        """Generate text response based on intent"""
        confidence_level = "high" if confidence > 0.8 else "medium" if confidence > 0.6 else "low"

        base_responses = {
            "shopping": f"I understand you're looking to shop. Based on your query '{text}', I can help you find relevant products or services.",
            "booking": f"I see you want to make a booking. For '{text}', I can assist with reservations and scheduling.",
            "search": f"You're searching for information about '{text}'. I'll help you find what you need.",
            "information": f"You seem to be seeking information about '{text}'. I can provide details and explanations.",
            "entertainment": f"Looks like you're interested in entertainment related to '{text}'. I can suggest options and recommendations.",
            "food": f"You're asking about food or dining related to '{text}'. I can help with restaurant recommendations and recipes.",
            "travel": f"I understand you have travel-related questions about '{text}'. I can provide travel information and tips.",
            "health": f"For health-related queries about '{text}', I can provide general information and wellness tips.",
            "finance": f"You're inquiring about financial matters related to '{text}'. I can offer general financial guidance.",
            "education": f"You're looking for educational content about '{text}'. I can suggest learning resources.",
            "technology": f"Your query about '{text}' seems technology-related. I can provide tech information and recommendations.",
            "other": f"I understand your query about '{text}'. I'll do my best to assist you."
        }

        response = base_responses.get(intent, f"I understand your query about '{text}'. How can I help you?")

        # Add confidence note if low
        if confidence_level == "low":
            response += f"\n\nNote: I'm {confidence_level} confidence about understanding your intent, so please provide more details if needed."

        return response

    def _generate_search_results(self, text: str, intent: str) -> List[Dict[str, str]]:
        """Fetch Google search results using SerpAPI"""
        try:
            # Build search query
            search_query = self._build_search_query(text, intent)

            # Get SerpAPI key from environment
            serpapi_key = os.getenv('SERPAPI_API_KEY')
            if not serpapi_key:
                logger.warning("SERPAPI_API_KEY not found, falling back to Google search URL")
                return [{"title": "Search on Google", "link": f"https://www.google.com/search?q={search_query.replace(' ', '+')}", "snippet": "Click to search on Google"}]

            # Perform search using SerpAPI
            params = {
                "engine": "google",
                "q": search_query,
                "api_key": serpapi_key,
                "num": 5,  # Number of results
                "hl": "en",  # Language: English
                "gl": "us"   # Country: US
            }

            response = requests.get("https://serpapi.com/search", params=params)
            results = response.json()

            # Extract organic results
            organic_results = results.get("organic_results", [])

            # Format results for display
            formatted_results = []
            for result in organic_results[:3]:  # Limit to top 3
                formatted_results.append({
                    "title": result.get("title", ""),
                    "link": result.get("link", ""),
                    "snippet": result.get("snippet", "")[:150] + "..." if result.get("snippet") else ""
                })

            return formatted_results if formatted_results else [{"title": "No results found", "link": "", "snippet": "Try a different search query"}]

        except Exception as e:
            logger.error(f"Error fetching search results: {e}")
            # Fallback to Google search URL
            return [{"title": "Search on Google", "link": f"https://www.google.com/search?q={text.replace(' ', '+')}", "snippet": "Click to search on Google"}]

    def _build_search_query(self, text: str, intent: str) -> str:
        """Build optimized search query based on intent"""
        # Add intent-specific keywords to improve search relevance
        intent_keywords = {
            "shopping": "products price comparison reviews",
            "booking": "reservations booking deals",
            "search": "information facts details",
            "information": "explanation facts details",
            "entertainment": "movies shows reviews ratings",
            "food": "restaurants recipes delivery",
            "travel": "destinations guides deals",
            "health": "tips wellness medical",
            "finance": "investment banking loans",
            "education": "courses tutorials learning",
            "technology": "gadgets software tutorials",
            "other": ""
        }

        keywords = intent_keywords.get(intent, "")
        if keywords:
            return f"{text} {keywords}"
        return text

    def _get_fallback_results(self, text: str, intent: str) -> List[str]:
        """Fallback mock results when real search fails"""
        mock_results = {
            "shopping": [
                f"Top products related to '{text}' on popular e-commerce sites",
                f"Price comparison for '{text}' across different retailers",
                f"Customer reviews for '{text}' products"
            ],
            "booking": [
                f"Available bookings for '{text}' on major platforms",
                f"Best deals for '{text}' reservations",
                f"Booking tips and recommendations for '{text}'"
            ],
            "search": [
                f"Comprehensive information about '{text}'",
                f"Latest updates and news on '{text}'",
                f"Related topics and additional resources for '{text}'"
            ],
            "information": [
                f"Detailed explanation of '{text}'",
                f"Facts and figures about '{text}'",
                f"Background information and context for '{text}'"
            ],
            "entertainment": [
                f"Popular entertainment options for '{text}'",
                f"Reviews and ratings for '{text}' entertainment",
                f"Upcoming events and shows related to '{text}'"
            ],
            "food": [
                f"Restaurant recommendations for '{text}'",
                f"Recipes and cooking tips for '{text}'",
                f"Food delivery options for '{text}'"
            ],
            "travel": [
                f"Travel guides and tips for '{text}'",
                f"Popular destinations related to '{text}'",
                f"Travel deals and packages for '{text}'"
            ],
            "health": [
                f"Health information and tips about '{text}'",
                f"Wellness resources for '{text}'",
                f"Professional health services for '{text}'"
            ],
            "finance": [
                f"Financial services and advice for '{text}'",
                f"Investment options related to '{text}'",
                f"Financial planning resources for '{text}'"
            ],
            "education": [
                f"Educational resources about '{text}'",
                f"Online courses and tutorials for '{text}'",
                f"Learning materials and guides for '{text}'"
            ],
            "technology": [
                f"Technology products and services for '{text}'",
                f"Tech tutorials and guides for '{text}'",
                f"Latest technology news about '{text}'"
            ],
            "other": [
                f"General information about '{text}'",
                f"Related topics and suggestions for '{text}'",
                f"Additional resources for '{text}'"
            ]
        }

        return mock_results.get(intent, [
            f"General search results for '{text}'",
            f"Related information about '{text}'",
            f"Additional resources for '{text}'"
        ])
