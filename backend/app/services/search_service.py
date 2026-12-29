# app/services/search_service.py
"""
Live web search service — powered by Tavily.

This is NOT RAG. There is no vector store, no embedding, no persistence.
Every agent call hits Tavily fresh and gets the current top results.
"""
import logging
from typing import Optional

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)

TAVILY_URL = "https://api.tavily.com/search"


class SearchService:
    """Thin wrapper around the Tavily search API."""

    async def search(
        self,
        query: str,
        max_results: int = 5,
        search_depth: str = "basic",
    ) -> list[dict]:
        """
        Run a live web search and return normalized results.

        Returns a list of dicts: {title, url, content, source}
        Returns [] on any failure — callers already handle empty results.
        """
        if not settings.TAVILY_API_KEY:
            logger.warning("TAVILY_API_KEY not set — skipping web search.")
            return []

        payload = {
            "api_key": settings.TAVILY_API_KEY,
            "query": query,
            "max_results": max_results,
            "search_depth": search_depth,
            "include_answer": False,
        }

        try:
            async with httpx.AsyncClient(timeout=15) as client:
                response = await client.post(TAVILY_URL, json=payload)
                response.raise_for_status()
                data = response.json()

            results = []
            for r in data.get("results", []):
                results.append({
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "content": (r.get("content") or "")[:500],
                    "source": "tavily",
                })
            return results

        except Exception as e:
            logger.error(f"Tavily search failed for '{query}': {e}")
            return []

    def format_results_for_llm(
        self, results: list[dict], source_name: str = "Web Search"
    ) -> str:
        """Convert search results into clean text for LLM prompts."""
        if not results:
            return f"No {source_name} results available."

        lines = [f"=== {source_name.upper()} RESULTS ==="]
        for i, r in enumerate(results, 1):
            lines.append(f"[{i}] {r.get('title', '')}")
            if r.get("content"):
                lines.append(f"    {r['content'][:300]}")
            if r.get("url"):
                lines.append(f"    Source: {r['url']}")
        return "\n".join(lines)


# Singleton — shared across the app
search_service = SearchService()
