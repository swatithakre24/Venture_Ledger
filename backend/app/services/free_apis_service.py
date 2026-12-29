# app/services/free_apis_service.py
import asyncio
import httpx
import logging

logger = logging.getLogger(__name__)


class FreeAPIsService:
    """
    Collection of completely free data sources.
    No API keys needed — all public APIs.
    Used by agents to get real, grounded data.
    """

    # ─────────────────────────────────────────
    # 1. HACKER NEWS API — completely free
    #    Best for: tech trends, startup discussions
    # ─────────────────────────────────────────
    async def search_hackernews(
        self, query: str, max_results: int = 5
    ) -> list[dict]:
        """
        Search HackerNews for tech/startup discussions.
        Returns top stories matching the query.
        """
        async with httpx.AsyncClient(timeout=10) as client:
            try:
                response = await client.get(
                    "https://hn.algolia.com/api/v1/search",
                    params={
                        "query": query,
                        "tags": "story",
                        "hitsPerPage": max_results,
                        "numericFilters": "points>10"  # Only popular posts
                    }
                )
                data = response.json()
                results = []
                for hit in data.get("hits", []):
                    results.append({
                        "title": hit.get("title", ""),
                        "url": hit.get("url", ""),
                        "points": hit.get("points", 0),
                        "comments": hit.get("num_comments", 0),
                        "content": f"{hit.get('title','')} — {hit.get('story_text','')[:200]}",
                        "source": "hackernews"
                    })
                return results
            except Exception as e:
                logger.error(f"HackerNews search failed: {e}")
                return []

    # ─────────────────────────────────────────
    # 2. GOOGLE TRENDS via pytrends — completely free
    #    Best for: validating if idea is trending in India
    # ─────────────────────────────────────────
    async def get_google_trends(
        self, keywords: list[str], geo: str = "IN"
    ) -> dict:
        """
        Get Google Trends data for keywords in India.
        Returns interest scores (0-100) and trend direction.
        """
        try:
            from pytrends.request import TrendReq
            loop = asyncio.get_event_loop()

            def fetch():
                pt = TrendReq(hl="en-IN", tz=330, timeout=(10, 25))
                pt.build_payload(
                    keywords[:5],
                    geo=geo,
                    timeframe="today 12-m"
                )
                df = pt.interest_over_time()
                if df.empty:
                    return {"error": "No trend data found"}

                result = {}
                for kw in keywords[:5]:
                    if kw in df.columns:
                        values = df[kw].tolist()
                        result[kw] = {
                            "average_interest": round(sum(values) / len(values), 1),
                            "current_interest": values[-1],
                            "peak_interest": max(values),
                            "trend": "rising" if values[-1] > values[0] else "declining",
                            "score_out_of_100": values[-1]
                        }
                return result

            return await loop.run_in_executor(None, fetch)

        except Exception as e:
            logger.error(f"Google Trends failed: {e}")
            return {"error": str(e)}

    # ─────────────────────────────────────────
    # 3. WORLD BANK API — completely free
    #    Best for: India economic indicators
    # ─────────────────────────────────────────
    async def get_india_economic_data(self) -> dict:
        """
        Fetch key India economic indicators from World Bank.
        GDP, internet users, mobile subscriptions, etc.
        """
        indicators = {
            "GDP_USD_billions": "NY.GDP.MKTP.CD",
            "internet_users_percent": "IT.NET.USER.ZS",
            "mobile_subscriptions_per_100": "IT.CEL.SETS.P2",
            "urban_population_percent": "SP.URB.TOTL.IN.ZS",
            "gdp_growth_rate": "NY.GDP.MKTP.KD.ZG"
        }

        result = {}
        async with httpx.AsyncClient(timeout=15) as client:
            for label, indicator_code in indicators.items():
                try:
                    response = await client.get(
                        f"https://api.worldbank.org/v2/country/IN/indicator/{indicator_code}",
                        params={"format": "json", "mrv": 1}  # Most recent value
                    )
                    data = response.json()
                    if len(data) > 1 and data[1]:
                        latest = data[1][0]
                        result[label] = {
                            "value": latest.get("value"),
                            "year": latest.get("date")
                        }
                except Exception:
                    continue

        return result

    # ─────────────────────────────────────────
    # 4. PRODUCTHUNT API — free
    #    Best for: finding real products in a space
    # ─────────────────────────────────────────
    async def search_producthunt(
        self, query: str, max_results: int = 5
    ) -> list[dict]:
        """
        Search ProductHunt for products in a category.
        Shows what's already built and how popular it is.
        """
        async with httpx.AsyncClient(timeout=10) as client:
            try:
                # ProductHunt GraphQL API
                gql_query = """
                query SearchPosts($query: String!) {
                    posts(first: 5, order: VOTES, topic: $query) {
                        edges {
                            node {
                                name
                                tagline
                                description
                                votesCount
                                website
                                topics { edges { node { name } } }
                            }
                        }
                    }
                }
                """
                response = await client.post(
                    "https://api.producthunt.com/v2/api/graphql",
                    json={"query": gql_query, "variables": {"query": query}},
                    headers={
                        "Authorization": f"Bearer {await self._get_ph_token()}"
                    }
                )
                data = response.json()
                products = []
                edges = data.get("data", {}).get("posts", {}).get("edges", [])
                for edge in edges[:max_results]:
                    node = edge["node"]
                    products.append({
                        "name": node.get("name", ""),
                        "tagline": node.get("tagline", ""),
                        "votes": node.get("votesCount", 0),
                        "website": node.get("website", ""),
                        "content": f"{node.get('name','')} - {node.get('tagline','')}",
                        "source": "producthunt"
                    })
                return products
            except Exception as e:
                logger.error(f"ProductHunt failed: {e}")
                return []

    async def _get_ph_token(self) -> str:
        """Get ProductHunt access token."""
        from app.core.config import settings
        return getattr(settings, "PRODUCTHUNT_TOKEN", "")

    # ─────────────────────────────────────────
    # 5. GITHUB API — free (5000 req/hr)
    #    Best for: tech stack trends
    # ─────────────────────────────────────────
    async def get_github_trends(self, topic: str) -> dict:
        """
        Get GitHub repositories for a technology topic.
        Shows what tech stack is popular for this domain.
        """
        async with httpx.AsyncClient(timeout=10) as client:
            try:
                response = await client.get(
                    "https://api.github.com/search/repositories",
                    params={
                        "q": f"{topic} in:description,name India",
                        "sort": "stars",
                        "order": "desc",
                        "per_page": 5
                    },
                    headers={"Accept": "application/vnd.github.v3+json"}
                )
                data = response.json()
                repos = []
                for repo in data.get("items", [])[:5]:
                    repos.append({
                        "name": repo.get("full_name", ""),
                        "description": repo.get("description", ""),
                        "stars": repo.get("stargazers_count", 0),
                        "language": repo.get("language", ""),
                        "topics": repo.get("topics", [])
                    })

                # Extract popular languages used
                languages = [r["language"] for r in repos if r["language"]]
                lang_counts = {}
                for lang in languages:
                    lang_counts[lang] = lang_counts.get(lang, 0) + 1

                return {
                    "top_repos": repos,
                    "popular_languages": lang_counts,
                    "total_found": data.get("total_count", 0)
                }
            except Exception as e:
                logger.error(f"GitHub trends failed: {e}")
                return {}

    # ─────────────────────────────────────────
    # 6. JINA READER — completely free
    #    Best for: scraping competitor websites
    # ─────────────────────────────────────────
    async def scrape_url(self, url: str) -> str:
        """
        Extract clean text from any URL using Jina Reader.
        No API key needed. Handles JS-rendered pages.
        """
        async with httpx.AsyncClient(timeout=30) as client:
            try:
                response = await client.get(
                    f"https://r.jina.ai/{url}",
                    headers={"Accept": "text/plain"}
                )
                # Limit content size for LLM context
                return response.text[:2000]
            except Exception as e:
                logger.error(f"Jina scrape failed for {url}: {e}")
                return ""

    async def search_reddit(
        self, query: str, subreddits: list[str] = None
    ) -> list[dict]:
        """Compatibility shim: this unavailable source returns no results."""
        return []

    def format_for_llm(self, results: list[dict], source_name: str) -> str:
        """Convert any API results to clean LLM-readable context."""
        if not results:
            return f"No {source_name} data available."

        lines = [f"=== {source_name.upper()} DATA ==="]
        for i, r in enumerate(results, 1):
            title = r.get("title", r.get("name", ""))
            content = r.get("content", r.get("description", ""))
            source = r.get("url", r.get("website", ""))
            lines.append(f"[{i}] {title}")
            if content:
                lines.append(f"    {content[:200]}")
            if source:
                lines.append(f"    Source: {source}")
        return "\n".join(lines)


# Singleton
free_apis = FreeAPIsService()