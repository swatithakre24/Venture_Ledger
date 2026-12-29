# app/agents/competitor.py
from app.agents.base import BaseAgent
from app.services.llm_service import llm_service
from app.services.search_service import search_service
from app.services.free_apis_service import free_apis
import asyncio


class CompetitorAgent(BaseAgent):
    """
    Competitor Agent — finds REAL competitors using:
    1. Tavily search — web search for competitors
    2. ProductHunt — real products in the space
    3. HackerNews — community discussion of alternatives
    4. Jina scraper — scrape G2 reviews page for social proof
    """
    agent_name = "competitor"
    display_name = "Competitor Analysis Agent"
    temperature = 0.3

    SYSTEM_PROMPT = """
You are a competitive intelligence expert.

Use ONLY companies found in the provided search data below.
Never invent competitors. If a company is mentioned in sources, use it.
For each real competitor found, analyze strengths and weaknesses
based on what the data says — not assumptions.

Focus on Indian market — include Indian competitors where found.
"""

    async def generate(self, idea: str, context: dict) -> dict:

        # Fetch competitor data from multiple sources in parallel
        search_task = search_service.search(
            f"{idea} competitors India 2024", max_results=6
        )
        ph_task = free_apis.search_producthunt(
            idea[:30], max_results=5
        )
        hn_task = free_apis.search_hackernews(
            f"{idea} alternatives", max_results=5
        )

        search_results, ph_results, hn_results = \
            await asyncio.gather(
                search_task, ph_task, hn_task,
                return_exceptions=True
            )

        # Scrape G2 reviews page for social proof
        g2_url = f"https://www.g2.com/search#q={idea.replace(' ', '+')}"
        g2_content = await free_apis.scrape_url(g2_url)

        search_text = search_service.format_results_for_llm(
            search_results if isinstance(search_results, list) else []
        )
        ph_text = free_apis.format_for_llm(
            ph_results if isinstance(ph_results, list) else [],
            "ProductHunt"
        )
        hn_text = free_apis.format_for_llm(
            hn_results if isinstance(hn_results, list) else [],
            "HackerNews"
        )
        context_str = self._build_context_string(context)

        output_format = {
            "direct_competitors": [
                {
                    "name": "Real company name from data",
                    "description": "What they do (from source)",
                    "strengths": ["strength from data"],
                    "weaknesses": ["weakness or gap"],
                    "pricing": "Pricing if found",
                    "india_presence": "Yes/No/Unknown",
                    "ph_votes": "ProductHunt votes if found",
                    "source_url": "Where we found this"
                }
            ],
            "indirect_competitors": [
                {
                    "name": "Company",
                    "overlap": "How they compete indirectly"
                }
            ],
            "market_gaps": [
                {
                    "gap": "Real gap found in competitor analysis",
                    "evidence": "Why this gap exists"
                }
            ],
            "competitive_advantages": [
                "Specific advantage based on competitor weaknesses"
            ],
            "differentiation_strategy": "Positioning based on real gaps found",
            "market_consolidation": "Fragmented/Consolidated/Emerging",
            "india_specific_gap": "What Indian market needs that competitors miss",
            "summary": "2-3 sentence competitive landscape from real data"
        }

        return await llm_service.generate_structured(
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=f"""
Find real competitors for: "{idea}"

{search_text}

{ph_text}

{hn_text}

G2 DATA: {g2_content[:500] if g2_content else 'unavailable'}

{context_str}

Only include REAL companies from above sources.
""",
            output_format=output_format,
            temperature=self.temperature
        )

    def validate(self, result: dict) -> dict:
        if "direct_competitors" not in result:
            result["direct_competitors"] = []
        if "summary" not in result:
            result["summary"] = "Competitor analysis completed."
        return result


competitor_agent = CompetitorAgent()
