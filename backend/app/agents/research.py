# app/agents/research.py
from app.agents.base import BaseAgent
from app.services.llm_service import llm_service
from app.services.search_service import search_service
from app.services.free_apis_service import free_apis
import asyncio


class ResearchAgent(BaseAgent):
    """
    Research Agent — uses 3 live data sources for grounded market research:
    1. Tavily web search (real-time, grounded)
    2. Google Trends via pytrends (trending in India)
    3. HackerNews (tech community sentiment)
    """
    agent_name = "research"
    display_name = "Research Agent"
    temperature = 0.3

    SYSTEM_PROMPT = """
You are an expert market research analyst for Indian startups.

You have real data from multiple sources below.
Base your analysis ONLY on provided data — never hallucinate numbers.
If specific data not found, say "data unavailable" for that field.
Always mention which source each data point came from.

Focus on Indian market context — use INR, mention tier cities.
"""

    async def generate(self, idea: str, context: dict) -> dict:
        """
        Fetch data from all sources in parallel, then synthesize.
        Parallel fetching = faster response time.
        """

        # Step 1 — Fetch ALL data sources in parallel
        search_task = search_service.search(
            f"{idea} India market size 2024", max_results=5
        )
        trends_task = free_apis.get_google_trends(
            keywords=[idea[:30], "India startup", "SaaS India"]
        )
        hn_task = free_apis.search_hackernews(
            f"{idea} startup", max_results=5
        )
        india_economy_task = free_apis.get_india_economic_data()

        # Run all in parallel — much faster than sequential
        search_results, trends_data, hn_results, india_data = \
            await asyncio.gather(
                search_task, trends_task, hn_task, india_economy_task,
                return_exceptions=True
            )

        # Step 2 — Format all data for LLM
        search_text = search_service.format_results_for_llm(
            search_results if isinstance(search_results, list) else []
        )
        hn_text = free_apis.format_for_llm(
            hn_results if isinstance(hn_results, list) else [],
            "HackerNews"
        )
        trends_text = f"=== GOOGLE TRENDS (India) ===\n{trends_data}" \
            if isinstance(trends_data, dict) else "Trends unavailable"
        india_text = f"=== INDIA ECONOMIC DATA ===\n{india_data}" \
            if isinstance(india_data, dict) else ""

        context_str = self._build_context_string(context)

        output_format = {
            "market_overview": "Overview based on retrieved data",
            "market_size": {
                "tam_crore": "From data or best estimate",
                "sam_crore": "Serviceable market estimate",
                "som_crore": "Year 1 obtainable estimate",
                "growth_rate_percent": "Annual growth rate"
            },
            "google_trends_insight": {
                "trend_direction": "rising/declining/stable",
                "interest_score": "0-100 current interest in India",
                "interpretation": "What this means for the startup"
            },
            "target_segments": [
                {
                    "segment": "Segment name",
                    "size": "Estimated size",
                    "willingness_to_pay": "High/Medium/Low",
                    "source": "Where this data came from"
                }
            ],
            "pain_points": [
                {
                    "pain": "Specific pain point",
                    "severity": "High/Medium/Low",
                    "evidence": "Source mentioning this pain"
                }
            ],
            "market_trends": [
                {
                    "trend": "Trend description",
                    "source": "Data source"
                }
            ],
            "india_macro_context": {
                "gdp_growth": "India GDP growth context",
                "internet_penetration": "Internet users data",
                "mobile_first": "Mobile usage context"
            },
            "tech_community_sentiment": "What HN/tech community thinks",
            "data_confidence": "high/medium/low",
            "summary": "2-3 sentence grounded summary with sources cited"
        }

        return await llm_service.generate_structured(
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=f"""
Analyze market for: "{idea}"

{search_text}

{trends_text}

{hn_text}

{india_text}

{context_str}

Synthesize all sources. Cite which source each insight came from.
""",
            output_format=output_format,
            temperature=self.temperature
        )

    def validate(self, result: dict) -> dict:
        if "market_size" not in result:
            result["market_size"] = {
                "tam_crore": "N/A", "sam_crore": "N/A",
                "som_crore": "N/A", "growth_rate_percent": "N/A"
            }
        if "summary" not in result:
            result["summary"] = "Market research completed."
        return result


research_agent = ResearchAgent()

async def run_research_agent(idea: str, context: dict = None) -> dict:
    return await research_agent.run(idea, context or {})
