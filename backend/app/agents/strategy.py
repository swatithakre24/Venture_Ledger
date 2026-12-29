# app/agents/strategy.py
from app.agents.base import BaseAgent
from app.services.llm_service import llm_service
from app.services.free_apis_service import free_apis
import asyncio


class StrategyAgent(BaseAgent):
    """
    Strategy Agent — uses Reddit for REAL customer pain points.
    Real people talking about real problems = best GTM insights.
    """
    agent_name = "strategy"
    display_name = "Product Strategy Agent"
    temperature = 0.6

    SYSTEM_PROMPT = """
You are a product strategy expert for Indian startups.

You have real customer discussions from Reddit below.
Use these real pain points to build the GTM strategy.
Real customer voice > theoretical frameworks.

India-specific channels that work:
- WhatsApp Business (most penetrated)
- YouTube (2nd largest market globally)
- Regional language content
- Tier 2/3 city distribution
- Offline-to-online bridge
"""

    async def generate(self, idea: str, context: dict) -> dict:

        # Reddit = real customer voice
        reddit_task = free_apis.search_reddit(
            query=idea,
            subreddits=["india", "indianstartups", "entrepreneur", "smallbusiness"]
        )
        hn_task = free_apis.search_hackernews(
            f"{idea} launch strategy"
        )

        reddit_results, hn_results = await asyncio.gather(
            reddit_task, hn_task,
            return_exceptions=True
        )

        reddit_text = free_apis.format_for_llm(
            reddit_results if isinstance(reddit_results, list) else [],
            "Reddit (Real Customer Voice)"
        )
        hn_text = free_apis.format_for_llm(
            hn_results if isinstance(hn_results, list) else [],
            "HackerNews"
        )
        context_str = self._build_context_string(context)

        output_format = {
            "customer_pain_points_from_reddit": [
                {
                    "pain": "Real pain from Reddit discussion",
                    "frequency": "How often mentioned",
                    "reddit_evidence": "Quote or reference from Reddit"
                }
            ],
            "gtm_strategy": {
                "phase1_0_3_months": {
                    "focus": "What to focus on",
                    "channels": ["Channel 1", "Channel 2"],
                    "target_segment": "Exactly who to target first",
                    "success_metric": "How to measure phase 1"
                },
                "phase2_3_6_months": {
                    "focus": "Scale what worked",
                    "channels": ["Channel 1"],
                    "success_metric": "Metric"
                },
                "phase3_6_12_months": {
                    "focus": "Expand markets",
                    "success_metric": "Metric"
                }
            },
            "india_specific_channels": [
                {
                    "channel": "WhatsApp/YouTube/etc",
                    "why_it_works": "India-specific reason",
                    "estimated_cac_inr": "Cost per acquisition"
                }
            ],
            "ideal_customer_profile": {
                "who": "Exact customer description",
                "where_they_are": "Tier 1/2/3 city, platform",
                "buying_trigger": "What makes them buy today",
                "decision_maker": "Who decides to buy"
            },
            "first_100_customers_plan": "Exactly how to get first 100 paying customers",
            "product_market_fit_signals": [
                "Signal that shows PMF achieved"
            ],
            "summary": "2-3 sentence strategy summary based on real data"
        }

        return await llm_service.generate_structured(
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=f"""
Create GTM strategy for: "{idea}"

{reddit_text}

{hn_text}

{context_str}

Use Reddit pain points to drive strategy decisions.
Be very specific about first 100 customers plan.
""",
            output_format=output_format,
            temperature=self.temperature
        )

    def validate(self, result: dict) -> dict:
        if "gtm_strategy" not in result:
            result["gtm_strategy"] = {}
        if "summary" not in result:
            result["summary"] = "Strategy analysis completed."
        return result


strategy_agent = StrategyAgent()
