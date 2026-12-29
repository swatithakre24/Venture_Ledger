# app/agents/risk.py
from app.agents.base import BaseAgent
from app.services.llm_service import llm_service
from app.services.search_service import search_service
from app.services.free_apis_service import free_apis
import asyncio


class RiskAgent(BaseAgent):
    """
    Risk Agent — finds REAL risks using:
    1. Reddit failure stories (r/indianstartups, r/startups)
    2. Tavily search for India regulatory news
    3. HackerNews post-mortems
    """
    agent_name = "risk"
    display_name = "Risk Analysis Agent"
    temperature = 0.3

    SYSTEM_PROMPT = """
You are a startup risk advisor and due diligence expert.

You have real data about startup failures, regulatory issues,
and market risks from Reddit, HN, and web search.

Identify SPECIFIC, REAL risks — not generic ones.
Reference actual examples from the data where possible.
India-specific risks are critical — regulatory, infrastructure, culture.

For each risk, provide concrete mitigation steps.
"""

    async def generate(self, idea: str, context: dict) -> dict:

        # Reddit startup failure stories = gold mine for risks
        reddit_task = free_apis.search_reddit(
            query=f"{idea} failed problems issues",
            subreddits=["indianstartups", "startups", "entrepreneur"]
        )
        # Regulatory news
        search_task = search_service.search(
            f"{idea} India regulation policy compliance 2024",
            max_results=4
        )
        # HN post-mortems
        hn_task = free_apis.search_hackernews(
            f"{idea} failed lessons learned post-mortem"
        )

        reddit_results, search_results, hn_results = await asyncio.gather(
            reddit_task, search_task, hn_task,
            return_exceptions=True
        )

        reddit_text = free_apis.format_for_llm(
            reddit_results if isinstance(reddit_results, list) else [],
            "Reddit Failure Stories"
        )
        search_text = search_service.format_results_for_llm(
            search_results if isinstance(search_results, list) else []
        )
        hn_text = free_apis.format_for_llm(
            hn_results if isinstance(hn_results, list) else [],
            "HackerNews Post-Mortems"
        )
        context_str = self._build_context_string(context)

        output_format = {
            "risks": [
                {
                    "category": "Market/Tech/Regulatory/Execution/Financial",
                    "risk": "Specific risk",
                    "probability": "High/Medium/Low",
                    "impact": "High/Medium/Low",
                    "real_world_example": "Example from Reddit/HN data",
                    "mitigation": "Concrete steps to mitigate",
                    "india_specific": True
                }
            ],
            "regulatory_landscape": [
                {
                    "regulation": "Specific India regulation",
                    "impact": "How it affects this startup",
                    "compliance_steps": "What founder must do"
                }
            ],
            "failure_patterns_from_data": [
                "Real failure pattern found in Reddit/HN data"
            ],
            "critical_assumptions": [
                {
                    "assumption": "Key assumption business relies on",
                    "validation_method": "How to validate cheaply",
                    "timeline": "Validate by when"
                }
            ],
            "startup_score": {
                "market_opportunity": 0,
                "execution_difficulty": 0,
                "competitive_moat": 0,
                "financial_viability": 0,
                "overall": 0,
                "score_rationale": "Why this overall score"
            },
            "summary": "2-3 sentence honest risk summary"
        }

        return await llm_service.generate_structured(
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=f"""
Analyze risks for: "{idea}"

{reddit_text}

{search_text}

{hn_text}

{context_str}

Be honest. Reference real examples found in data.
Score startup dimensions 1-10.
""",
            output_format=output_format,
            temperature=self.temperature
        )

    def validate(self, result: dict) -> dict:
        if "risks" not in result:
            result["risks"] = []
        if "startup_score" not in result:
            result["startup_score"] = {"overall": 5}
        if "summary" not in result:
            result["summary"] = "Risk analysis completed."
        return result


risk_agent = RiskAgent()