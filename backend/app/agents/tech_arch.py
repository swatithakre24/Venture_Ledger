# app/agents/tech_arch.py
from app.agents.base import BaseAgent
from app.services.llm_service import llm_service
from app.services.free_apis_service import free_apis
import asyncio


class TechArchAgent(BaseAgent):
    """
    Tech Architecture Agent — uses GitHub API for real tech trends.
    Recommends stack based on what's actually being built in this space.
    """
    agent_name = "tech_arch"
    display_name = "Tech Architecture Agent"
    temperature = 0.3

    SYSTEM_PROMPT = """
You are a Principal Engineer and CTO advisor.

You have GitHub trend data showing what technologies are 
actually being used in this space right now.

Design practical, cost-effective architecture for Indian startups:
- Mobile-first (Android-heavy India market)
- Low bandwidth optimization
- Cost-effective cloud (prefer free tiers initially)
- Open-source where possible
- AI/ML integration if needed
"""

    async def generate(self, idea: str, context: dict) -> dict:

        # GitHub shows what tech stack others use for this problem
        github_task = free_apis.get_github_trends(idea[:30])
        hn_task = free_apis.search_hackernews(f"{idea} tech stack built with")

        github_data, hn_results = await asyncio.gather(
            github_task, hn_task,
            return_exceptions=True
        )

        github_text = f"=== GITHUB TRENDS ===\n{github_data}" \
            if isinstance(github_data, dict) else "GitHub data unavailable"
        hn_text = free_apis.format_for_llm(
            hn_results if isinstance(hn_results, list) else [],
            "HackerNews Tech Discussions"
        )
        context_str = self._build_context_string(context)

        output_format = {
            "architecture_pattern": "Monolith/Microservices/Serverless",
            "recommended_stack": {
                "frontend": {
                    "technology": "React/Next.js/etc",
                    "why": "Reason for choice",
                    "india_consideration": "Mobile-first, low bandwidth etc"
                },
                "backend": {
                    "technology": "FastAPI/Node/etc",
                    "why": "Reason"
                },
                "database": {
                    "primary": "PostgreSQL/MySQL/etc",
                    "cache": "Redis/Memcached",
                    "search": "Elasticsearch/Meilisearch if needed"
                },
                "ai_ml": {
                    "framework": "LangChain/HuggingFace/etc if needed",
                    "hosting": "Free tier options"
                },
                "infrastructure": {
                    "cloud": "AWS/GCP/Azure — which tier",
                    "monthly_cost_mvp_inr": 0,
                    "free_tier_strategy": "How to minimize costs"
                }
            },
            "github_insights": "What technologies others use for this problem",
            "mvp_scope": {
                "must_have_features": ["Feature 1", "Feature 2"],
                "nice_to_have": ["Feature 3"],
                "explicitly_exclude": ["What NOT to build in MVP"]
            },
            "development_timeline": {
                "solo_founder_months": 0,
                "2_person_team_months": 0,
                "recommended_team": "Exact roles needed"
            },
            "scalability_plan": "How architecture scales from 100 to 100k users",
            "india_specific_considerations": [
                "Low bandwidth optimization strategy",
                "Payment gateway: Razorpay/PayU recommendation",
                "Regional language support approach"
            ],
            "summary": "2-3 sentence architecture summary"
        }

        return await llm_service.generate_structured(
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=f"""
Design technical architecture for: "{idea}"

{github_text}

{hn_text}

{context_str}

Optimize for Indian startup context — cost-effective, mobile-first.
""",
            output_format=output_format,
            temperature=self.temperature
        )

    def validate(self, result: dict) -> dict:
        if "recommended_stack" not in result:
            result["recommended_stack"] = {}
        if "summary" not in result:
            result["summary"] = "Architecture analysis completed."
        return result


tech_arch_agent = TechArchAgent()