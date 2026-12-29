# app/agents/finance.py
from app.agents.base import BaseAgent
from app.services.llm_service import llm_service
from app.services.search_service import search_service
from app.services.free_apis_service import free_apis
import asyncio


class FinanceAgent(BaseAgent):
    """
    Finance Agent — builds realistic financial models using:
    1. Tavily search — real funding news + SaaS benchmarks
    2. World Bank — India economic indicators
    3. HackerNews — real founder revenue discussions

    Low temperature (0.2) — financial data must be precise.
    """
    agent_name = "finance"
    display_name = "Finance Agent"
    temperature = 0.2  # Low — numbers must be realistic

    SYSTEM_PROMPT = """
You are a startup CFO and financial modeler with deep expertise
in Indian startup economics.

You have real data from multiple sources below.
Base ALL numbers on provided data — never fabricate figures.
If specific benchmark not found, use conservative industry estimates
and clearly mark them as estimates.

Indian SaaS benchmarks to keep in mind:
- CAC for Indian SMB SaaS: ₹2,000–₹15,000
- Average Indian SaaS LTV: ₹20,000–₹2,00,000
- Seed round India: ₹50L–₹5Cr
- Series A India: ₹15Cr–₹100Cr
- Gross margin SaaS: 60–80%
- Monthly churn Indian SaaS: 3–8%

Always use INR. Be conservative in Year 1.
"""

    async def generate(self, idea: str, context: dict) -> dict:

        # Fetch financial data from multiple sources in parallel
        funding_search_task = search_service.search(
            f"{idea} India startup funding raised 2024",
            max_results=4
        )
        saas_benchmark_task = search_service.search(
            f"SaaS pricing benchmark India {idea} revenue model",
            max_results=3
        )
        hn_task = free_apis.search_hackernews(
            f"{idea} revenue ARR MRR pricing how much"
        )
        india_economy_task = free_apis.get_india_economic_data()

        (
            funding_results,
            saas_results,
            hn_results,
            india_data
        ) = await asyncio.gather(
            funding_search_task,
            saas_benchmark_task,
            hn_task,
            india_economy_task,
            return_exceptions=True
        )

        # Format all data for LLM
        funding_text = search_service.format_results_for_llm(
            funding_results if isinstance(funding_results, list) else []
        )
        saas_text = search_service.format_results_for_llm(
            saas_results if isinstance(saas_results, list) else []
        )
        hn_text = free_apis.format_for_llm(
            hn_results if isinstance(hn_results, list) else [],
            "HackerNews Revenue Discussions"
        )
        india_text = (
            f"=== INDIA MACRO DATA ===\n{india_data}"
            if isinstance(india_data, dict) else ""
        )
        context_str = self._build_context_string(context)

        # Extract market size from research agent context for consistency
        research_data = context.get("research", {})
        market_size = research_data.get("market_size", {})
        tam = market_size.get("tam_crore", "unknown")

        output_format = {
            "revenue_model": {
                "primary_model": "SaaS/Marketplace/Transactional/Freemium",
                "model_rationale": "Why this model fits Indian market",
                "pricing_tiers": [
                    {
                        "tier_name": "Tier name",
                        "price_inr_monthly": 0,
                        "price_inr_annual": 0,
                        "annual_discount_percent": 0,
                        "target_customer": "Who buys this",
                        "key_features": ["feature 1", "feature 2"],
                        "expected_conversion_percent": 0
                    }
                ]
            },
            "unit_economics": {
                "cac_inr": 0,
                "cac_breakdown": {
                    "paid_marketing": "percent",
                    "sales": "percent",
                    "content": "percent"
                },
                "ltv_inr": 0,
                "ltv_cac_ratio": 0,
                "payback_period_months": 0,
                "gross_margin_percent": 0,
                "monthly_churn_percent": 0,
                "data_source": "Where these numbers came from"
            },
            "financial_projections": {
                "year1": {
                    "customers_start": 0,
                    "customers_end": 0,
                    "mrr_end_inr": 0,
                    "arr_inr": 0,
                    "revenue_inr": 0,
                    "burn_rate_monthly_inr": 0,
                    "key_milestones": "What happens in Year 1"
                },
                "year2": {
                    "customers": 0,
                    "arr_inr": 0,
                    "revenue_inr": 0,
                    "profitability": "Break-even or loss"
                },
                "year3": {
                    "customers": 0,
                    "arr_inr": 0,
                    "revenue_inr": 0,
                    "profitability": "Profitable or not"
                }
            },
            "funding_landscape": {
                "comparable_raises": [
                    {
                        "company": "Similar company name from search",
                        "amount_raised": "Amount",
                        "stage": "Seed/Series A",
                        "source": "News source"
                    }
                ],
                "recommended_raise": {
                    "amount_inr": 0,
                    "stage": "Bootstrap/Angel/Seed/Series A",
                    "timing": "When to raise",
                    "rationale": "Why this amount"
                },
                "use_of_funds": [
                    {
                        "category": "Product/Marketing/Team/Infra",
                        "percent": 0,
                        "amount_inr": 0,
                        "rationale": "Why this allocation"
                    }
                ],
                "runway_months": 0
            },
            "break_even_analysis": {
                "break_even_customers": 0,
                "break_even_timeline": "Month X",
                "monthly_fixed_costs_inr": 0
            },
            "key_financial_metrics": [
                {
                    "metric": "Metric name",
                    "target": "Target value",
                    "why_important": "Why track this"
                }
            ],
            "india_market_context": (
                "How India GDP/internet penetration affects financials"
            ),
            "data_confidence": "high/medium/low",
            "summary": "2-3 sentence financial summary with key numbers cited"
        }

        return await llm_service.generate_structured(
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=f"""
Build financial model for: "{idea}"

Market TAM from Research Agent: {tam} crore INR

FUNDING NEWS FROM WEB:
{funding_text}

SAAS BENCHMARK DATA:
{saas_text}

FOUNDER REVENUE DISCUSSIONS (HackerNews):
{hn_text}

{india_text}

PREVIOUS AGENT CONTEXT:
{context_str}

Use comparable raises from search data.
Be conservative in Year 1. All numbers in INR.
Mark estimated figures clearly.
""",
            output_format=output_format,
            temperature=self.temperature
        )

    def validate(self, result: dict) -> dict:
        """Ensure all critical financial fields exist."""
        if "revenue_model" not in result:
            result["revenue_model"] = {
                "primary_model": "SaaS",
                "pricing_tiers": []
            }
        if "unit_economics" not in result:
            result["unit_economics"] = {}
        if "financial_projections" not in result:
            result["financial_projections"] = {}
        if "summary" not in result:
            result["summary"] = "Financial analysis completed."
        return result


finance_agent = FinanceAgent()
