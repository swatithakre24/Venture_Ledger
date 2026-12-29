# app/agents/pitch.py
from app.agents.base import BaseAgent
from app.services.llm_service import llm_service
from app.services.search_service import search_service
from app.services.free_apis_service import free_apis
import asyncio


class PitchAgent(BaseAgent):
    """
    Pitch Agent — creates data-backed investor pitch using:
    1. ALL previous agent outputs (most important)
    2. Tavily — successful Indian startup pitch news
    3. HackerNews — investor perspective discussions
    4. RAG — pitch deck patterns

    High temperature (0.8) — needs compelling, persuasive language.
    But backed by real data from previous agents.
    """
    agent_name = "pitch"
    display_name = "Pitch Agent"
    temperature = 0.8

    SYSTEM_PROMPT = """
You are a VC partner and pitch coach who has evaluated 1000+ pitches
and helped startups raise from top Indian VCs:
Sequoia India, Accel India, Matrix Partners, Elevation Capital,
Nexus Venture Partners, Blume Ventures, Kalaari Capital.

You write compelling, data-backed pitch narratives.

Critical rules:
1. Every claim must use data from previous agent analyses
2. Reference specific numbers from Research/Finance agents
3. Address specific competitors found by Competitor agent
4. Mention specific risks and how they are mitigated
5. Make the ask crystal clear with specific milestones

Indian VC priorities in 2024:
- Large TAM (₹1000Cr+ addressable)
- Strong unit economics (LTV:CAC > 3x)
- Founder-market fit
- Clear path to profitability
- India-first but global potential
"""

    async def generate(self, idea: str, context: dict) -> dict:

        # Fetch pitch-relevant data in parallel
        pitch_news_task = search_service.search(
            f"{idea} India startup funding raised pitch deck 2024",
            max_results=4
        )
        vc_task = free_apis.search_hackernews(
            "India startup pitch deck what VCs look for 2024"
        )

        pitch_results, vc_results = await asyncio.gather(
            pitch_news_task, vc_task,
            return_exceptions=True
        )

        pitch_text = search_service.format_results_for_llm(
            pitch_results if isinstance(pitch_results, list) else []
        )
        vc_text = free_apis.format_for_llm(
            vc_results if isinstance(vc_results, list) else [],
            "VC Perspectives from HackerNews"
        )

        # Extract key data points from all previous agents
        # This is what makes Pitch Agent special — it synthesizes everything
        research = context.get("research", {})
        competitor = context.get("competitor", {})
        finance = context.get("finance", {})
        strategy = context.get("strategy", {})
        risk = context.get("risk", {})
        planner = context.get("planner", {})

        # Pull specific numbers for pitch
        market_size = research.get("market_size", {})
        tam = market_size.get("tam_crore", "TBD")
        growth_rate = market_size.get("growth_rate_percent", "TBD")

        unit_econ = finance.get("unit_economics", {})
        ltv_cac = unit_econ.get("ltv_cac_ratio", "TBD")

        projections = finance.get("financial_projections", {})
        year3_arr = projections.get("year3", {}).get("arr_inr", "TBD")

        competitors_list = competitor.get("direct_competitors", [])
        comp_names = [c.get("name", "") for c in competitors_list[:3]]

        funding_rec = finance.get("funding_landscape", {}).get(
            "recommended_raise", {}
        )
        ask_amount = funding_rec.get("amount_inr", "TBD")

        risks_list = risk.get("risks", [])
        high_risks = [
            r.get("risk", "") for r in risks_list
            if r.get("probability") == "High"
        ][:2]

        context_str = self._build_context_string(context)

        output_format = {
            "executive_summary": {
                "one_liner": "Single sentence — what we do",
                "problem_size": f"Use TAM: {tam} Cr figure",
                "solution_hook": "Why our solution is 10x better",
                "traction_hook": "Any early signal or validation"
            },
            "pitch_slides": {
                "slide_1_problem": {
                    "headline": "Attention-grabbing problem headline",
                    "stat_1": "Shocking stat from research data",
                    "stat_2": "Second supporting stat",
                    "pain_point": "Most severe pain point from research"
                },
                "slide_2_solution": {
                    "headline": "Solution headline",
                    "demo_narrative": "How to walk through product demo",
                    "key_differentiator": "What makes us unique vs competitors"
                },
                "slide_3_market": {
                    "tam_statement": f"₹{tam} Cr total market",
                    "sam_statement": "Our serviceable market",
                    "growth_narrative": f"Growing at {growth_rate}% annually"
                },
                "slide_4_business_model": {
                    "revenue_narrative": "How we make money",
                    "pricing_anchor": "Key pricing point",
                    "unit_economics_story": f"LTV:CAC ratio of {ltv_cac}"
                },
                "slide_5_competition": {
                    "positioning_statement": "Where we sit vs competitors",
                    "competitors_named": comp_names,
                    "why_we_win": "Specific advantages from competitor analysis"
                },
                "slide_6_traction": {
                    "current_state": "Where we are now",
                    "validation": "What has been validated",
                    "momentum": "Signs of early traction"
                },
                "slide_7_team": {
                    "ideal_team_narrative": "What team background to highlight",
                    "founder_market_fit": "Why THIS team for THIS problem"
                },
                "slide_8_financials": {
                    "year3_vision": f"₹{year3_arr} ARR by Year 3",
                    "path_to_profitability": "When and how",
                    "key_assumptions": "Main financial assumptions"
                },
                "slide_9_ask": {
                    "amount": f"Raising ₹{ask_amount}",
                    "use_of_funds": "Exact allocation",
                    "18_month_milestones": [
                        "Milestone 1",
                        "Milestone 2",
                        "Milestone 3"
                    ],
                    "next_round_trigger": "What metrics unlock Series A"
                }
            },
            "elevator_pitch_60_seconds": (
                "Full 60-second pitch script with all key numbers"
            ),
            "investor_objection_handling": [
                {
                    "objection": "Common investor objection",
                    "response": "Data-backed response",
                    "data_point": "Specific number to cite"
                }
            ],
            "risk_mitigation_narrative": (
                f"How we address: {', '.join(high_risks)}"
                if high_risks else "Risk narrative"
            ),
            "target_investors": [
                {
                    "investor_type": "Angel/Seed/VC fund",
                    "why_good_fit": "Why they would invest",
                    "example_investors": "Specific fund names"
                }
            ],
            "comparable_exits": [
                "Similar company that raised/exited — from search data"
            ],
            "summary": "2-3 sentence pitch summary with key numbers"
        }

        return await llm_service.generate_structured(
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=f"""
Create investor pitch for: "{idea}"

KEY NUMBERS FROM ANALYSIS:
- TAM: ₹{tam} Crore
- Market Growth: {growth_rate}%
- LTV:CAC Ratio: {ltv_cac}
- Year 3 ARR Target: ₹{year3_arr}
- Funding Ask: ₹{ask_amount}
- Key Competitors: {', '.join(comp_names) if comp_names else 'TBD'}
- High Priority Risks: {', '.join(high_risks) if high_risks else 'None critical'}

PITCH NEWS AND COMPARABLE RAISES:
{pitch_text}

VC PERSPECTIVE:
{vc_text}

ALL AGENT OUTPUTS:
{context_str}

Use specific numbers throughout. Make every slide data-backed.
Address real competitors found. Handle identified risks proactively.
""",
            output_format=output_format,
            temperature=self.temperature
        )

    def validate(self, result: dict) -> dict:
        if "elevator_pitch_60_seconds" not in result:
            result["elevator_pitch_60_seconds"] = "Pitch generation failed."
        if "pitch_slides" not in result:
            result["pitch_slides"] = {}
        if "summary" not in result:
            result["summary"] = "Pitch analysis completed."
        return result


pitch_agent = PitchAgent()