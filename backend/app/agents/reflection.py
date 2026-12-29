# app/agents/reflection.py
from app.agents.base import BaseAgent
from app.services.llm_service import llm_service
import json


class ReflectionAgent(BaseAgent):
    """
    Reflection Agent — the final quality gate.

    What makes this agent powerful:
    1. Cross-validates numbers between agents
       (Does Finance match Research market size?)
    2. Checks if real data was actually used
       (Did agents use web search or hallucinate?)
    3. Identifies contradictions between agents
    4. Scores each agent honestly
    5. Gives founder specific 90-day action plan
    6. Gives honest Go/No-Go/Pivot verdict

    No external data needed — works entirely from previous outputs.
    """
    agent_name = "reflection"
    display_name = "Reflection Agent"
    temperature = 0.4

    SYSTEM_PROMPT = """
You are a senior startup analyst, VC partner, and due diligence expert.

Your job is to review a COMPLETE startup analysis done by 8 specialist agents
and provide the final quality assessment.

Be brutally honest. Founders need truth, not flattery.

Your specific tasks:
1. Cross-validate numbers — do they make sense together?
2. Check data quality — were real sources used?
3. Find contradictions — what conflicts between agents?
4. Score each agent 1-10 on quality
5. Give final verdict: GO / NEEDS WORK / PIVOT
6. Create specific 90-day action plan

Critical cross-validations to always do:
- Research TAM vs Finance projections (realistic?)
- Competitor gaps vs Strategy channels (aligned?)
- Tech timeline vs Finance burn rate (feasible?)
- Risk score vs Pitch confidence (honest?)
- Finance CAC vs Strategy channels (consistent?)
"""

    def _extract_structured_summary(self, context: dict) -> dict:
        """
        Extract key data points from each agent for cross-validation.
        Returns structured dict — not raw dump.
        """
        summary = {}

        # Planner
        if "planner" in context:
            p = context["planner"]
            summary["planner"] = {
                "startup_name": p.get("startup_name", "N/A"),
                "problem": p.get("problem_statement", "N/A")[:100],
                "solution": p.get("solution", "N/A")[:100],
                "status": p.get("status", "unknown")
            }

        # Research — key numbers
        if "research" in context:
            r = context["research"]
            ms = r.get("market_size", {})
            summary["research"] = {
                "tam_crore": ms.get("tam_crore", "N/A"),
                "growth_rate": ms.get("growth_rate_percent", "N/A"),
                "trend_direction": r.get(
                    "google_trends_insight", {}
                ).get("trend_direction", "N/A"),
                "data_confidence": r.get("data_confidence", "N/A"),
                "pain_points_count": len(r.get("pain_points", [])),
                "summary": r.get("summary", "N/A")[:150],
                "status": r.get("status", "unknown")
            }

        # Competitor
        if "competitor" in context:
            c = context["competitor"]
            comps = c.get("direct_competitors", [])
            summary["competitor"] = {
                "competitors_found": len(comps),
                "competitor_names": [x.get("name") for x in comps[:5]],
                "india_gap_found": bool(c.get("india_specific_gap")),
                "market_consolidation": c.get("market_consolidation", "N/A"),
                "status": c.get("status", "unknown")
            }

        # Strategy
        if "strategy" in context:
            s = context["strategy"]
            gtm = s.get("gtm_strategy", {})
            reddit_pains = s.get("customer_pain_points_from_reddit", [])
            summary["strategy"] = {
                "phase1_focus": gtm.get(
                    "phase1_0_3_months", {}
                ).get("focus", "N/A")[:80],
                "real_pains_from_reddit": len(reddit_pains),
                "first_100_plan_exists": bool(
                    s.get("first_100_customers_plan")
                ),
                "status": s.get("status", "unknown")
            }

        # Finance — critical numbers
        if "finance" in context:
            f = context["finance"]
            ue = f.get("unit_economics", {})
            proj = f.get("financial_projections", {})
            funding = f.get("funding_landscape", {})
            summary["finance"] = {
                "cac_inr": ue.get("cac_inr", "N/A"),
                "ltv_inr": ue.get("ltv_inr", "N/A"),
                "ltv_cac_ratio": ue.get("ltv_cac_ratio", "N/A"),
                "year1_arr": proj.get("year1", {}).get("arr_inr", "N/A"),
                "year3_arr": proj.get("year3", {}).get("arr_inr", "N/A"),
                "funding_ask": funding.get(
                    "recommended_raise", {}
                ).get("amount_inr", "N/A"),
                "data_confidence": f.get("data_confidence", "N/A"),
                "status": f.get("status", "unknown")
            }

        # Tech
        if "tech_arch" in context:
            t = context["tech_arch"]
            timeline = t.get("development_timeline", {})
            summary["tech_arch"] = {
                "architecture": t.get("architecture_pattern", "N/A"),
                "solo_dev_months": timeline.get(
                    "solo_founder_months", "N/A"
                ),
                "team_dev_months": timeline.get(
                    "2_person_team_months", "N/A"
                ),
                "has_india_considerations": bool(
                    t.get("india_specific_considerations")
                ),
                "status": t.get("status", "unknown")
            }

        # Pitch
        if "pitch" in context:
            p = context["pitch"]
            summary["pitch"] = {
                "has_elevator_pitch": bool(
                    p.get("elevator_pitch_60_seconds")
                ),
                "slides_count": len(p.get("pitch_slides", {})),
                "handles_objections": len(
                    p.get("investor_objection_handling", [])
                ),
                "target_investors_defined": bool(
                    p.get("target_investors")
                ),
                "status": p.get("status", "unknown")
            }

        # Risk
        if "risk" in context:
            r = context["risk"]
            score = r.get("startup_score", {})
            risks = r.get("risks", [])
            high_risks = [
                x for x in risks if x.get("probability") == "High"
            ]
            summary["risk"] = {
                "total_risks": len(risks),
                "high_probability_risks": len(high_risks),
                "overall_score": score.get("overall", "N/A"),
                "regulatory_issues": len(
                    r.get("regulatory_landscape", [])
                ),
                "failure_patterns_found": len(
                    r.get("failure_patterns_from_data", [])
                ),
                "status": r.get("status", "unknown")
            }

        return summary

    def _check_data_consistency(self, context: dict) -> list[dict]:
        """
        Automated consistency checks between agents.
        Returns list of issues found.
        """
        issues = []

        research = context.get("research", {})
        finance = context.get("finance", {})
        tech = context.get("tech_arch", {})
        risk = context.get("risk", {})
        pitch = context.get("pitch", {})

        # Check 1: TAM vs Year 3 ARR
        try:
            tam = float(
                str(research.get("market_size", {}).get("tam_crore", 0))
                .replace(",", "").replace("Cr", "")
            )
            year3_arr = float(
                str(
                    finance.get("financial_projections", {})
                    .get("year3", {})
                    .get("arr_inr", 0)
                ).replace(",", "")
            )
            # Convert Year 3 ARR to crores if in rupees
            if year3_arr > 100000:
                year3_arr_cr = year3_arr / 10000000
            else:
                year3_arr_cr = year3_arr

            if tam > 0 and year3_arr_cr > 0:
                market_capture = (year3_arr_cr / tam) * 100
                if market_capture > 10:
                    issues.append({
                        "check": "TAM vs ARR Projection",
                        "severity": "High",
                        "issue": f"Year 3 ARR captures {market_capture:.1f}% of TAM — unrealistic for early stage",
                        "recommendation": "Revise Year 3 projections to < 2% TAM capture"
                    })
        except (ValueError, TypeError, ZeroDivisionError):
            pass

        # Check 2: LTV:CAC ratio
        try:
            ltv_cac = float(
                str(
                    finance.get("unit_economics", {})
                    .get("ltv_cac_ratio", 0)
                ).replace("x", "").replace(":1", "")
            )
            if ltv_cac < 3:
                issues.append({
                    "check": "LTV:CAC Ratio",
                    "severity": "High",
                    "issue": f"LTV:CAC of {ltv_cac} is below 3x — business not viable",
                    "recommendation": "Increase LTV via upsell or reduce CAC via organic channels"
                })
        except (ValueError, TypeError):
            pass

        # Check 3: Dev timeline vs burn rate
        try:
            dev_months = tech.get("development_timeline", {}).get(
                "solo_founder_months", 0
            )
            monthly_burn = (
                finance.get("financial_projections", {})
                .get("year1", {})
                .get("burn_rate_monthly_inr", 0)
            )
            funding_ask = (
                finance.get("funding_landscape", {})
                .get("recommended_raise", {})
                .get("amount_inr", 0)
            )
            if dev_months and monthly_burn and funding_ask:
                runway = funding_ask / monthly_burn if monthly_burn > 0 else 0
                if runway < dev_months + 6:
                    issues.append({
                        "check": "Runway vs Dev Timeline",
                        "severity": "High",
                        "issue": f"Runway ({runway:.0f} months) too short for {dev_months} month dev + 6 months sales",
                        "recommendation": "Raise more capital or reduce scope/burn"
                    })
        except (ValueError, TypeError, ZeroDivisionError):
            pass

        # Check 4: Risk score vs Pitch confidence
        risk_score = risk.get("startup_score", {}).get("overall", 5)
        has_objection_handling = len(
            pitch.get("investor_objection_handling", [])
        ) > 0
        if isinstance(risk_score, (int, float)) and risk_score < 5:
            if not has_objection_handling:
                issues.append({
                    "check": "Risk vs Pitch Alignment",
                    "severity": "Medium",
                    "issue": f"Risk score is {risk_score}/10 but pitch doesn't address objections",
                    "recommendation": "Add specific responses to top investor objections"
                })

        return issues

    async def generate(self, idea: str, context: dict) -> dict:
        """
        Final synthesis — cross-validate all agent outputs.
        """

        # Extract structured summary for LLM
        structured_summary = self._extract_structured_summary(context)

        # Run automated consistency checks
        auto_issues = self._check_data_consistency(context)

        # Full context for deep analysis
        full_context_json = json.dumps(context, indent=2)[:5000]
        summary_json = json.dumps(structured_summary, indent=2)

        output_format = {
            "automated_check_results": [
                {
                    "check": "Check name",
                    "passed": True,
                    "finding": "What was found"
                }
            ],
            "agent_quality_scores": {
                "planner": {
                    "score": 0,
                    "data_quality": "hallucinated/estimated/real-data-backed",
                    "feedback": "Specific feedback on output quality"
                },
                "research": {
                    "score": 0,
                    "data_quality": "hallucinated/estimated/real-data-backed",
                    "feedback": "Were real sources used? Numbers grounded?"
                },
                "competitor": {
                    "score": 0,
                    "data_quality": "hallucinated/estimated/real-data-backed",
                    "feedback": "Were real competitors found?"
                },
                "strategy": {
                    "score": 0,
                    "data_quality": "hallucinated/estimated/real-data-backed",
                    "feedback": "Was Reddit pain point data used?"
                },
                "finance": {
                    "score": 0,
                    "data_quality": "hallucinated/estimated/real-data-backed",
                    "feedback": "Are unit economics realistic for India?"
                },
                "tech_arch": {
                    "score": 0,
                    "data_quality": "hallucinated/estimated/real-data-backed",
                    "feedback": "Is stack appropriate and timeline realistic?"
                },
                "pitch": {
                    "score": 0,
                    "data_quality": "hallucinated/estimated/real-data-backed",
                    "feedback": "Is pitch data-backed or generic?"
                },
                "risk": {
                    "score": 0,
                    "data_quality": "hallucinated/estimated/real-data-backed",
                    "feedback": "Were real risks identified with evidence?"
                }
            },
            "cross_validation_findings": [
                {
                    "agents_involved": ["agent1", "agent2"],
                    "issue": "Specific inconsistency found",
                    "severity": "High/Medium/Low",
                    "example": "Agent A says X, Agent B says Y — contradiction"
                }
            ],
            "what_worked_well": [
                "Specific strength backed by data"
            ],
            "critical_gaps": [
                {
                    "gap": "Specific gap in analysis",
                    "severity": "High/Medium/Low",
                    "impact": "How this affects the startup",
                    "fix": "Specific action to address"
                }
            ],
            "founder_90_day_action_plan": {
                "week_1_2": {
                    "action": "Exact first action",
                    "why": "Why this is most important",
                    "success_criteria": "How to know it worked"
                },
                "week_3_4": {
                    "action": "Second action",
                    "why": "Rationale",
                    "success_criteria": "Measure"
                },
                "month_2": {
                    "action": "Month 2 focus",
                    "why": "Rationale",
                    "success_criteria": "Measure"
                },
                "month_3": {
                    "action": "Month 3 milestone",
                    "why": "Rationale",
                    "success_criteria": "Measure"
                }
            },
            "verdict": {
                "decision": "GO / NEEDS WORK / PIVOT",
                "confidence": "High/Medium/Low",
                "primary_reason": "Main reason for this verdict",
                "conditions_to_change_verdict": [
                    "What would change this to GO"
                ]
            },
            "overall_startup_score": 0,
            "score_breakdown": {
                "market_opportunity": 0,
                "solution_strength": 0,
                "competitive_moat": 0,
                "execution_feasibility": 0,
                "financial_viability": 0,
                "data_quality_score": 0
            },
            "one_page_summary": (
                "Complete honest 3-paragraph startup assessment"
            ),
            "summary": "Final 2-3 sentence verdict with score"
        }

        return await llm_service.generate_structured(
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=f"""
Review complete startup analysis for: "{idea}"

STRUCTURED DATA SUMMARY (key numbers per agent):
{summary_json}

AUTOMATED CONSISTENCY CHECKS FOUND THESE ISSUES:
{json.dumps(auto_issues, indent=2) if auto_issues else "No automated issues found"}

FULL AGENT OUTPUTS FOR DEEP ANALYSIS:
{full_context_json}

YOUR TASKS:
1. Review automated check results and add your findings
2. Score each agent 1-10 on output quality and data grounding
3. Find cross-agent contradictions with specific examples
4. Identify top 3 critical gaps
5. Create specific 90-day founder action plan
6. Give honest GO/NEEDS WORK/PIVOT verdict
7. Score startup overall out of 100

Be specific. Reference actual numbers.
Distinguish real-data-backed insights from estimates.
""",
            output_format=output_format,
            temperature=self.temperature
        )

    def validate(self, result: dict) -> dict:
        """Ensure all critical fields exist."""
        if "verdict" not in result:
            result["verdict"] = {
                "decision": "NEEDS WORK",
                "confidence": "Low",
                "primary_reason": "Incomplete analysis"
            }
        if "overall_startup_score" not in result:
            result["overall_startup_score"] = 0
        if "founder_90_day_action_plan" not in result:
            result["founder_90_day_action_plan"] = {}
        if "summary" not in result:
            result["summary"] = "Reflection complete."
        return result


reflection_agent = ReflectionAgent()