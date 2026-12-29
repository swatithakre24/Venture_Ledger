import json

from app.graph.prompt_context import build_prompt_context
from app.graph.schemas import (
    CitedInsight,
    Competitor,
    CostBenchmark,
    MarketFindings,
    PlanOutput,
    Risk,
    RiskExposure,
    RiskRegister,
)


def test_report_and_pitch_context_is_compact_and_keeps_critical_decisions():
    plan = PlanOutput(
        normalized_idea="Specialty cafe",
        category="Cafe",
        geography="Koregaon Park, Pune",
        city="Pune",
        locality="Koregaon Park",
        country="India",
        venture_type="offline",
        target_customer="Remote workers",
    )
    market = MarketFindings(
        summary="Local demand evidence is incomplete.",
        demand_signals=[
            CitedInsight(
                text="Nearby cafes serve remote workers.",
                evidence_ids=["market-source"],
            )
        ],
    )
    risks = RiskRegister(
        risks=[
            Risk(
                description="Unproven demand may not cover rent.",
                category="market",
                likelihood=5,
                impact=5,
                mitigation="Run a paid pilot before signing a lease.",
                assumption=True,
            ),
            Risk(
                description="Licence requirements need confirmation.",
                category="regulatory",
                likelihood=3,
                impact=4,
                mitigation="Confirm requirements with a local adviser.",
                assumption=True,
            ),
        ],
        regulatory_flag=True,
    )
    finance_model = {
        "status": "insufficient_data",
        "scenario_status": "insufficient_data",
        "scenario_missing_inputs": ["monthly_sales_volume_base"],
        "model_type": "transactional",
        "currency": "INR",
        "unit": "order",
        "scenarios": {
            "base": {
                "status": "insufficient_data",
                "missing_inputs": ["monthly_sales_volume_base"],
                "currency": "INR",
                "unit": "order",
                "selling_price": 250,
                "monthly_volume": None,
                "monthly_revenue": None,
                "monthly_variable_costs": None,
                "monthly_gross_profit": None,
                "monthly_fixed_costs": 170_000,
                "gross_margin_percent": None,
                "monthly_profit": None,
                "break_even_monthly_units": None,
                "break_even_units_per_day": None,
                "payback_months_ramped": None,
                "payback_reason": "Not calculated; sales-volume input is missing.",
                "peak_funding_deficit": None,
                "owner_pay_status": "excluded",
                "owner_pay_basis": "Owner salary was not supplied.",
                "volume_validation_status": "within_reachable_demand_and_capacity",
                "reachable_monthly_demand": 250,
                "monthly_capacity": 300,
                "industry_margin_comparison": {
                    "status": "benchmark_unavailable",
                    "reason": "No source-backed comparable industry range was found.",
                },
                "ramp_up_factors": [0.35, 0.45],
                "ramp_up_basis": "Planning assumption; validate before launch.",
                "startup_investment": {
                    "capex_subtotal": 1_350_000,
                    "working_capital_6m": 1_020_000,
                    "contingency_rate": 0.12,
                    "contingency": 284_400,
                    "total_investment_required": 2_654_400,
                    "label": "calculated",
                },
            }
        },
        "owner_decision": {
            "status": "insufficient_data",
            "verdict": "VALIDATE FIRST",
            "reasons": ["Sales-volume input is missing."],
            "missing_inputs": ["monthly_sales_volume_base"],
            "max_commit_now": None,
        },
    }
    state = {
        "idea": "Open a specialty cafe in Pune.",
        "plan": plan,
        "market": market,
        "competitors": [Competitor(name="Local cafe")],
        "risk_register": risks,
        "risk_exposure": [
            RiskExposure(
                description="Unproven demand may not cover rent.",
                category="market",
                likelihood=5,
                impact=5,
                exposure=25,
            ),
            RiskExposure(
                description="Licence requirements need confirmation.",
                category="regulatory",
                likelihood=3,
                impact=4,
                exposure=12,
            ),
        ],
        "cost_benchmarks": [
            CostBenchmark(
                category="marketing",
                item="Launch campaign",
                frequency="monthly",
                low=10_000,
                base=20_000,
                high=30_000,
                label="estimate",
                basis="Local launch budget estimate.",
            )
        ],
        "finance_model": finance_model,
        "evidence": [{
            "id": "market-source",
            "snippet": "Raw source wording must remain in the evidence appendix.",
        }],
        "node_status": {"market": "ok", "finance": "degraded"},
    }

    context = build_prompt_context(state)
    serialized = json.dumps(context)
    critical = context["decision_critical"]

    assert critical["business_verdict"] == "VALIDATE FIRST"
    assert critical["finance_summary"]["scenarios"]["base"][
        "startup_investment"
    ]["total_investment_required"] == 2_654_400
    assert critical["finance_summary"]["owner_decision"]["verdict"] == "VALIDATE FIRST"
    assert "simple_payback_months" not in critical["finance_summary"]["scenarios"]["base"]
    assert critical["finance_summary"]["scenarios"]["base"]["owner_pay_status"] == "excluded"
    assert critical["finance_summary"]["scenarios"]["base"]["reachable_monthly_demand"] == 250
    assert critical["top_risks"][0]["description"] == (
        "Unproven demand may not cover rent."
    )
    assert "Raw source wording" not in serialized
    assert context["marketing_summary"]["strategy"] is None
    assert context["marketing_summary"]["cost_benchmarks"][0]["base"] == 20_000
