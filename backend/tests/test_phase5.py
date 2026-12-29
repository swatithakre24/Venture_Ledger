import asyncio

import pytest

from app.core_logic.state import NumericClaim
from app.graph.finance import _attach_scenarios_and_decision
from app.graph.market import _cost_research_queries
from app.graph.pitch import _fallback_pitch
from app.graph.product import _clean_product
from app.graph.report import _fallback_report, _merge_fallback
from app.graph.risk import risk_node
from app.graph.schemas import (
    CostBenchmark,
    MarketingBudget,
    MarketingLaunchPhase,
    MarketingStrategy,
    MVPFeatures,
    PlanOutput,
    ProductPlan,
    ProductPrice,
    Risk,
    RiskRegister,
    ReportSection,
    ReportStatement,
    StartupFeasibilityReport,
)


def _plan(
    venture_type: str = "offline",
    revenue_model: str = "services",
) -> PlanOutput:
    return PlanOutput(
        normalized_idea="Local customer service business",
        category="customer service",
        geography="Koregaon Park, Pune, India",
        city="Pune",
        locality="Koregaon Park",
        country="India",
        venture_type=venture_type,
        target_customer="Local households",
        revenue_model=revenue_model,
        revenue_unit="service visit",
    )


def _product(
    marketing_strategy: MarketingStrategy | None = None,
) -> ProductPlan:
    return ProductPlan(
        positioning="Reliable local service with clear booking and support.",
        ideal_customer="Local households",
        pricing_hypothesis=ProductPrice(
            amount=NumericClaim(
                value=250,
                tag="assumption",
                basis="Test price assumption.",
                currency="INR",
            ),
            currency="INR",
            unit="per service visit",
        ),
        mvp_features=MVPFeatures(),
        build_months=NumericClaim(
            value=0,
            tag="assumption",
            basis="Not applicable to this service business.",
        ),
        marketing_strategy=marketing_strategy or MarketingStrategy(),
    )


def test_risk_node_covers_required_domains_with_explicit_local_assumptions():
    async def fake_llm(schema, _system: str, _user: str):
        assert schema is RiskRegister
        return RiskRegister(
            risks=[Risk(
                description="Demand may not support the service.",
                category="market",
                likelihood=3,
                impact=4,
                mitigation="Run a paid pilot.",
                assumption=True,
            )],
            regulatory_flag=False,
        )

    result = asyncio.run(risk_node({
        "plan": _plan(),
        "evidence": [],
        "cost_benchmarks": [],
    }, fake_llm))

    register = result["risk_register"]
    assert 8 <= len(register.risks) <= 10
    assert {
        "location",
        "market",
        "competition",
        "regulatory",
        "financial",
        "customer",
    } <= {risk.category for risk in register.risks}
    assert all(risk.local_reason for risk in register.risks)
    assert all("Pune" in risk.local_reason for risk in register.risks)
    assert all(risk.early_warning_sign for risk in register.risks)
    assert all(risk.mitigation_cost_note for risk in register.risks)
    assert all(risk.rating_basis for risk in register.risks)
    assert "verify with a local adviser" in register.regulatory_notes.casefold()
    assert any("filled with screening assumptions" in issue.message for issue in result["issues"])


@pytest.mark.parametrize(
    ("venture_type", "revenue_model"),
    [
        ("offline", "transactional"),
        ("online", "subscription"),
        ("hybrid", "services"),
    ],
)
def test_risk_coverage_is_business_model_agnostic(
    venture_type: str,
    revenue_model: str,
):
    async def fake_llm(schema, _system: str, _user: str):
        return RiskRegister(risks=[], regulatory_flag=False)

    result = asyncio.run(risk_node({
        "plan": _plan(venture_type, revenue_model),
        "evidence": [],
    }, fake_llm))

    assert 8 <= len(result["risk_register"].risks) <= 10
    assert result["risk_register"].risks[0].local_reason
    assert result["risk_register"].risks[0].assumption is True


def test_risk_sourced_mitigation_cost_without_evidence_is_downgraded():
    async def fake_llm(schema, _system: str, _user: str):
        assert schema is RiskRegister
        return RiskRegister(
            risks=[Risk(
                description="Demand may be insufficient.",
                category="market",
                likelihood=3,
                impact=4,
                mitigation="Test demand.",
                mitigation_cost=CostBenchmark(
                    category="pilot",
                    item="Demand pilot",
                    frequency="one_time",
                    unit="INR",
                    low=100,
                    base=200,
                    high=300,
                    label="sourced",
                    basis="Unverified source.",
                    evidence_id="missing",
                    url="https://example.test/cost",
                ),
                assumption=False,
            )],
            regulatory_flag=False,
        )

    result = asyncio.run(risk_node({
        "plan": _plan(),
        "evidence": [],
    }, fake_llm))

    cost = result["risk_register"].risks[0].mitigation_cost
    assert cost is not None
    assert cost.label == "estimate"
    assert cost.evidence_id is None
    assert cost.url is None


def test_marketing_budget_matches_base_finance_scenario():
    product = _product()
    benchmarks = [CostBenchmark(
        category="marketing",
        item="Local launch campaign",
        frequency="monthly",
        unit="INR/month",
        low=10_000,
        base=20_000,
        high=30_000,
        currency="INR",
        label="estimate",
        basis="Test scenario range for monthly campaign spend.",
    )]
    state = {
        "plan": _plan(),
        "product": product,
        "cost_benchmarks": benchmarks,
    }

    result = _attach_scenarios_and_decision(state, {"finance_model": {}})
    model = result["finance_model"]
    finance_marketing = sum(
        item["amount"]
        for item in model["scenarios"]["base"]["fixed_cost_items"]
        if "marketing" in item["category"].casefold()
    )
    budget = result["product"].marketing_strategy.monthly_budget

    assert budget.amount == finance_marketing == 20_000
    assert budget.label == "calculated"
    assert "base-scenario" in budget.basis
    assert budget.formula


def test_marketing_report_exposes_strategy_budget_cac_gap_and_launch_plan():
    strategy = MarketingStrategy(
        target_segments=["Local households"],
        positioning="Reliable service with clear booking.",
        monthly_budget=MarketingBudget(
            amount=20_000,
            currency="INR",
            label="calculated",
            basis="Matches base-case finance marketing fixed costs.",
            formula="sum base-case marketing items",
        ),
        launch_plan_90_days=[
            MarketingLaunchPhase(
                period="days_1_30",
                objective="Validate the target segment.",
                activities=["Interview prospective customers."],
            ),
            MarketingLaunchPhase(
                period="days_31_60",
                objective="Pilot one channel.",
                activities=["Track paid conversions."],
            ),
            MarketingLaunchPhase(
                period="days_61_90",
                objective="Repeat what works.",
                activities=["Track repeat service visits."],
            ),
        ],
    )
    report = _fallback_report({
        "product": _product(strategy),
    })
    go_to_market = report.go_to_market
    text = " ".join(
        statement.text
        for statement in (
            *go_to_market.recommendations,
            *go_to_market.estimates,
        )
    )

    assert "Local households" in text
    assert "Days 1-30" in text
    assert "Days 31-60" in text
    assert "Days 61-90" in text
    assert "INR 20,000.00" in text
    assert any(
        "expected acquisition cost" in question.casefold()
        for question in go_to_market.open_questions
    )


def test_report_fallback_omits_zero_price_and_generic_internal_labels():
    product = _product().model_copy(update={
        "positioning": "Product positioning unavailable.",
        "pricing_hypothesis": ProductPrice(
            amount=NumericClaim(
                value=0,
                tag="assumption",
                basis="Placeholder only; no price was provided.",
                currency="INR",
            ),
            currency="INR",
            unit="per unit",
        ),
    })

    report = _fallback_report({
        "idea": "Open a flower shop.",
        "plan": _plan(revenue_model="other").model_copy(update={
            "revenue_unit": "unit",
        }),
        "product": product,
    })

    business_text = " ".join(
        statement.text
        for statement in report.business_model.assumptions
    )
    differentiation_text = " ".join(
        statement.text
        for statement in report.differentiation.assumptions
    )
    questions = " ".join(report.business_model.open_questions)
    assert "INR 0" not in business_text
    assert "Revenue-model hypothesis" not in business_text
    assert "unavailable" not in differentiation_text.casefold()
    assert "nonzero selling price" in questions


def test_pitch_fallback_replaces_placeholder_customer_and_positioning_text():
    plan = _plan().model_copy(update={"target_customer": "Not specified"})
    product = _product(marketing_strategy=MarketingStrategy(
        target_segments=["Ideal customer not yet established"],
        positioning="Product positioning unavailable",
    )).model_copy(update={
        "positioning": "Product positioning unavailable",
        "ideal_customer": "Ideal customer not yet established",
    })

    pitch = _fallback_pitch({
        "idea": "Open a local service business.",
        "plan": plan,
        "product": product,
        "competitor_search_summary": (
            "Searched queries: Uncategorized in Bhawarkua Indore; "
            "best Uncategorized Indore."
        ),
    })
    rendered = pitch.model_dump_json().casefold()

    assert "the initial target customer is not specified" not in rendered
    assert "product positioning unavailable" not in rendered
    assert "ideal customer not yet established" not in rendered
    assert "uncategorized" not in rendered
    assert "founder has not yet provided an initial target-customer segment" in rendered
    assert "founder has not yet defined the product's differentiation" in rendered
    assert "founder has not yet identified the initial customer segment" in rendered
    assert "category-based search terms could not be used as competitor evidence" in rendered


def test_report_keeps_full_risk_controls_when_model_only_summarizes_risk():
    risk = Risk(
        description="Customers may face unclear service terms.",
        category="customer",
        likelihood=3,
        impact=4,
        local_reason="Local service terms have not been tested in Pune.",
        early_warning_sign="Pilot customers ask repeatedly about refunds.",
        mitigation="Publish service and refund terms before accepting payment.",
        mitigation_cost_note="Not estimated; verify with a local adviser.",
        rating_basis="Initial screening estimate; no customer audit was supplied.",
        assumption=True,
    )
    state = {
        "product": _product(),
        "risk_register": RiskRegister(
            risks=[risk],
            regulatory_flag=False,
        ),
        "evidence": [],
    }
    fallback = _fallback_report(state)
    partial = StartupFeasibilityReport(
        risks=ReportSection(assumptions=[
            ReportStatement(text="Customer risk: Customers may face unclear service terms.")
        ])
    )

    merged = _merge_fallback(partial, fallback, state)
    text = " ".join(
        statement.text for statement in merged.risks.assumptions
    )

    assert "Local service terms have not been tested in Pune." in text
    assert "Pilot customers ask repeatedly about refunds." in text
    assert "Not estimated; verify with a local adviser." in text


def test_local_cost_research_includes_jurisdiction_specific_rules_query():
    queries = _cost_research_queries(_plan())

    assert any(
        "licences permits" in query.casefold()
        and "koregaon park" in query.casefold()
        and "pune" in query.casefold()
        and "india" in query.casefold()
        for query in queries
    )


def test_unsourced_expected_acquisition_cost_is_not_presented_as_a_fact():
    product = _product(MarketingStrategy(
        expected_acquisition_cost=NumericClaim(
            value=120,
            tag="assumption",
            basis="Generated CAC assumption.",
            currency="INR",
            unit="per customer",
        ),
    ))

    cleaned, issues = _clean_product(product, [], "Pune, India", "INR")

    assert cleaned.marketing_strategy.expected_acquisition_cost is None
    assert any(
        "acquisition cost was omitted" in issue.message
        for issue in issues
    )


def test_new_fields_default_for_older_saved_product_and_risk_data():
    product_data = _product().model_dump()
    product_data.pop("marketing_strategy")
    risk_data = {
        "description": "Service delivery may be delayed.",
        "category": "operational",
        "likelihood": 3,
        "impact": 3,
        "mitigation": "Test the workflow.",
        "assumption": True,
    }

    old_product = ProductPlan.model_validate(product_data)
    old_risk = Risk.model_validate(risk_data)

    assert old_product.marketing_strategy.monthly_budget.label == "not_estimated"
    assert old_risk.local_reason == ""
    assert old_risk.mitigation_cost_note

