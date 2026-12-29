import asyncio
import json

import httpx
import pytest

from app.api.v2.dependencies import (
    get_graph_factory,
    get_run_limit,
    get_runs_db_path,
)
from app.api.v2.persistence import initialize_runs_database
from app.api.v2.router import AnalyzeRequest
from app.core_logic.checks import (
    country_for_geography,
    currency_for_geography,
    currency_mismatch,
    validate_analysis,
)
from app.core_logic.state import (
    Evidence,
    FinanceInputs,
    FounderIntake,
    NumericClaim,
    UnitEconomicsFinanceInputs,
)
from app.graph.common import trends_geo
from app.graph.finance import _user_input_is_supported, finance_node
from app.graph.planner import planner_node
from app.graph.schemas import PlanOutput, Report
from app.main import app


@pytest.mark.parametrize(
    ("location", "expected_country", "expected_currency", "expected_trends"),
    [
        ("Pune", "India", "INR", "IN"),
        ("Koregaon Park, Pune", "India", "INR", "IN"),
        ("Bengaluru", "India", "INR", "IN"),
        ("Austin", "United States", "USD", "US"),
        ("San Francisco", "United States", "USD", "US"),
        ("London", "United Kingdom", "GBP", "GB"),
        ("Dubai", "United Arab Emirates", "AED", "AE"),
        ("Singapore", "Singapore", "SGD", "SG"),
        ("Toronto", "Canada", "CAD", "CA"),
        ("Berlin", "Germany", "EUR", "DE"),
    ],
)
def test_city_resolves_country_currency_and_trends_geo(
    location,
    expected_country,
    expected_currency,
    expected_trends,
):
    assert country_for_geography(location) == expected_country
    assert currency_for_geography(location, fallback="USD") == expected_currency
    assert trends_geo(location) == expected_trends


def test_currency_mismatch_resolves_country_from_city():
    usd = Evidence(id="e1", source="web", query="cafe", snippet="Coffee costs $5.", status="ok")
    inr = Evidence(id="e2", source="web", query="cafe", snippet="Coffee costs ₹250.", status="ok")
    assert currency_mismatch("USD", "Pune", usd)
    assert not currency_mismatch("INR", "Pune", inr)
    assert currency_mismatch("INR", "Austin", inr, city="Austin")


def test_analyze_request_accepts_optional_founder_fields():
    req = AnalyzeRequest(
        idea="Specialty coffee cafe with coworking corners",
        city="Pune",
        area="Koregaon Park",
        budget=1_500_000,
        funds_available=2_500_000,
        venture_type="offline",
        target_customer="Remote workers and college students",
        expected_price=250,
        founder_background="5 years running F&B outlets",
        traction="LOI for a 900 sq ft unit",
    )
    intake = req.to_intake()
    assert intake is not None
    assert intake.city == "Pune"
    assert intake.area == "Koregaon Park"
    assert intake.budget == 1_500_000
    assert intake.funds_available == 2_500_000
    assert intake.venture_type == "offline"
    assert intake.expected_price == 250

    minimal = AnalyzeRequest(idea="B2B SaaS for dental clinic scheduling")
    assert minimal.to_intake() is None


def test_old_saved_report_and_plan_load_without_new_phase2_fields():
    old_report = Report.model_validate({
        "plan": {
            "normalized_idea": "Restaurant SaaS",
            "category": "software",
            "geography": "India",
            "target_customer": "Restaurants",
        },
        "node_status": {"planner": "ok"},
    })
    assert old_report.intake is None
    assert old_report.plan is not None
    assert old_report.plan.city is None
    assert old_report.plan.locality is None
    assert old_report.plan.country is None
    assert old_report.plan.venture_type is None
    assert old_report.plan.cost_categories_to_research == []


def test_planner_applies_founder_intake_location_and_cost_categories():
    captured_prompt = []

    async def fake_llm(schema, _system, user):
        captured_prompt.append(user)
        assert schema is PlanOutput
        return PlanOutput(
            normalized_idea="Specialty coffee cafe",
            category="specialty cafe",
            geography="India",
            target_customer="General consumers",
            revenue_model="transactional",
            revenue_unit="order",
            web_queries=["specialty cafe demand"],
            keyword_queries=["specialty cafe"],
            competitor_queries=["specialty cafe"],
        )

    intake = FounderIntake(
        city="Pune",
        area="Koregaon Park",
        venture_type="offline",
        target_customer="Remote workers in Koregaon Park",
    )
    result = asyncio.run(planner_node(
        {"idea": "Specialty coffee cafe", "intake": intake},
        fake_llm,
    ))
    plan = result["plan"]
    assert plan.city == "Pune"
    assert plan.locality == "Koregaon Park"
    assert plan.country == "India"
    assert plan.currency == "INR"
    assert plan.venture_type == "offline"
    assert plan.target_customer == "Remote workers in Koregaon Park"
    assert "Pune" in plan.geography
    assert "rent" in plan.cost_categories_to_research
    assert "fit-out" in plan.cost_categories_to_research
    assert "licences" in plan.cost_categories_to_research
    assert "Koregaon Park" in captured_prompt[0]


def test_founder_input_tag_accepted_in_verification_and_checks():
    intake = FounderIntake(
        city="Pune",
        budget=1_500_000,
        funds_available=2_500_000,
        expected_price=250,
        traction="120 paying customers last month",
    )
    funds_claim = NumericClaim(
        value=2_500_000,
        tag="founder_input",
        currency="INR",
        basis="Founder intake funds_available: INR 2,500,000",
    )
    price_claim = NumericClaim(
        value=250,
        tag="founder_input",
        currency="INR",
        basis="Founder intake expected_price: INR 250",
    )
    traction_claim = NumericClaim(
        value=120,
        tag="founder_input",
        basis="120 paying customers last month",
    )
    assert _user_input_is_supported(
        funds_claim, "Specialty cafe", intake=intake, field_name="funds_available"
    )
    assert _user_input_is_supported(
        price_claim, "Specialty cafe", intake=intake, field_name="price_per_unit"
    )
    assert _user_input_is_supported(
        traction_claim, "Specialty cafe", intake=intake, field_name="expected_customers"
    )
    issues = validate_analysis(
        None,
        [],
        numeric_claims=[{"label": "funds_available", **funds_claim.model_dump()}],
    )
    assert issues == []


def test_fabricated_founder_input_is_rejected_even_with_founder_intake_prefix():
    intake = FounderIntake(
        city="Pune",
        budget=1_500_000,
        funds_available=2_500_000,
        expected_price=250,
    )
    fabricated_funds = NumericClaim(
        value=9_999_999,
        tag="founder_input",
        currency="INR",
        basis="Founder intake funds_available: INR 9,999,999",
    )
    wrong_field_budget_as_setup = NumericClaim(
        value=1_500_000,
        tag="founder_input",
        currency="INR",
        basis="Founder intake budget: INR 1,500,000",
    )
    fabricated_price = NumericClaim(
        value=999,
        tag="founder_input",
        currency="INR",
        basis="Founder intake expected_price: INR 999",
    )
    cross_field_price = NumericClaim(
        value=2_500_000,
        tag="founder_input",
        currency="INR",
        basis="Founder intake funds_available: INR 2,500,000",
    )
    assert not _user_input_is_supported(
        fabricated_funds, "Specialty cafe", intake=intake, field_name="funds_available"
    )
    assert not _user_input_is_supported(
        wrong_field_budget_as_setup, "Specialty cafe", intake=intake, field_name="initial_investment"
    )
    assert not _user_input_is_supported(
        fabricated_price, "Specialty cafe", intake=intake, field_name="price_per_unit"
    )
    assert not _user_input_is_supported(
        cross_field_price, "Specialty cafe", intake=intake, field_name="price_per_unit"
    )

    from app.graph.pitch import _founder_intake_basis_matches
    from app.graph.schemas import ReportStatement

    assert _founder_intake_basis_matches(
        ReportStatement(
            text="Available funds: INR 2,500,000.",
            basis="Founder intake funds_available: INR 2,500,000",
        ),
        intake,
    )
    assert not _founder_intake_basis_matches(
        ReportStatement(
            text="Available funds: INR 9,999,999.",
            basis="Founder intake funds_available: INR 9,999,999",
        ),
        intake,
    )
    assert not _founder_intake_basis_matches(
        ReportStatement(
            text="Available funds: INR 5,000,000.",
            basis="Founder intake funds_available: INR 2,500,000",
        ),
        intake,
    )


def test_background_and_traction_numbers_require_matching_quantity():
    intake = FounderIntake(
        city="Pune",
        founder_background="8 years experience running F&B outlets",
        traction="120 Instagram followers and 40 waitlist signups; charged INR 250 per order",
    )
    # Must NOT accept experience years or vanity metrics as financial quantities.
    for field_name, val, basis in (
        ("price_per_unit", 8, "8 years experience running F&B outlets"),
        ("fixed_monthly_costs", 8, "8 years experience running F&B outlets"),
        ("initial_investment", 8, "8 years experience running F&B outlets"),
        ("monthly_units", 8, "8 years experience running F&B outlets"),
        ("monthly_units", 120, "120 Instagram followers"),
        ("expected_customers", 120, "120 Instagram followers"),
        ("expected_customers", 40, "40 waitlist signups"),
        ("price_per_unit", 120, "120 Instagram followers"),
    ):
        claim = NumericClaim(value=val, tag="founder_input", basis=basis)
        assert not _user_input_is_supported(
            claim, "Specialty cafe", intake=intake, field_name=field_name
        ), f"Should reject {field_name}={val} from {basis!r}"

    # Must accept when text clearly states the matching quantity and currency.
    valid_price = NumericClaim(
        value=250,
        tag="founder_input",
        currency="INR",
        basis="charged INR 250 per order",
    )
    assert _user_input_is_supported(
        valid_price, "Specialty cafe", intake=intake, field_name="price_per_unit"
    )


def test_finance_injects_founder_intake_as_founder_input_for_unit_model():
    async def fake_llm(schema, _system, user):
        assert schema is UnitEconomicsFinanceInputs
        assert "founder_intake" in user
        return UnitEconomicsFinanceInputs(
            price_per_unit=NumericClaim(
                value=250,
                tag="founder_input",
                currency="INR",
                basis="Founder intake expected_price: INR 250",
            ),
            monthly_units=None,
            variable_cost_per_unit=None,
            fixed_monthly_costs=None,
            initial_investment=NumericClaim(
                value=1_500_000,
                tag="founder_input",
                currency="INR",
                basis="Founder intake budget: INR 1,500,000",
            ),
            funds_available=None,
            unit="order",
            currency="INR",
        )

    plan = PlanOutput(
        normalized_idea="Specialty coffee cafe",
        category="specialty cafe",
        geography="Koregaon Park, Pune, India",
        city="Pune",
        locality="Koregaon Park",
        country="India",
        venture_type="offline",
        target_customer="Remote workers",
        revenue_model="transactional",
        revenue_unit="order",
        currency="INR",
    )
    intake = FounderIntake(
        city="Pune",
        area="Koregaon Park",
        budget=1_500_000,
        funds_available=2_500_000,
        venture_type="offline",
        expected_price=250,
    )
    result = asyncio.run(finance_node(
        {
            "idea": "Specialty coffee cafe in Pune",
            "plan": plan,
            "intake": intake,
            "product": None,
            "evidence": [],
        },
        fake_llm,
    ))
    inputs = result["finance_inputs"]
    assert isinstance(inputs, UnitEconomicsFinanceInputs)
    assert inputs.price_per_unit.value == 250
    assert inputs.price_per_unit.tag == "founder_input"
    # budget must NOT be mapped to initial_investment; it stays None unless stated as setup cost.
    assert inputs.initial_investment is None
    assert inputs.funds_available.value == 2_500_000
    assert inputs.funds_available.tag == "founder_input"


def test_api_stream_passes_intake_into_graph_state(tmp_path):
    db_path = str(tmp_path / "phase2-api.sqlite3")
    asyncio.run(initialize_runs_database(db_path))

    class CapturingGraph:
        def __init__(self):
            self.input_state = None

        async def astream(self, input_state, *, stream_mode):
            self.input_state = input_state
            yield {
                "report_output": {
                    "report": Report(node_status={"report": "ok"}),
                    "node_status": {"report": "ok"},
                }
            }

    graph = CapturingGraph()
    app.dependency_overrides[get_runs_db_path] = lambda: db_path
    app.dependency_overrides[get_run_limit] = lambda: 2
    app.dependency_overrides[get_graph_factory] = lambda: lambda: graph
    try:
        async def call():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as client:
                return await client.post(
                    "/api/v2/analyze/stream",
                    json={
                        "idea": "Specialty coffee cafe in Pune",
                        "city": "Pune",
                        "area": "Koregaon Park",
                        "budget": 1_500_000,
                        "funds_available": 2_500_000,
                        "venture_type": "offline",
                        "expected_price": 250,
                    },
                )

        response = asyncio.run(call())
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert graph.input_state["intake"].city == "Pune"
    assert graph.input_state["intake"].budget == 1_500_000
    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    complete = events[-1]
    assert complete["type"] == "workflow_complete"
    assert complete["report"]["intake"]["city"] == "Pune"
