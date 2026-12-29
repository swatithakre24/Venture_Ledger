import pytest
from pydantic import ValidationError

from app.core_logic.checks import (
    currency_mismatch,
    downgrade_unsupported_claim,
    evidence_supports_claim,
    validate_analysis,
)
from app.core_logic.finance_math import (
    break_even_customers,
    calculate_financials,
    calculate_restaurant_financials,
    calculate_unit_financials,
    lifetime_value,
    ltv_to_cac,
    monthly_revenue,
    payback_months,
    runway_months,
    three_year_projection,
)
from app.core_logic.retry import nodes_to_retry
from app.core_logic.scoring import CORE_NODES, SCORING_CONFIG, score_startup
from app.core_logic.state import (
    Evidence,
    FinanceInputs,
    Issue,
    NumericClaim,
    RestaurantFinanceInputs,
    UnitEconomicsFinanceInputs,
)
from app.graph.schemas import ProductPrice


def claim(value: float, tag: str = "assumption", evidence_id: str | None = None):
    return NumericClaim(
        value=value,
        tag=tag,
        evidence_id=evidence_id,
        basis="Test assumption." if tag == "assumption" else None,
    )


def finance(**overrides) -> FinanceInputs:
    values = {
        "price": claim(100),
        "expected_customers": claim(20),
        "cac": claim(100),
        "monthly_churn": claim(0.05),
        "gross_margin": claim(0.8),
        "fixed_monthly_costs": claim(1000),
        "build_months": claim(3),
        "initial_investment": claim(0),
        "funds_available": claim(12000),
    }
    values.update(overrides)
    if any(value.value < 0 for value in values.values()) or values["price"].value <= 0:
        return FinanceInputs.model_construct(**values)
    return FinanceInputs(**values)


def restaurant_claim(value: float, tag: str = "assumption") -> NumericClaim:
    return NumericClaim(
        value=value,
        tag=tag,
        basis="Synthetic test scenario.",
    )


def restaurant_finance(**overrides) -> RestaurantFinanceInputs:
    values = {
        "price": restaurant_claim(500),
        "monthly_orders": restaurant_claim(800),
        "variable_cost_per_order": restaurant_claim(200),
        "operating_days_per_month": restaurant_claim(25),
        "fixed_monthly_costs": restaurant_claim(300_000),
        "initial_investment": restaurant_claim(500_000),
        "funds_available": restaurant_claim(800_000),
        "currency": "INR",
    }
    values.update(overrides)
    return RestaurantFinanceInputs(**values)

def unit_finance(**overrides) -> UnitEconomicsFinanceInputs:
    values = {
        "price_per_unit": restaurant_claim(500),
        "monthly_units": restaurant_claim(800),
        "variable_cost_per_unit": restaurant_claim(200),
        "operating_days_per_month": restaurant_claim(25),
        "fixed_monthly_costs": restaurant_claim(300_000),
        "initial_investment": restaurant_claim(500_000),
        "funds_available": restaurant_claim(800_000),
        "unit": "order",
        "currency": "INR",
    }
    values.update(overrides)
    return UnitEconomicsFinanceInputs(**values)


def test_finance_inputs_allow_supported_zero_values_and_require_assumption_basis():
    inputs = FinanceInputs(
        price=claim(100),
        expected_customers=claim(0),
        cac=claim(0),
        monthly_churn=claim(0),
        gross_margin=claim(0),
        fixed_monthly_costs=claim(0),
        build_months=claim(0),
        initial_investment=claim(0),
        funds_available=claim(0),
    )
    assert inputs.expected_customers.value == 0
    with pytest.raises(ValidationError, match="one-line basis"):
        FinanceInputs(
            price=NumericClaim(value=100, tag="assumption"),
            expected_customers=NumericClaim(value=20, tag="assumption"),
            cac=NumericClaim(value=100, tag="assumption"),
            monthly_churn=NumericClaim(value=0.05, tag="assumption"),
            gross_margin=NumericClaim(value=0.8, tag="assumption"),
            fixed_monthly_costs=NumericClaim(value=1000, tag="assumption"),
            build_months=NumericClaim(value=3, tag="assumption"),
            initial_investment=NumericClaim(value=0, tag="assumption"),
            funds_available=NumericClaim(value=12000, tag="assumption"),
        )


def test_finance_inputs_reject_zero_price_and_negative_values():
    with pytest.raises(ValidationError, match="price must be greater than zero"):
        FinanceInputs(**finance(price=claim(0)).model_dump())
    with pytest.raises(ValidationError, match="cannot be negative"):
        FinanceInputs(**finance(fixed_monthly_costs=claim(-1)).model_dump())


@pytest.mark.parametrize("field", ("monthly_churn", "gross_margin"))
@pytest.mark.parametrize("value", (-0.1, 1.2))
def test_finance_churn_and_margin_reject_values_outside_zero_to_one(field, value):
    values = {
        "price": claim(100),
        "expected_customers": claim(20),
        "cac": claim(100),
        "monthly_churn": claim(0.05),
        "gross_margin": claim(0.8),
        "fixed_monthly_costs": claim(1000),
        "build_months": claim(3),
        "initial_investment": claim(0),
        "funds_available": claim(12000),
    }
    values[field] = claim(value)
    with pytest.raises(ValidationError):
        FinanceInputs(**values)


def evidence(item_id: str, status: str = "ok", snippet: str = "Useful evidence") -> Evidence:
    return Evidence(
        id=item_id,
        source="source",
        query="query",
        snippet=snippet,
        status=status,
    )


def test_claim_tags_are_required_and_consistent():
    with pytest.raises(ValidationError):
        NumericClaim(value=3, tag="evidence")
    with pytest.raises(ValidationError):
        NumericClaim(value=3, tag="assumption", evidence_id="e1")
    assert claim(3, "evidence", "e1").evidence_id == "e1"


def test_numeric_claim_rejects_non_finite_values():
    with pytest.raises(ValidationError):
        NumericClaim(value=float("nan"), tag="assumption")
    with pytest.raises(ValidationError):
        NumericClaim(value=float("inf"), tag="assumption")


def test_finance_math_normal_case():
    inputs = finance(
        fixed_monthly_costs=claim(3000),
        initial_investment=claim(2000),
    )
    assert lifetime_value(inputs) == pytest.approx(1600)
    assert ltv_to_cac(inputs) == pytest.approx(16)
    assert payback_months(inputs) == pytest.approx(1.25)
    assert monthly_revenue(inputs) == 2000
    assert break_even_customers(inputs) == 40
    assert runway_months(inputs) == pytest.approx(10000 / 1500)
    assert three_year_projection(inputs) == [
        {"year": year, "customers": 20, "revenue": 24000}
        for year in (1, 2, 3)
    ]
    model = calculate_financials(inputs)
    assert model["status"] == "ready"
    assert model["monthly_gross_profit"] == pytest.approx(1600)
    assert model["monthly_acquisition_spend"] == pytest.approx(100)
    assert model["monthly_operating_profit_loss"] == pytest.approx(-1500)
    assert model["monthly_cash_burn"] == pytest.approx(1500)
    assert model["capital_after_initial_investment"] == pytest.approx(10000)
    assert model["projection_basis"].startswith("Flat run-rate")


def test_finance_math_zero_and_negative_inputs_are_safe():
    inputs = finance(
        price=claim(-10),
        expected_customers=claim(-1),
        cac=claim(-5),
        monthly_churn=claim(0),
        gross_margin=claim(-0.2),
        fixed_monthly_costs=claim(0),
        build_months=claim(-2),
        funds_available=claim(-1),
    )
    assert lifetime_value(inputs) is None
    assert ltv_to_cac(inputs) is None
    assert payback_months(inputs) == 0
    assert monthly_revenue(inputs) == 0
    assert break_even_customers(inputs) == 0
    assert runway_months(inputs) is None
    assert three_year_projection(inputs)[2]["revenue"] == 0


def test_finance_math_zero_contribution_and_zero_cac():
    inputs = finance(cac=claim(0), gross_margin=claim(0))
    assert payback_months(inputs) == 0
    assert break_even_customers(inputs) is None
    assert ltv_to_cac(inputs) is None


def test_restaurant_model_calculates_order_economics_and_cash_runway():
    result = calculate_restaurant_financials(restaurant_finance())

    assert result["status"] == "ready"
    assert result["monthly_revenue"] == 400_000
    assert result["monthly_variable_costs"] == 160_000
    assert result["contribution_margin_per_order"] == 300
    assert result["contribution_margin_percent"] == 60
    assert result["operating_profit_loss"] == -60_000
    assert result["break_even_monthly_orders"] == 1_000
    assert result["break_even_orders_per_operating_day"] == 40
    assert result["monthly_cash_burn"] == 60_000
    assert result["capital_after_initial_investment"] == 300_000
    assert result["runway_months"] == 5


def test_restaurant_model_withholds_derived_metrics_when_inputs_are_missing():
    result = calculate_restaurant_financials(RestaurantFinanceInputs(
        price=restaurant_claim(500),
        monthly_orders=restaurant_claim(800),
    ))

    assert result["status"] == "insufficient_data"
    assert result["missing_inputs"] == [
        "variable_cost_per_order",
        "operating_days_per_month",
        "fixed_monthly_costs",
        "initial_investment",
        "funds_available",
    ]
    assert "monthly_revenue" not in result
    assert "runway_months" not in result


def test_restaurant_model_accepts_explicit_zero_sales_and_zero_startup_costs():
    result = calculate_restaurant_financials(restaurant_finance(
        monthly_orders=restaurant_claim(0),
        fixed_monthly_costs=restaurant_claim(0),
        initial_investment=restaurant_claim(0),
        funds_available=restaurant_claim(0),
    ))

    assert result["status"] == "ready"
    assert result["monthly_revenue"] == 0
    assert result["operating_profit_loss"] == 0
    assert result["break_even_monthly_orders"] == 0
    assert result["break_even_orders_per_operating_day"] == 0
    assert result["runway_months"] is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("price", -1),
        ("monthly_orders", -1),
        ("variable_cost_per_order", -1),
        ("operating_days_per_month", 0),
        ("operating_days_per_month", 31.5),
        ("fixed_monthly_costs", -1),
        ("initial_investment", -1),
        ("funds_available", -1),
    ],
)
def test_restaurant_model_rejects_negative_or_invalid_inputs(field, value):
    result = calculate_restaurant_financials(restaurant_finance(
        **{field: restaurant_claim(value)},
    ))

    assert result["status"] == "invalid_inputs"
    assert result["validation_issues"]
    assert "monthly_revenue" not in result


def test_restaurant_model_rejects_variable_costs_at_or_above_order_price():
    result = calculate_restaurant_financials(restaurant_finance(
        variable_cost_per_order=restaurant_claim(500),
    ))

    assert result["status"] == "invalid_inputs"
    assert any("lower than price" in issue for issue in result["validation_issues"])
    assert "break_even_monthly_orders" not in result


def test_restaurant_model_reports_underfunding_instead_of_negative_runway():
    result = calculate_restaurant_financials(restaurant_finance(
        initial_investment=restaurant_claim(900_000),
        funds_available=restaurant_claim(800_000),
    ))

    assert result["status"] == "underfunded"
    assert result["capital_shortfall"] == 100_000
    assert result["capital_after_initial_investment"] == 0
    assert result["runway_months"] is None


def test_unit_economics_calculates_transactional_orders_without_customer_aliasing():
    result = calculate_unit_financials(
        unit_finance(),
        model_type="transactional",
        require_operating_days=True,
    )

    assert result["status"] == "ready"
    assert result["monthly_revenue"] == 400_000
    assert result["monthly_variable_costs"] == 160_000
    assert result["monthly_gross_profit"] == 240_000
    assert result["contribution_margin_per_unit"] == 300
    assert result["contribution_margin_percent"] == 60
    assert result["operating_profit_loss"] == -60_000
    assert result["break_even_monthly_units"] == 1_000
    assert result["break_even_units_per_operating_day"] == 40
    assert result["runway_months"] == 5


def test_unit_economics_missing_inputs_withholds_derived_metrics():
    result = calculate_unit_financials(
        UnitEconomicsFinanceInputs(
            price_per_unit=restaurant_claim(500),
            unit="order",
        ),
        model_type="transactional",
        require_operating_days=True,
    )

    assert result["status"] == "insufficient_data"
    assert result["missing_inputs"] == [
        "monthly_units",
        "variable_cost_per_unit",
        "fixed_monthly_costs",
        "initial_investment",
        "funds_available",
        "operating_days_per_month",
    ]
    assert "monthly_revenue" not in result
    assert "runway_months" not in result


def test_services_model_does_not_require_operating_days():
    result = calculate_unit_financials(
        unit_finance(operating_days_per_month=None),
        model_type="services",
    )

    assert result["status"] == "ready"
    assert "break_even_units_per_operating_day" not in result


def test_unit_economics_rejects_negative_values_and_nonpositive_contribution():
    negative = calculate_unit_financials(
        unit_finance().model_copy(update={
            "monthly_units": restaurant_claim(-1),
        }),
        model_type="transactional",
        require_operating_days=True,
    )
    no_contribution = calculate_unit_financials(
        unit_finance().model_copy(update={
            "variable_cost_per_unit": restaurant_claim(500),
        }),
        model_type="transactional",
        require_operating_days=True,
    )

    assert negative["status"] == "invalid_inputs"
    assert no_contribution["status"] == "invalid_inputs"
    assert "break_even_monthly_units" not in no_contribution


def test_legacy_restaurant_inputs_count_as_valid_in_the_scorecard():
    inputs = restaurant_finance()
    evidence_list = [evidence(f"e{index}") for index in range(12)]
    result = score_startup(
        inputs,
        evidence_list,
        named_competitors=["Example Competitor"],
        competitor_evidence_ids=["e1", "e2", "e3"],
        competitor_support_classes=["official_or_product_page"] * 3,
        product_build_months=claim(2),
        regulatory_flag=False,
        risk_exposure=[],
        node_status={node: "ok" for node in CORE_NODES},
        finance_model=calculate_restaurant_financials(inputs),
        market_findings={
            "demand_signals": [{"evidence_ids": [f"e{i}" for i in range(12)]}],
            "pain_points": [],
        },
    )

    assert result.insufficient_data is False
    assert result.confidence_inputs["finance_inputs_valid"] is True
    assert result.confidence_inputs["finance_model_computed"] is True
    assert result.criteria["unit_economics"].value == 2


def test_checks_report_all_four_legacy_checks_and_new_checks():
    inputs = finance(
        price=claim(100),
        expected_customers=claim(1000),
        cac=claim(1000),
        fixed_monthly_costs=claim(200_000),
        initial_investment=claim(0),
        funds_available=claim(2000),
    )
    issues = validate_analysis(
        inputs,
        [evidence("e1", snippet="Example Competitor is a competitor.")],
        tam=claim(10000),
        product_price=claim(150),
        risk_score=claim(2),
        pitch_addresses_risks=False,
        named_competitors=["Example Competitor", "Missing Co"],
        numeric_claims=[
            {"label": "unmarked", "value": 42},
            {"label": "bad reference", "value": 8, "tag": "evidence", "evidence_id": "missing"},
        ],
    )
    assert {(item.target_node, item.severity) for item in issues} >= {
        ("finance", "warning"),  # TAM vs year-3 revenue
        ("finance", "blocker"),  # LTV:CAC
        ("finance", "blocker"),  # runway vs build
        ("pitch", "warning"),
        ("product", "warning"),
        ("competitors", "warning"),
        ("validate", "blocker"),
    }
    assert any("Missing Co" in item.message for item in issues)
    assert any("bad reference" in item.message for item in issues)


def test_checks_accept_consistent_inputs_and_ignore_non_numeric_claims():
    inputs = finance()
    assert validate_analysis(
        inputs,
        [evidence("e1", snippet="Example Competitor source reports 3 locations")],
        product_price=claim(100),
        named_competitors=["Example Competitor"],
        numeric_claims=[
            {"label": "supported", "value": 3, "tag": "evidence", "evidence_id": "e1"},
            {"label": "estimate", "value": 2, "tag": "assumption"},
            {"label": "text", "value": "not numeric"},
        ],
    ) == []


@pytest.mark.parametrize(
    ("value", "snippet"),
    [
        (1200, "The price is ₹1200 per month."),
        (1200, "Plans start at 1,200 monthly."),
        (1200, "Pricing starts at 1.2k per month."),
        (1_200_000, "Revenue reached 12 lakh rupees."),
    ],
)
def test_numeric_evidence_accepts_common_number_formats(value, snippet):
    cited = evidence("numeric", snippet=snippet)
    assert evidence_supports_claim(
        claim(value, "evidence", "numeric"),
        [cited],
    )


def test_unsupported_numeric_evidence_is_downgraded():
    cited = evidence("duration", snippet="The page discusses 60-70 outlets in 2026.")
    original = claim(6, "evidence", "duration")

    downgraded, changed = downgrade_unsupported_claim(original, [cited])

    assert changed is True
    assert downgraded.value == 6
    assert downgraded.tag == "assumption"
    assert downgraded.evidence_id is None
    assert downgraded.basis
    assert not evidence_supports_claim(original, [cited])


def test_currency_mismatch_is_geography_aware():
    usd = evidence("usd", snippet="Plans cost $300/month.")
    inr = evidence("inr", snippet="Plans cost ₹1200/month.")

    assert currency_mismatch("USD", "India (primary)", usd)
    assert not currency_mismatch("INR", "India (primary)", inr)
    assert not currency_mismatch("USD", "Global", usd)


def test_product_price_requires_nonempty_iso_currency():
    with pytest.raises(ValidationError):
        ProductPrice(amount=claim(100), currency="")


def test_checks_tam_and_ltv_cac_fire_and_pass_independently():
    failing = validate_analysis(
        finance(cac=claim(1000)),
        [],
        tam=claim(10000),
    )
    assert {(item.target_node, item.severity) for item in failing} == {
        ("finance", "warning"),
        ("finance", "blocker"),
    }

    passing = validate_analysis(finance(), [], tam=claim(1_000_000))
    assert passing == []


def test_checks_runway_and_risk_pitch_fire_and_pass():
    short_runway = validate_analysis(
        finance(
            fixed_monthly_costs=claim(5000),
            funds_available=claim(2000),
        ),
        [],
        risk_score=claim(2),
        pitch_addresses_risks=False,
    )
    assert {(item.target_node, item.severity) for item in short_runway} == {
        ("finance", "blocker"),
        ("pitch", "warning"),
    }

    buffer_warning = validate_analysis(
        finance(
            fixed_monthly_costs=claim(5000),
            funds_available=claim(20_000),
        ),
        [],
    )
    assert len(buffer_warning) == 1
    assert buffer_warning[0].message.startswith("Runway does not include")

    passing = validate_analysis(
        finance(),
        [],
        risk_score=claim(2),
        pitch_addresses_risks=True,
    )
    assert passing == []


def test_competitor_requires_successful_evidence():
    issues = validate_analysis(
        finance(),
        [evidence("e1", status="error", snippet="Example Competitor")],
        named_competitors=["Example Competitor"],
    )
    assert len(issues) == 1
    assert issues[0].target_node == "competitors"


def test_scoring_is_deterministic_and_configured():
    inputs = finance()
    evidence_list = [evidence(f"e{i}") for i in range(4)]
    healthy_nodes = {node: "ok" for node in CORE_NODES}
    market = {
        "demand_signals": [{"evidence_ids": ["e0", "e1", "e2", "e3"]}],
        "pain_points": [],
    }
    first = score_startup(
        inputs,
        evidence_list,
        tam=claim(1_000_000),
        named_competitors=["A"],
        node_status=healthy_nodes,
        market_findings=market,
    )
    second = score_startup(
        inputs,
        evidence_list,
        tam=claim(1_000_000),
        named_competitors=["A"],
        node_status=healthy_nodes,
        market_findings=market,
    )
    assert first == second
    assert set(first.criteria) == {
        "demand_signal", "market_headroom", "competition",
        "unit_economics", "feasibility", "risk_exposure",
    }
    assert all(0 <= criterion.value <= 5 for criterion in first.criteria.values())
    assert first.total == pytest.approx(
        sum(
            first.criteria[name].value * weight
            for name, weight in SCORING_CONFIG["weights"].items()
        )
    )


def test_competition_score_is_capped_when_competitor_search_is_thin():
    evidence_list = [evidence(f"e{i}") for i in range(5)]
    healthy_nodes = {node: "ok" for node in CORE_NODES}

    one_competitor = score_startup(
        finance(),
        evidence_list,
        named_competitors=["A"],
        competitor_evidence_ids=[f"e{i}" for i in range(5)],
        node_status=healthy_nodes,
    )
    assert one_competitor.criteria["competition"].value == 2
    assert "Fewer than 3 competitors" in one_competitor.criteria["competition"].rule

    thin_evidence = score_startup(
        finance(),
        evidence_list,
        named_competitors=["A", "B", "C"],
        competitor_evidence_ids=["e1", "e2"],
        node_status=healthy_nodes,
    )
    assert thin_evidence.criteria["competition"].value == 2
    assert "fewer than 3 supporting evidence items" in thin_evidence.criteria[
        "competition"
    ].rule


def test_absence_of_competitors_is_not_scored_as_proof_of_low_competition():
    result = score_startup(
        finance(),
        [],
        named_competitors=[],
    )
    criterion = result.criteria["competition"]
    assert criterion.value == 2
    assert "absence is not evidence of absence" in criterion.rule


def test_empty_and_failed_evidence_gives_low_confidence_scorecard():
    inputs = finance()
    healthy_nodes = {node: "ok" for node in CORE_NODES}
    empty_score = score_startup(inputs, [], tam=None, node_status=healthy_nodes)
    failed_score = score_startup(
        inputs,
        [evidence("e1", "error"), evidence("e2", "error")],
        tam=None,
        node_status=healthy_nodes,
    )
    assert empty_score.data_confidence == 0
    assert failed_score.data_confidence == 0
    assert empty_score.criteria["demand_signal"].value == 0
    assert empty_score.total < 3.5


def test_score_confidence_is_share_of_successful_evidence():
    healthy_nodes = {node: "ok" for node in CORE_NODES}
    evidence_list = [
        evidence("ok"),
        evidence("empty", "empty"),
        evidence("error", "error"),
    ]
    result = score_startup(
        finance(),
        evidence_list,
        node_status=healthy_nodes,
        finance_model=calculate_financials(finance()),
        market_findings={
            "demand_signals": [{"evidence_ids": ["ok"]}],
            "pain_points": [],
        },
        named_competitors=["Example Competitor"],
    )
    assert result.data_confidence == pytest.approx(1 / 3)
    assert result.confidence_inputs["successful_evidence"] == 1
    assert result.confidence_inputs["total_evidence"] == 3
    assert result.confidence_inputs["evidence_coverage"] == pytest.approx(1 / 3)
    assert result.confidence_inputs["healthy_core_nodes"] == len(CORE_NODES)
    assert result.confidence_inputs["finance_model_computed"] is True
    assert result.confidence_inputs["claim_support_ratio"] == 0
    assert result.data_confidence == pytest.approx(1 / 3)
    formula = result.confidence_inputs["formula"]
    assert isinstance(formula, str)
    assert "market requires a successful cited insight" in formula.casefold()


def test_zero_claim_support_caps_formula_confidence_without_multiplying_it():
    inputs = finance()
    result = score_startup(
        inputs,
        [evidence("ok"), evidence("empty", "empty")],
        node_status={node: "ok" for node in CORE_NODES},
        finance_model=calculate_financials(inputs),
        market_findings={
            "demand_signals": [{"evidence_ids": ["ok"]}],
            "pain_points": [],
        },
        named_competitors=["Example Competitor"],
    )

    assert result.confidence_inputs["claim_support_ratio"] == 0
    assert result.confidence_inputs["evidence_coverage"] == pytest.approx(0.5)
    assert result.confidence_inputs["node_health_share"] == 1
    assert result.data_confidence == pytest.approx(0.5)
    assert result.confidence_inputs["confidence_label"] == "capped: assumption-based"


def test_all_assumption_claims_cap_confidence_and_prevent_go():
    inputs = finance()
    evidence_list = [evidence(f"e{i}") for i in range(12)]
    market = {
        "demand_signals": [{"evidence_ids": [f"e{i}" for i in range(12)]}],
        "pain_points": [],
    }
    result = score_startup(
        inputs,
        evidence_list,
        tam=claim(1_000_000_000),
        named_competitors=["A", "B", "C"],
        competitor_evidence_ids=["e1", "e2", "e3"],
        competitor_support_classes=["official_or_product_page"] * 3,
        node_status={node: "ok" for node in CORE_NODES},
        finance_model=calculate_financials(inputs),
        market_findings=market,
        risk_exposure=[],
    )

    assert result.total >= SCORING_CONFIG["verdict_thresholds"]["go_at_or_above"]
    assert result.verdict == "NEEDS WORK"
    assert result.data_confidence <= SCORING_CONFIG["assumption_confidence_cap"]
    assert result.confidence_inputs["confidence_label"] == "capped: assumption-based"
    assert result.confidence_inputs["scenario_assumptions"] == [
        "price",
        "market_size",
        "build_months",
        "expected_customers",
        "cac",
        "monthly_churn",
        "gross_margin",
        "fixed_monthly_costs",
        "initial_investment",
        "funds_available",
    ]


def test_evidence_backed_cac_churn_and_margin_can_reach_go():
    inputs = finance(
        price=claim(100, "evidence", "e1"),
        expected_customers=claim(20, "evidence", "e4"),
        cac=claim(100, "evidence", "e1"),
        monthly_churn=claim(0.05, "evidence", "e2"),
        gross_margin=claim(0.8, "evidence", "e3"),
        fixed_monthly_costs=claim(1000, "evidence", "e5"),
        initial_investment=claim(0, "evidence", "e6"),
        funds_available=claim(12000, "evidence", "e7"),
    )
    evidence_list = [evidence(f"e{i}") for i in range(12)]
    result = score_startup(
        inputs,
        evidence_list,
        tam=claim(1_000_000_000),
        named_competitors=["A", "B", "C"],
        competitor_evidence_ids=["e4", "e5", "e6"],
        competitor_support_classes=["official_or_product_page"] * 3,
        node_status={node: "ok" for node in CORE_NODES},
        finance_model=calculate_financials(inputs),
        market_findings={
            "demand_signals": [{"evidence_ids": [f"e{i}" for i in range(12)]}],
            "pain_points": [],
        },
        risk_exposure=[],
    )

    assert result.verdict == "GO"
    assert result.confidence_inputs["claim_support_ratio"] > 0


def test_list_only_competitors_count_at_half_weight():
    inputs = finance()
    result = score_startup(
        inputs,
        [evidence(f"e{i}") for i in range(3)],
        named_competitors=["A", "B", "C"],
        competitor_evidence_ids=["e0", "e1", "e2"],
        competitor_support_classes=[
            "third_party_list",
            "third_party_list",
            "other",
        ],
    )

    assert result.criteria["competition"].inputs["weighted_competitor_count"] == 1
    assert result.criteria["competition"].inputs["non_official_competitor_weight"] == 0.5


def test_demand_score_requires_market_health_and_successful_citations():
    inputs = finance()
    evidence_list = [evidence(f"e{index}") for index in range(12)]
    market = {
        "demand_signals": [{"evidence_ids": [f"e{index}" for index in range(12)]}],
        "pain_points": [],
    }
    nodes = {node: "ok" for node in CORE_NODES}
    healthy = score_startup(
        inputs,
        evidence_list,
        node_status=nodes,
        finance_model=calculate_financials(finance()),
        market_findings=market,
        named_competitors=["Example Competitor"],
    )
    assert healthy.criteria["demand_signal"].value == 5

    nodes["market"] = "degraded"
    degraded = score_startup(
        inputs,
        evidence_list,
        node_status=nodes,
        finance_model=calculate_financials(finance()),
        market_findings=market,
        named_competitors=["Example Competitor"],
    )
    assert degraded.criteria["demand_signal"].value == 1
    assert "capped at 1" in degraded.criteria["demand_signal"].rule


def test_confidence_and_insufficient_data_include_node_health_and_fallbacks():
    evidence_list = [evidence("e1")]
    supported_finance = finance(**{
        name: claim(value, "evidence", "e1")
        for name, value in {
            "price": 100,
            "expected_customers": 20,
            "cac": 100,
            "monthly_churn": 0.05,
            "gross_margin": 0.8,
            "fixed_monthly_costs": 1000,
            "build_months": 3,
            "initial_investment": 0,
            "funds_available": 12000,
        }.items()
    })
    market = {
        "demand_signals": [{"evidence_ids": ["e1"]}],
        "pain_points": [],
    }
    nodes = {node: "ok" for node in CORE_NODES}
    nodes["risk"] = "degraded"
    one_degraded = score_startup(
        supported_finance,
        evidence_list,
        node_status=nodes,
        finance_model=calculate_financials(supported_finance),
        market_findings=market,
        named_competitors=["Example Competitor"],
    )
    assert one_degraded.data_confidence == pytest.approx(5 / 6)
    assert one_degraded.insufficient_data is False

    nodes["market"] = "failed"
    multiple_degraded = score_startup(
        supported_finance,
        evidence_list,
        node_status=nodes,
        finance_model=calculate_financials(supported_finance),
        market_findings=market,
        named_competitors=["Example Competitor"],
    )
    assert multiple_degraded.insufficient_data is True
    assert multiple_degraded.verdict == "INSUFFICIENT DATA"
    assert multiple_degraded.data_confidence <= 0.5
    assert (
        multiple_degraded.confidence_inputs["confidence_label"]
        == "capped: insufficient data"
    )

    fallback = finance(**{
        field: claim(0)
        for field in (
            "price", "expected_customers", "cac", "monthly_churn",
            "gross_margin", "fixed_monthly_costs", "build_months",
            "funds_available",
        )
    })
    fallback_result = score_startup(
        fallback,
        evidence_list,
        node_status={node: "ok" for node in CORE_NODES},
        market_findings=market,
    )
    assert fallback_result.insufficient_data is True
    assert fallback_result.data_confidence <= 0.5


def test_zero_finance_inputs_force_insufficient_data_but_valid_inputs_do_not():
    evidence_list = [evidence("e1")]
    market = {
        "demand_signals": [{"evidence_ids": ["e1"]}],
        "pain_points": [],
    }
    nodes = {node: "ok" for node in CORE_NODES}
    model = calculate_financials(finance())
    valid_result = score_startup(
        finance(),
        evidence_list,
        node_status=nodes,
        finance_model=model,
        market_findings=market,
        named_competitors=["Example Competitor"],
    )
    zero_inputs = finance(**{
        field: claim(0)
        for field in (
            "price", "expected_customers", "cac", "monthly_churn",
            "gross_margin", "fixed_monthly_costs", "build_months",
            "funds_available",
        )
    })
    zero_result = score_startup(
        zero_inputs,
        evidence_list,
        node_status=nodes,
        finance_model=calculate_financials(zero_inputs),
        market_findings=market,
        named_competitors=["Example Competitor"],
    )
    assert valid_result.insufficient_data is False
    assert zero_result.insufficient_data is True
    assert zero_result.verdict == "INSUFFICIENT DATA"


def test_retry_is_blocker_only_unique_and_capped():
    issues = [
        Issue(target_node="finance", severity="blocker", message="first"),
        Issue(target_node="finance", severity="blocker", message="again"),
        Issue(target_node="pitch", severity="warning", message="warn"),
        Issue(target_node="risk", severity="blocker", message="last"),
    ]
    statuses = {"finance": "ok", "risk": "ok"}
    available = {
        "planner", "market", "competitors", "product", "finance", "risk",
    }
    assert nodes_to_retry(issues, 0, statuses, available) == ["finance", "risk"]
    assert nodes_to_retry(issues, 1, statuses, available) == []
    assert nodes_to_retry(issues, 2, statuses, available) == []


def test_retry_skips_unhealthy_or_upstream_missing_nodes():
    issues = [
        Issue(target_node="market", severity="blocker", message="conflict"),
        Issue(target_node="product", severity="blocker", message="conflict"),
    ]
    assert nodes_to_retry(
        issues,
        0,
        {"market": "degraded", "product": "ok"},
        {"planner", "product"},
    ) == []
    assert nodes_to_retry(
        [Issue(target_node="finance", severity="blocker", message="conflict")],
        0,
        {"finance": "failed"},
        {"product", "finance"},
    ) == []
    assert nodes_to_retry([], 0, {}, set()) == []
