import asyncio
from math import ceil
import math

import pytest

from app.core_logic.finance_math import (
    build_owner_decision,
    calculate_loan_emi,
    calculate_scenario_model,
)
from app.core_logic.scoring import CORE_NODES, score_startup
from app.core_logic.state import Evidence, FounderIntake, NumericClaim
from app.graph.finance import (
    _attach_scenarios_and_decision,
    _uses_unit_economics_model,
    finance_node,
)
from app.graph.market import _cost_research_queries, _verify_cost_benchmarks
from app.graph.schemas import CostBenchmark, CustomerProfile, PlanOutput, Report


def _sample_benchmarks() -> list[dict[str, object]]:
    return [
        {
            "category": "deposit",
            "item": "Security deposit (6 months)",
            "frequency": "one_time",
            "unit": "INR",
            "low": 300_000,
            "base": 450_000,
            "high": 600_000,
            "currency": "INR",
            "label": "sourced",
            "basis": "Local listing deposit norm",
            "evidence_id": "cost_1",
            "url": "https://example.test/rent",
        },
        {
            "category": "fit_out",
            "item": "Interior fit-out",
            "frequency": "one_time",
            "unit": "INR",
            "low": 400_000,
            "base": 550_000,
            "high": 750_000,
            "currency": "INR",
            "label": "estimate",
            "basis": "Local contractor range",
        },
        {
            "category": "equipment",
            "item": "Espresso machine and furniture",
            "frequency": "one_time",
            "unit": "INR",
            "low": 250_000,
            "base": 350_000,
            "high": 450_000,
            "currency": "INR",
            "label": "sourced",
            "basis": "Supplier catalog",
            "evidence_id": "cost_2",
            "url": "https://example.test/equip",
        },
        {
            "category": "rent",
            "item": "Monthly rent",
            "frequency": "monthly",
            "unit": "INR/month",
            "low": 55_000,
            "base": 75_000,
            "high": 100_000,
            "currency": "INR",
            "label": "sourced",
            "basis": "KP retail rent listing",
            "evidence_id": "cost_1",
            "url": "https://example.test/rent",
        },
        {
            "category": "salaries",
            "item": "Barista and helper salaries",
            "frequency": "monthly",
            "unit": "INR/month",
            "low": 45_000,
            "base": 60_000,
            "high": 80_000,
            "currency": "INR",
            "label": "estimate",
            "basis": "Local hospitality pay",
        },
        {
            "category": "utilities",
            "item": "Electricity and internet",
            "frequency": "monthly",
            "unit": "INR/month",
            "low": 10_000,
            "base": 15_000,
            "high": 22_000,
            "currency": "INR",
            "label": "estimate",
            "basis": "Commercial utility estimate",
        },
        {
            "category": "marketing",
            "item": "Local ads and social",
            "frequency": "monthly",
            "unit": "INR/month",
            "low": 10_000,
            "base": 20_000,
            "high": 30_000,
            "currency": "INR",
            "label": "estimate",
            "basis": "Local launch campaign budget",
        },
        {
            "category": "inventory",
            "item": "Coffee beans and cups per order",
            "frequency": "per_unit",
            "unit": "INR/order",
            "low": 60,
            "base": 80,
            "high": 100,
            "currency": "INR",
            "label": "estimate",
            "basis": "Ingredient COGS estimate",
        },
        {
            "category": "selling_price",
            "item": "Average ticket",
            "frequency": "per_unit",
            "unit": "INR/order",
            "low": 200,
            "base": 260,
            "high": 320,
            "currency": "INR",
            "label": "sourced",
            "basis": "Local cafe menu comparison",
            "evidence_id": "cost_3",
            "url": "https://example.test/menu",
        },
    ]


def _subscription_benchmarks() -> list[dict[str, object]]:
    return [
        {
            "category": "setup",
            "item": "Initial implementation",
            "frequency": "one_time",
            "unit": "INR",
            "low": 450_000,
            "base": 500_000,
            "high": 600_000,
            "currency": "INR",
            "label": "estimate",
            "basis": "Planning estimate pending vendor quotes.",
        },
        {
            "category": "staff",
            "item": "Engineering and support payroll",
            "frequency": "monthly",
            "unit": "INR/month",
            "low": 80_000,
            "base": 100_000,
            "high": 130_000,
            "currency": "INR",
            "label": "estimate",
            "basis": "Initial staffing estimate pending hiring plan.",
        },
        {
            "category": "cloud_hosting",
            "item": "Cloud hosting",
            "frequency": "monthly",
            "unit": "INR/month",
            "low": 10_000,
            "base": 20_000,
            "high": 30_000,
            "currency": "INR",
            "label": "estimate",
            "basis": "Usage estimate pending cloud quote.",
        },
        {
            "category": "subscription_price",
            "item": "Subscription price per paying account per month",
            "frequency": "monthly",
            "unit": "INR/account/month",
            "low": 8_000,
            "base": 15_000,
            "high": 30_000,
            "currency": "INR",
            "label": "estimate",
            "basis": "Pricing hypothesis; willingness to pay is unvalidated.",
        },
        {
            "category": "customer_acquisition_cost",
            "item": "Customer acquisition cost per new paying account",
            "frequency": "one_time",
            "unit": "INR/new account",
            "low": 25_000,
            "base": 40_000,
            "high": 60_000,
            "currency": "INR",
            "label": "estimate",
            "basis": "Acquisition estimate pending paid-channel test.",
        },
        {
            "category": "support",
            "item": "Variable support cost per account per month",
            "frequency": "per_unit",
            "unit": "INR/account",
            "low": 25,
            "base": 35,
            "high": 50,
            "currency": "INR",
            "label": "estimate",
            "basis": "Support workload estimate pending pilot.",
        },
    ]


def test_verify_cost_benchmarks_downgrades_unsupported_sourced_claims():
    evidence = [
        Evidence(
            id="e1",
            source="web_search",
            query="rent Pune",
            url="https://example.test/rent",
            snippet="Retail rent is INR 75,000 per month in Koregaon Park.",
            status="ok",
        ),
        Evidence(
            id="e2",
            source="web_search",
            query="equipment",
            url="https://example.test/equip",
            snippet="Commercial coffee machines vary by brand.",
            status="ok",
        ),
    ]
    raw = [
        CostBenchmark(
            category="rent",
            item="Shop rent",
            frequency="monthly",
            low=90_000,  # out of order intentionally
            base=75_000,
            high=60_000,
            label="sourced",
            evidence_id="e1",
        ),
        CostBenchmark(
            category="equipment",
            item="Espresso machine",
            frequency="one_time",
            low=200_000,
            base=350_000,
            high=500_000,
            label="sourced",
            evidence_id="e2",
        ),
    ]
    verified = _verify_cost_benchmarks(raw, evidence, "INR")
    assert verified[0].low == 60_000
    assert verified[0].base == 75_000
    assert verified[0].high == 90_000
    assert verified[0].label == "estimate"
    assert verified[0].url == "https://example.test/rent"
    assert verified[0].evidence_id == "e1"
    assert "Partial source support" in verified[0].basis

    assert verified[1].label == "estimate"
    assert verified[1].evidence_id is None
    assert verified[1].url is None
    assert "Downgraded from sourced" in verified[1].basis


def test_cost_range_is_sourced_only_when_source_supports_all_bounds():
    evidence = [
        Evidence(
            id="rent_range",
            source="web_search",
            query="retail rent range",
            url="https://example.test/rent-range",
            snippet=(
                "Retail rent ranges from INR 60,000 to INR 90,000 monthly; "
                "the typical rent is INR 75,000 per month."
            ),
            status="ok",
        )
    ]
    benchmark = CostBenchmark(
        category="rent",
        item="Monthly rent",
        frequency="monthly",
        low=60_000,
        base=75_000,
        high=90_000,
        label="sourced",
        evidence_id="rent_range",
    )
    verified = _verify_cost_benchmarks([benchmark], evidence, "INR")
    assert verified[0].label == "sourced"
    assert verified[0].evidence_id == "rent_range"
    assert verified[0].url == "https://example.test/rent-range"


def test_loan_emi_matches_standard_formula():
    result = calculate_loan_emi(1_000_000, annual_rate_percent=12.0, tenure_months=48)
    r = 0.01
    expected = 1_000_000 * r * ((1 + r) ** 48) / (((1 + r) ** 48) - 1)
    assert result["monthly_emi"] == pytest.approx(round(expected, 2), abs=0.05)
    assert result["total_payment"] == pytest.approx(round(expected * 48, 2), abs=2.0)
    assert result["total_interest"] == pytest.approx(
        round(expected * 48 - 1_000_000, 2), abs=2.0
    )
    assert result["label"] == "calculated"

    zero = calculate_loan_emi(0)
    assert zero["monthly_emi"] == 0.0


def test_scenario_model_computes_capex_wc_contingency_cashflow_and_sensitivity():
    model = calculate_scenario_model(
        _sample_benchmarks(),
        revenue_model="transactional",
        currency="INR",
        unit="order",
        monthly_volume_conservative=1200,
        monthly_volume_base=2000,
        monthly_volume_optimistic=2600,
        operating_days_per_month=26,
        contingency_rate=0.12,
        working_capital_months=6,
    )
    base = model["scenarios"]["base"]
    conservative = model["scenarios"]["conservative"]
    optimistic = model["scenarios"]["optimistic"]

    # Base capex = 450k + 550k + 350k = 1,350,000
    # Base monthly fixed = 75k + 60k + 15k + 20k = 170,000
    # Base 6m WC = 1,020,000
    # Base contingency = 12% * 2,370,000 = 284,400
    # Total = 2,654,400
    inv = base["startup_investment"]
    assert inv["capex_subtotal"] == 1_350_000
    assert inv["working_capital_6m"] == 1_020_000
    assert inv["contingency"] == 284_400
    assert inv["total_investment_required"] == 2_654_400

    # Conservative uses higher costs; upside uses lower costs.
    assert conservative["startup_investment"]["capex_subtotal"] > base["startup_investment"]["capex_subtotal"]
    assert optimistic["startup_investment"]["capex_subtotal"] < base["startup_investment"]["capex_subtotal"]

    # Base unit economics: price=260, var=80, contrib=180, vol=2000
    assert base["monthly_revenue"] == 520_000
    assert base["monthly_variable_costs"] == 160_000
    assert base["monthly_profit"] == 190_000
    assert base["break_even_monthly_units"] == math.ceil(170_000 / 180)
    assert base["break_even_units_per_day"] == math.ceil(math.ceil(170_000 / 180) / 26)
    # 24-month cash flow with ramp-up
    cf = base["cash_flow_24m"]
    assert len(cf) == 24
    assert cf[0]["ramp_factor"] == 0.35
    assert cf[0]["units"] == 700.0
    assert cf[0]["revenue"] == 182_000.0
    expected_payback = next(
        month["month"]
        for month in cf
        if month["cumulative_cash_flow"] >= 0
    )
    assert base["payback_months_ramped"] == expected_payback
    assert "ramped cash-flow" in base["payback_method"]
    assert "simple_payback_months" not in base

    # Sensitivity checks
    sens = base["sensitivity"]
    assert sens["price_down_20"]["monthly_revenue"] == 520_000 * 0.8
    assert sens["volume_down_20"]["monthly_variable_costs"] == 160_000 * 0.8
    assert sens["rent_up_20"]["monthly_fixed_costs"] == 170_000 + (75_000 * 0.2)


def test_scenario_model_uses_one_price_percent_costs_capacity_ramp_and_owner_pay():
    benchmarks = [
        item for item in _sample_benchmarks()
        if item["category"] not in {"inventory", "selling_price"}
    ]
    benchmarks.extend([
        {
            "category": "flower_cost",
            "item": "Flowers per sale unit",
            "frequency": "per_unit",
            "unit": "INR/order",
            "low": 100,
            "base": 120,
            "high": 140,
            "currency": "INR",
            "label": "estimate",
            "basis": "Estimate based on a starter bouquet recipe; validate with supplier quotes.",
        },
        {
            "category": "wastage",
            "item": "Flower spoilage per sale unit",
            "frequency": "per_unit",
            "unit": "INR/order",
            "low": 5,
            "base": 10,
            "high": 15,
            "currency": "INR",
            "label": "estimate",
            "basis": "Estimate pending local inventory and spoilage tracking.",
        },
        {
            "category": "packaging",
            "item": "Packaging per sale unit",
            "frequency": "per_unit",
            "unit": "INR/order",
            "low": 10,
            "base": 12,
            "high": 15,
            "currency": "INR",
            "label": "estimate",
            "basis": "Estimate pending vendor quotes.",
        },
        {
            "category": "delivery",
            "item": "Delivery per sale unit",
            "frequency": "per_unit",
            "unit": "INR/order",
            "low": 15,
            "base": 20,
            "high": 25,
            "currency": "INR",
            "label": "estimate",
            "basis": "Estimate pending delivery partner quotes.",
        },
        {
            "category": "payment_fees",
            "item": "Payment processing fee per sale unit",
            "frequency": "per_unit",
            "unit": "INR/order",
            "low": 5,
            "base": 8,
            "high": 10,
            "currency": "INR",
            "label": "estimate",
            "basis": "Estimate pending payment provider fee schedule.",
        },
        {
            "category": "owner_compensation",
            "item": "Owner compensation",
            "frequency": "monthly",
            "unit": "INR/month",
            "low": 20_000,
            "base": 25_000,
            "high": 30_000,
            "currency": "INR",
            "label": "estimate",
            "basis": "Founder-pay planning estimate; confirm desired owner salary.",
        },
        {
            "category": "industry_margin",
            "item": "Industry gross margin range",
            "frequency": "rate",
            "unit": "percent",
            "low": 50,
            "base": 60,
            "high": 70,
            "currency": "INR",
            "label": "sourced",
            "basis": "Published industry benchmark for this test.",
            "evidence_id": "margin-source",
            "url": "https://example.test/margin",
        },
        {
            "category": "industry_payback",
            "item": "Industry payback range",
            "frequency": "rate",
            "unit": "months",
            "low": 3,
            "base": 4,
            "high": 6,
            "currency": "INR",
            "label": "sourced",
            "basis": "Published industry benchmark for this test.",
            "evidence_id": "payback-source",
            "url": "https://example.test/payback",
        },
        {
            "category": "customer_acquisition_cost",
            "item": "Customer acquisition cost per new paying customer",
            "frequency": "one_time",
            "unit": "INR/new customer",
            "low": 100,
            "base": 150,
            "high": 200,
            "currency": "INR",
            "label": "estimate",
            "basis": "Estimate pending a measured local campaign test.",
        },
    ])
    model = calculate_scenario_model(
        benchmarks,
        revenue_model="transactional",
        unit="bouquet order",
        price_override=260,
        price_label="sourced",
        price_basis="Local comparable bouquet price.",
        price_evidence_id="price-source",
        price_url="https://example.test/price",
        monthly_volume_conservative=100,
        monthly_volume_base=200,
        monthly_volume_optimistic=300,
        reachable_demand_conservative=150,
        reachable_demand_base=250,
        reachable_demand_optimistic=320,
        capacity_conservative=120,
        capacity_base=220,
        capacity_optimistic=350,
        require_reachable_capacity=True,
        require_evidence_based_price=True,
        required_variable_cost_components=(
            "flowers",
            "wastage",
            "packaging",
            "delivery",
            "payment fees",
        ),
        operating_days_per_month=26,
    )

    conservative = model["scenarios"]["conservative"]
    base = model["scenarios"]["base"]
    optimistic = model["scenarios"]["optimistic"]
    assert model["status"] == "ready"
    assert conservative["selling_price"] == 247
    assert base["selling_price"] == 260
    assert optimistic["selling_price"] == 273
    assert base["variable_cost_per_unit"] == pytest.approx(170)
    assert base["variable_cost_percent"] == pytest.approx(
        170 / 260 * 100,
        abs=0.02,
    )
    assert base["owner_pay_included"] is True
    assert base["monthly_volume"] <= min(
        base["reachable_monthly_demand"],
        base["monthly_capacity"],
    )
    assert base["ramp_up_factors"][0] == 0.35
    assert base["ramp_up_factors"][8] == 1.0
    assert base["expected_acquisition_cost_per_new_customer"] == 150
    assert "campaign test" in base["acquisition_cost_basis"]
    assert base["industry_margin_comparison"]["status"] == "outside_sourced_range"
    assert base["industry_payback_comparison"]["status"] == "outside_sourced_range"
    assert base["selling_price_evidence_id"] == "price-source"
    assert base["selling_price_url"] == "https://example.test/price"
    assert all(
        item["basis"] or item["url"]
        for item in [
            *base["fixed_cost_items"],
            *base["variable_cost_items"],
            *base["startup_investment"]["items"],
        ]
    )


def test_transactional_scenario_rejects_volume_above_demand_or_capacity():
    model = calculate_scenario_model(
        _sample_benchmarks(),
        revenue_model="transactional",
        monthly_volume_conservative=100,
        monthly_volume_base=500,
        monthly_volume_optimistic=200,
        reachable_demand_conservative=150,
        reachable_demand_base=400,
        reachable_demand_optimistic=300,
        capacity_conservative=120,
        capacity_base=450,
        capacity_optimistic=250,
        require_reachable_capacity=True,
    )

    assert model["status"] == "invalid_inputs"
    assert model["scenarios"]["base"]["monthly_revenue"] is None
    assert (
        model["scenarios"]["base"]["volume_validation_status"]
        == "exceeds_reachable_demand_or_capacity"
    )
    assert any(
        "exceeds reachable demand" in issue
        for issue in model["validation_issues"]
    )


def test_scenario_model_reports_missing_volume_without_zero_revenue():
    model = calculate_scenario_model(
        _sample_benchmarks(),
        revenue_model="transactional",
        currency="INR",
        unit="order",
    )
    base = model["scenarios"]["base"]
    decision = build_owner_decision(model, currency="INR")

    assert model["status"] == "insufficient_data"
    assert "monthly_sales_volume_base" in model["missing_inputs"]
    assert base["monthly_volume"] is None
    assert base["monthly_revenue"] is None
    assert base["monthly_profit"] is None
    assert base["cash_flow_24m"] == []
    assert decision["status"] == "insufficient_data"
    assert decision["verdict"] == "VALIDATE FIRST"
    assert decision["max_commit_now"] is None
    assert decision["staged_spending"] == []


def test_scenario_model_reports_missing_fixed_costs_without_zero_cost_profit():
    benchmarks = [
        item for item in _sample_benchmarks()
        if item["frequency"] != "monthly"
    ]
    model = calculate_scenario_model(
        benchmarks,
        revenue_model="transactional",
        currency="INR",
        unit="order",
        monthly_volume_conservative=1200,
        monthly_volume_base=2000,
        monthly_volume_optimistic=2600,
    )
    base = model["scenarios"]["base"]

    assert model["status"] == "insufficient_data"
    assert "monthly_fixed_cost_benchmarks" in model["missing_inputs"]
    assert base["monthly_fixed_costs"] is None
    assert base["monthly_profit"] is None
    assert base["break_even_monthly_units"] is None
    assert base["cash_flow_24m"] == []


def test_scenario_model_does_not_invent_missing_variable_costs():
    benchmarks = [
        item for item in _sample_benchmarks()
        if item["category"] != "inventory"
    ]
    model = calculate_scenario_model(
        benchmarks,
        revenue_model="transactional",
        monthly_volume_base=2_000,
    )
    base = model["scenarios"]["base"]
    decision = build_owner_decision(model, currency="INR")

    assert model["status"] == "insufficient_data"
    assert "variable_cost_per_unit" in model["missing_inputs"]
    assert base["monthly_revenue"] == 520_000
    assert base["variable_cost_per_unit"] is None
    assert base["monthly_gross_profit"] is None
    assert base["monthly_profit"] is None
    assert base["contribution_per_unit"] is None
    assert base["break_even_monthly_units"] is None
    assert base["payback_months_ramped"] is None
    assert "Not calculated" in base["payback_reason"]
    assert decision["verdict"] == "VALIDATE FIRST"
    assert any("variable cost per unit" in reason for reason in decision["reasons"])


def test_scenario_model_excludes_area_rates_from_per_unit_costs():
    benchmarks = [
        *_sample_benchmarks(),
        {
            "category": "rent",
            "item": "Commercial shop rent per sq ft",
            "frequency": "per_unit",
            "unit": "INR/sq ft/month",
            "low": 100,
            "base": 125,
            "high": 170,
            "currency": "INR",
            "label": "estimate",
            "basis": "Derived from local listings per square foot.",
        },
        {
            "category": "fit_out",
            "item": "Fit-out per sq ft",
            "frequency": "per_unit",
            "unit": "INR/sq ft",
            "low": 1_200,
            "base": 1_500,
            "high": 1_800,
            "currency": "INR",
            "label": "estimate",
            "basis": "Per-square-foot contractor range.",
        },
    ]

    model = calculate_scenario_model(
        benchmarks,
        revenue_model="transactional",
        price_override=260,
        monthly_volume_base=100,
        unit="cup or food order",
    )
    base = model["scenarios"]["base"]

    assert base["variable_cost_per_unit"] == 80
    assert base["monthly_variable_costs"] == 8_000
    assert base["monthly_gross_profit"] == 18_000
    assert [item["item"] for item in base["variable_cost_items"]] == [
        "Coffee beans and cups per order",
    ]


def test_scenario_model_requires_headcount_for_per_person_monthly_salary():
    benchmarks = [
        {
            **item,
            "item": "Barista salary per staff member",
            "unit": "INR/person/month",
        } if item["category"] == "salaries" else item
        for item in _sample_benchmarks()
    ]
    model = calculate_scenario_model(
        benchmarks,
        revenue_model="transactional",
        price_override=260,
        monthly_volume_base=2_000,
        unit="order",
    )
    base = model["scenarios"]["base"]
    salary = next(
        item for item in base["fixed_cost_items"]
        if item["category"] == "salaries"
    )

    assert model["status"] == "insufficient_data"
    assert "staff_headcount" in model["missing_inputs"]
    assert base["monthly_fixed_costs"] is None
    assert base["monthly_profit"] is None
    assert base["break_even_monthly_units"] is None
    assert base["startup_investment"]["total_investment_required"] is None
    assert salary["included_in_total"] is False
    assert salary["requires_input"] == "staff_headcount"


def test_scenario_model_accepts_monthly_totals_with_explicit_area_and_headcount():
    benchmarks = [
        {
            **item,
            "item": "Commercial rent for 600 sq ft cafe",
            "unit": "per month for whole premises",
        } if item["category"] == "rent" else {
            **item,
            "item": "Cafe payroll, assumed 4 FTE",
            "unit": "monthly total for assumed 4 staff",
            "basis": "Estimate: per staff member rate multiplied by 4 staff.",
        } if item["category"] == "salaries" else item
        for item in _sample_benchmarks()
    ]
    model = calculate_scenario_model(
        benchmarks,
        revenue_model="transactional",
        price_override=260,
        monthly_volume_base=2_000,
        unit="order",
    )
    base = model["scenarios"]["base"]
    rent = next(item for item in base["fixed_cost_items"] if item["category"] == "rent")
    payroll = next(
        item for item in base["fixed_cost_items"]
        if item["category"] == "salaries"
    )

    assert model["status"] == "ready"
    assert "staff_headcount" not in model["missing_inputs"]
    assert "leased_area" not in model["missing_inputs"]
    assert rent["included_in_total"] is True
    assert payroll["included_in_total"] is True


def test_scenario_model_requires_area_for_monthly_rent_rate():
    benchmarks = [
        {
            **item,
            "item": "Commercial rent per sq ft",
            "unit": "INR/sq ft/month",
        } if item["category"] == "rent" else item
        for item in _sample_benchmarks()
    ]
    model = calculate_scenario_model(
        benchmarks,
        revenue_model="transactional",
        price_override=260,
        monthly_volume_base=2_000,
        unit="order",
    )
    base = model["scenarios"]["base"]

    assert model["status"] == "insufficient_data"
    assert "leased_area" in model["missing_inputs"]
    assert base["monthly_fixed_costs"] is None
    assert base["monthly_rent"] is None
    assert base["monthly_profit"] is None


def test_subscription_scenario_excludes_price_and_cac_from_costs_and_investment():
    model = calculate_scenario_model(
        _subscription_benchmarks(),
        revenue_model="subscription",
        currency="INR",
        unit="active paying account",
        monthly_volume_conservative=1,
        monthly_volume_base=4,
        monthly_volume_optimistic=8,
        volume_basis="Unvalidated estimate; no customer evidence supplied.",
    )
    base = model["scenarios"]["base"]

    assert model["status"] == "ready"
    assert base["selling_price"] == 15_000
    assert base["monthly_revenue"] == 60_000
    assert base["monthly_fixed_costs"] == 120_000
    assert [item["item"] for item in base["fixed_cost_items"]] == [
        "Engineering and support payroll",
        "Cloud hosting",
    ]
    assert base["startup_investment"]["capex_subtotal"] == 500_000
    assert base["startup_investment"]["total_investment_required"] == 1_366_400
    assert base["expected_acquisition_cost_per_new_customer"] == 40_000
    assert base["break_even_monthly_units"] == math.ceil(120_000 / (15_000 - 35))
    assert base["break_even_units_per_day"] is None
    assert base["payback_months_ramped"] is None
    assert base["payback_status"] == "not_reached"
    assert "operating profit is not positive" in base["payback_reason"]


@pytest.mark.parametrize(
    ("revenue_model", "uses_unit_economics"),
    [
        ("subscription", False),
        ("transactional", True),
        ("services", True),
        ("other", True),
    ],
)
def test_finance_routing_uses_the_planned_revenue_model(
    revenue_model,
    uses_unit_economics,
):
    plan = PlanOutput(
        normalized_idea="Test venture",
        category="software",
        geography="India",
        country="India",
        venture_type="online",
        target_customer="Businesses",
        revenue_model=revenue_model,
    )
    assert _uses_unit_economics_model({"plan": plan}) is uses_unit_economics


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"monthly_volume_base": -1}, "monthly_volume_base"),
        ({"price_override": 0}, "price_override"),
        ({"contingency_rate": 0.2}, "contingency_rate"),
        ({"operating_days_per_month": 0}, "operating_days_per_month"),
    ],
)
def test_scenario_model_rejects_invalid_inputs(kwargs, message):
    with pytest.raises(ValueError, match=message):
        calculate_scenario_model(_sample_benchmarks(), **kwargs)


def test_scenario_attachment_keeps_missing_benchmarks_explicit():
    plan = PlanOutput(
        normalized_idea="New venture",
        category="business",
        geography="India",
        country="India",
        venture_type="online",
        target_customer="Consumers",
        revenue_model="other",
        revenue_unit="transaction",
        currency="INR",
    )
    result = _attach_scenarios_and_decision(
        {
            "plan": plan,
            "cost_benchmarks": [],
            "cost_volume_estimate": {},
        },
        {
            "finance_model": {"status": "insufficient_data"},
            "node_status": {"finance": "degraded"},
        },
    )

    assert result["finance_model"]["status"] == "insufficient_data"
    assert result["finance_model"]["scenario_status"] == "insufficient_data"
    assert result["finance_model"]["scenario_missing_inputs"]
    assert result["owner_decision"]["verdict"] == "VALIDATE FIRST"
    assert result["owner_decision"]["staged_spending"] == []


def test_owner_decision_rules_go_validate_and_do_not_invest():
    model = calculate_scenario_model(
        _sample_benchmarks(),
        revenue_model="other",
        currency="INR",
        unit="order",
        monthly_volume_conservative=1800,
        monthly_volume_base=2400,
        monthly_volume_optimistic=3000,
        operating_days_per_month=26,
    )
    assert model["model_type"] == "mixed_or_other"

    # Adequate funds + budget + sourced ratio >= 0.4 + good payback -> GO (or VALIDATE FIRST if downside negative)
    decision_tight = build_owner_decision(
        model,
        funds_available=500_000,
        founder_budget=600_000,
        currency="INR",
    )
    assert decision_tight["verdict"] == "DO NOT INVEST YET"
    assert decision_tight["budget_comparison"]["founder_budget"] == 600_000
    assert decision_tight["funding_options"]["loan"]["monthly_emi"] > 0
    assert len(decision_tight["staged_spending"]) == 3

    decision_without_funds = build_owner_decision(model)
    assert decision_without_funds["funding_options"]["own_funds"]["amount"] is None
    assert decision_without_funds["funding_options"]["investor"]["amount_needed"] is None
    assert decision_without_funds["funding_options"]["loan"]["monthly_emi"] is None
    assert "not supplied" in decision_without_funds["funding_options"]["own_funds"]["basis"]

    # Loss-making base -> DO NOT INVEST YET
    loss_model = calculate_scenario_model(
        _sample_benchmarks(),
        revenue_model="other",
        currency="INR",
        unit="order",
        monthly_volume_conservative=100,
        monthly_volume_base=200,
        monthly_volume_optimistic=300,
    )
    assert build_owner_decision(loss_model, currency="INR")["verdict"] == "DO NOT INVEST YET"

    # Unsourced-heavy benchmarks -> VALIDATE FIRST (never GO)
    estimate_only = [{**b, "label": "estimate", "evidence_id": None, "url": None} for b in _sample_benchmarks()]
    est_model = calculate_scenario_model(
        estimate_only,
        revenue_model="other",
        currency="INR",
        unit="order",
        monthly_volume_conservative=2200,
        monthly_volume_base=2600,
        monthly_volume_optimistic=3200,
    )
    decision_est = build_owner_decision(
        est_model,
        funds_available=5_000_000,
        founder_budget=5_000_000,
        currency="INR",
    )
    assert decision_est["verdict"] == "VALIDATE FIRST"
    assert any("sourced" in r.casefold() for r in decision_est["reasons"])


def test_unsourced_cost_benchmarks_lower_confidence_score():
    evidence = [Evidence(id=f"e{i}", source="web", query="q", snippet="ok", status="ok") for i in range(6)]
    common_kwargs = dict(
        named_competitors=["A", "B", "C"],
        competitor_evidence_ids=["e0", "e1", "e2"],
        competitor_support_classes=["official_or_product_page"] * 3,
        node_status={n: "ok" for n in CORE_NODES},
        market_findings={"demand_signals": [{"evidence_ids": ["e0", "e1", "e2"]}], "pain_points": []},
    )
    sourced_score = score_startup(
        None,
        evidence,
        cost_benchmarks=[{"label": "sourced"}, {"label": "sourced"}],
        **common_kwargs,
    )
    estimate_score = score_startup(
        None,
        evidence,
        cost_benchmarks=[{"label": "estimate"}, {"label": "estimate"}],
        **common_kwargs,
    )
    assert estimate_score.data_confidence < sourced_score.data_confidence
    assert estimate_score.confidence_inputs["cost_benchmark_sourced_ratio"] == 0.0


def test_cost_research_queries_vary_by_venture_type():
    offline_plan = PlanOutput(
        normalized_idea="Cafe", category="specialty cafe", geography="Pune, India",
        city="Pune", locality="Koregaon Park", country="India", venture_type="offline",
        target_customer="Remote workers",
    )
    saas_plan = PlanOutput(
        normalized_idea="B2B SaaS", category="inventory SaaS", geography="India",
        country="India", venture_type="online", target_customer="SMBs", revenue_model="subscription",
    )
    offline_q = " ".join(_cost_research_queries(offline_plan)).casefold()
    saas_q = " ".join(_cost_research_queries(saas_plan)).casefold()
    assert "rent per sq ft" in offline_q
    assert "koregaon park" in offline_q
    assert "cloud hosting" in saas_q


def test_finance_node_other_model_uses_fallback_calculator_with_benchmarks():
    plan = PlanOutput(
        normalized_idea="Hybrid cafe and events space",
        category="cafe events",
        geography="Koregaon Park, Pune, India",
        city="Pune",
        locality="Koregaon Park",
        country="India",
        venture_type="hybrid",
        target_customer="Professionals",
        revenue_model="other",
        revenue_unit="booking",
        currency="INR",
    )
    benchmarks = [CostBenchmark.model_validate(item) for item in _sample_benchmarks()]
    intake = FounderIntake(city="Pune", budget=2_000_000, funds_available=3_000_000)

    async def unused_llm(*_args):
        raise AssertionError("Should not call LLM for fallback scenario model")

    result = asyncio.run(finance_node(
        {
            "idea": "Hybrid cafe and events space",
            "plan": plan,
            "intake": intake,
            "cost_benchmarks": benchmarks,
            "cost_volume_estimate": {"low": 1000, "base": 1800, "high": 2400, "basis": "Estimated capacity"},
            "evidence": [],
        },
        unused_llm,
    ))
    assert result["node_status"]["finance"] == "ok"
    assert result["finance_model"]["fallback_calculator_used"] is True
    assert result["finance_model"]["model_type"] == "mixed_or_other"
    assert "scenarios" in result["finance_model"]
    assert "owner_decision" in result["finance_model"]
    assert result["owner_decision"]["verdict"] in {"GO", "VALIDATE FIRST", "DO NOT INVEST YET"}


def test_old_saved_report_loads_without_phase4_fields():
    report = Report.model_validate({"node_status": {"report": "ok"}})
    assert report.cost_benchmarks == []
    assert report.customer_profile is None
    assert report.owner_decision == {}


def test_flower_shop_gets_labeled_price_cost_and_capacity_planning_estimates():
    plan = PlanOutput(
        normalized_idea="Flower shop in Bhawarkua",
        category="flower shop",
        geography="Bhawarkua, Indore, India",
        city="Indore",
        locality="Bhawarkua",
        venture_type="offline",
        target_customer="Local residents and students",
        revenue_model="transactional",
        revenue_unit="bouquet order",
    )
    rate_fee = CostBenchmark(
        category="payment_fees",
        item="Payment processing fee",
        frequency="rate",
        unit="percent of order value",
        low=1.8,
        base=2.0,
        high=2.5,
        label="estimate",
        basis="Test estimate pending a payment-provider quote.",
    )
    intake = FounderIntake(
        city="Indore",
        area="Bhawarkua",
        budget=500_000,
    )
    result = _attach_scenarios_and_decision(
        {
            "idea": "I want to open a flower shop in Bhawarkua, Indore",
            "plan": plan,
            "intake": intake,
            "cost_benchmarks": [rate_fee],
            "cost_volume_estimate": {},
            "evidence": [],
        },
        {"finance_model": {"status": "insufficient_data"}},
    )

    model = result["finance_model"]
    base = model["scenarios"]["base"]
    assumptions = model["planning_assumptions"]
    payment_fee = next(
        item
        for item in base["variable_cost_items"]
        if item["category"] == "payment_fees"
    )

    assert model["scenario_status"] == "ready"
    assert base["selling_price"] == 499
    assert base["variable_cost_per_unit"] > 0
    assert payment_fee["amount"] == pytest.approx(9.98)
    assert base["break_even_monthly_units"] > 0
    assert base["operating_days_per_month"] == 26
    assert base["break_even_units_per_day"] == ceil(
        base["break_even_monthly_units"] / 26
    )
    assert assumptions["operating_days_per_month"] == 26
    assert base["startup_investment"]["total_investment_required"] > 0
    assert base["owner_pay_included"] is False
    assert assumptions["price_per_sale"]["basis"].startswith("Planning assumption:")
    assert assumptions["area_sqft"]["value"] == 200
    assert len(assumptions["price_recommendations"]) == 3
    assert all(
        item["suggested_price"] > 0
        and item["label"] == "Suggested price: test before launch"
        for item in assumptions["price_recommendations"]
    )
    assert intake.funds_available is None


def test_flower_shop_uses_labeled_one_staff_assumption_for_salary_per_person():
    plan = PlanOutput(
        normalized_idea="Flower shop in Bhawarkua",
        category="flower shop",
        geography="Bhawarkua, Indore, India",
        city="Indore",
        locality="Bhawarkua",
        venture_type="offline",
        target_customer="Local residents and students",
        revenue_model="transactional",
        revenue_unit="bouquet order",
    )
    intake = FounderIntake(
        city="Indore",
        area="Bhawarkua",
        budget=500_000,
    )
    state = {
        "idea": "I want to open a flower shop in Bhawarkua, Indore",
        "plan": plan,
        "intake": intake,
        "cost_benchmarks": [
            {
                "category": "salaries",
                "item": "Florist staff salary per person",
                "frequency": "monthly",
                "unit": "INR/person/month",
                "low": 14_000,
                "base": 21_000,
                "high": 24_000,
                "currency": "INR",
                "label": "estimate",
                "basis": "Planning salary range for one florist staff member.",
                "requires_input": "staff_headcount",
            },
            {
                "category": "salaries",
                "item": "Owner / Founder Salary",
                "frequency": "monthly",
                "unit": "INR/month",
                "low": 25_000,
                "base": 30_000,
                "high": 35_000,
                "currency": "INR",
                "label": "estimate",
                "basis": "Planning assumption for owner compensation.",
            },
        ],
        "cost_volume_estimate": {},
        "evidence": [],
    }
    result = _attach_scenarios_and_decision(
        state,
        {"finance_model": {"status": "insufficient_data"}},
    )

    model = result["finance_model"]
    base = model["scenarios"]["base"]
    staff_cost = next(
        item for item in base["fixed_cost_items"]
        if item["item"] == "Florist staff salary per person"
    )
    owner_cost = next(
        item for item in base["fixed_cost_items"]
        if item["item"] == "Owner / Founder Salary"
    )

    assert model["scenario_status"] == "ready"
    assert model["status"] == "ready"
    assert model["planning_assumptions"]["staff_count"]["value"] == 1
    assert model["planning_assumptions"]["salary_per_staff_month"] == 21_000
    assert staff_cost["amount"] == 21_000
    assert staff_cost["included_in_total"] is True
    assert staff_cost["requires_input"] is None
    assert owner_cost["amount"] == 30_000
    assert base["monthly_fixed_costs"] is not None
    assert base["break_even_units_per_day"] is not None
    assert base["startup_investment"]["total_investment_required"] is not None
    assert result["owner_decision"]["budget_comparison"]["funds_available"] is None

    from app.graph.pitch import _fallback_pitch
    from app.graph.report import _fallback_report

    pitch = _fallback_pitch({**state, **result})
    pitch_estimates = [
        item.text for item in pitch.financials_and_assumptions.estimates
    ]
    assert any(
        "break-even" in text and "operating day" in text
        for text in pitch_estimates
    )
    assert any("startup investment" in text for text in pitch_estimates)
    assert any(
        "profit and payback depend on reaching this modeled volume" in text
        for text in pitch_estimates
    )

    fallback_report = _fallback_report({**state, **result})
    report_estimates = fallback_report.financial_feasibility.estimates
    assert any(
        "break-even sales per operating day" in item.text.casefold()
        for item in report_estimates
    )
    assert any(
        "startup investment" in item.text.casefold()
        for item in report_estimates
    )
    assert any(
        "profit and payback depend on reaching this modeled volume" in (item.basis or "").casefold()
        for item in report_estimates
    )
