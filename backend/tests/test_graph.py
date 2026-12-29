import asyncio
from collections.abc import Callable
import json
from pathlib import Path

import pytest

from app.core.config import settings
from app.core_logic.state import (
    Evidence,
    FinanceInputs,
    FounderIntake,
    Issue,
    NumericClaim,
    RestaurantFinanceInputs,
    Scorecard,
    UnitEconomicsFinanceInputs,
)
from app.graph.competitors import (
    _follow_up_relevance_search,
    _support_class,
    _verified_competitors,
    competitors_node,
)
from app.graph.graph import build_graph
from app.graph.market import _filter_findings
from app.graph.market import _check_market_size
from app.graph.planner import ensure_geography_queries
from app.graph.product import _clean_product, _merge_product_outputs, product_node
from app.graph.finance import _attach_scenarios_and_decision, finance_node
from app.graph.pitch import (
    _clean_investor_pitch,
    _fallback_pitch,
    _unsupported_numbers,
)
from app.graph.risk import _calibrate_regulatory_flag, risk_node
from app.graph.report import (
    _clean_report,
    _dedupe_report_claims,
    _fallback_report,
    report_node,
)
from app.graph.schemas import (
    CitedInsight,
    Competitor,
    CompetitorGap,
    CompetitorsOutput,
    CostBenchmark,
    CostResearchOutput,
    DraftReportStatement,
    FeasibilityReportDraft,
    FeasibilitySectionDraft,
    InvestorPitchDraft,
    InvestorPitchSectionDraft,
    MarketFindings,
    MVPFeatures,
    PlanOutput,
    ProductCoreOutput,
    ProductRoadmapOutput,
    ProductTechStackOutput,
    PitchSummary,
    InvestorPitch,
    ProductPlan,
    ProductPrice,
    Report,
    Risk,
    RiskRegister,
    RoadmapPhase,
    ReportSection,
    ReportStatement,
    StartupFeasibilityReport,
    StartupFeasibilityReport,
    TechStackItem,
)
from app.llm import LLMCallError
from app.graph.validate import validate_node


EXPECTED_GRAPH_WEB_SEARCHES = {
    "restaurant SaaS India demand",
    "restaurant management software India pricing",
    "restaurant software local vendors India",
    "startup developer designer salaries monthly India",
    "cloud hosting software tools monthly cost startup India",
    "restaurant software local business licences permits and operating rules  India",
    "digital marketing CAC ad cost India",
    "restaurant software pricing plans monthly India",
    "Vendor Alpha pricing India",
    "best restaurant software comparison India",
    "restaurant software competitors pricing India",
    "top restaurant software alternatives India",
}


def claim(value: float, tag: str = "assumption") -> NumericClaim:
    return NumericClaim(
        value=value,
        tag=tag,
        basis="Test assumption." if tag == "assumption" else None,
    )

def user_claim(value: float, basis: str) -> NumericClaim:
    return NumericClaim(value=value, tag="user_input", basis=basis)


def competitor_plan(
    *,
    category: str = "restaurant POS software",
    target_customer: str = "Indian restaurant owners",
    geography: str = "India",
) -> PlanOutput:
    return PlanOutput(
        normalized_idea="Restaurant POS product",
        category=category,
        geography=geography,
        target_customer=target_customer,
    )


def finance_inputs(*, expensive: bool = False) -> FinanceInputs:
    cac = 100_000 if expensive else 100
    funds = 1_000 if expensive else 12_000
    return FinanceInputs(
        price=user_claim(100, "100"),
        expected_customers=user_claim(20, "20"),
        cac=user_claim(cac, str(cac)),
        monthly_churn=user_claim(0.05, "0.05"),
        gross_margin=user_claim(0.8, "0.8"),
        fixed_monthly_costs=user_claim(1_000, "1000"),
        build_months=user_claim(3, "3"),
        initial_investment=user_claim(0, "0"),
        funds_available=user_claim(funds, str(funds)),
    )


class FakeLLM:
    def __init__(
        self,
        *,
        fail_schemas: set[str] | None = None,
        finance_factory: Callable[[int], FinanceInputs] | None = None,
        keyword_query: str = "restaurant software market",
        invented_pitch_number: str | None = None,
    ) -> None:
        self.fail_schemas = fail_schemas or set()
        self.finance_factory = finance_factory or (lambda _count: finance_inputs())
        self.keyword_query = keyword_query
        self.invented_pitch_number = invented_pitch_number
        self.calls: list[str] = []
        self.finance_prerequisites: list[set[str]] = []
        self.finance_calls = 0

    async def __call__(self, schema, _system: str, _user: str):
        name = schema.__name__
        self.calls.append(name)
        if name == "FinanceInputs":
            self.finance_calls += 1
            self.finance_prerequisites.append(set(self.calls))
        if name in self.fail_schemas:
            raise RuntimeError(f"fake {name} failure")
        if schema is PlanOutput:
            return PlanOutput(
                normalized_idea="AI SaaS for Indian restaurants",
                category="restaurant software",
                geography="India",
                target_customer="Independent restaurants",
                revenue_model="subscription",
                revenue_unit="restaurant",
                revenue_streams=["Subscription fees"],
                web_queries=["restaurant SaaS India demand"],
                keyword_queries=[self.keyword_query],
                competitor_queries=["restaurant management software India pricing"],
            )
        if schema is MarketFindings:
            return MarketFindings(
                summary="Vendor Alpha serves independent restaurants.",
                summary_evidence_ids=["mkt_r0_001"],
                demand_signals=[
                    CitedInsight(
                        text="Restaurants need better workflows.",
                        evidence_ids=["mkt_r0_001", "unknown-market-id"],
                    )
                ],
                pain_points=[
                    CitedInsight(
                        text="Restaurants use workflow tools.",
                        evidence_ids=["mkt_r0_001"],
                    )
                ],
                market_size_estimate=claim(1_000_000),
            )
        if schema is CostResearchOutput:
            return CostResearchOutput()
        if schema is CompetitorsOutput:
            return CompetitorsOutput(competitors=[
                Competitor(
                    name="Vendor Alpha",
                    url="https://example.test/vendor-alpha",
                    pricing_text="Pricing available",
                    strengths=["Established product"],
                    weaknesses=["Limited automation"],
                    gap="Restaurant-specific workflows",
                    evidence_ids=["unknown-competitor-id"],
                )
            ])
        if schema is ProductCoreOutput:
            return ProductCoreOutput(
                positioning="Restaurant workflow automation",
                ideal_customer="Independent Indian restaurants with multiple daily orders",
                pricing_hypothesis=ProductPrice(
                    amount=claim(100),
                    currency="INR",
                    unit="per restaurant per month",
                ),
                mvp_features=MVPFeatures(
                    must_have=["Order tracking", "Daily reports"],
                    later=["Inventory forecasts"],
                ),
                build_months=claim(3),
            )
        if schema is ProductRoadmapOutput:
            return ProductRoadmapOutput(
                roadmap=[RoadmapPhase(
                    name="MVP",
                    outcome="Launch core workflows",
                    months=claim(3),
                )],
            )
        if schema is ProductTechStackOutput:
            return ProductTechStackOutput(
                tech_stack=[TechStackItem(name="Python", reason="Backend services")],
            )
        if schema is RiskRegister:
            return RiskRegister(
                risks=[Risk(
                    description="Restaurants may resist changing workflows",
                    category="operational",
                    likelihood=3,
                    impact=4,
                    mitigation="Pilot with target restaurants",
                    assumption=True,
                )],
                regulatory_flag=False,
                regulatory_notes="No material regulatory issue identified.",
            )
        if schema is InvestorPitchDraft:
            number = self.invented_pitch_number
            if number:
                return InvestorPitchDraft(
                    sections=[InvestorPitchSectionDraft(
                        section="venture_overview",
                        statements=[DraftReportStatement(
                            kind="assumptions",
                            text=f"AI restaurant workflows with {number} locations.",
                            basis="Generated assumption for a detector test.",
                        )],
                    )],
                )
            return InvestorPitchDraft()
        if schema is FeasibilityReportDraft:
            return FeasibilityReportDraft(
                sections=[FeasibilitySectionDraft(
                    section="executive_summary",
                    statements=[DraftReportStatement(
                        kind="recommendations",
                        text="Validate demand before committing to a full launch.",
                    )],
                )],
            )
        if schema is FinanceInputs:
            return self.finance_factory(self.finance_calls)
        raise AssertionError(f"Unexpected schema: {name}")


def make_tools(
    *,
    fail: bool = False,
    short_keyword_only: bool = False,
    fail_read_urls: set[str] | None = None,
    second_competitor_url: bool = False,
):
    calls: dict[str, list[str]] = {
        "web_search": [],
        "read_url": [],
        "hacker_news": [],
        "google_trends": [],
    }

    def result(source: str, query: str, *, status: str = "ok", url=None, snippet=None):
        return [Evidence(
            id=f"raw-{source}",
            source=source,
            query=query,
            url=url,
            snippet=snippet or (
                "Vendor Alpha serves independent restaurants and offers workflow tools."
            ),
            status="error" if fail else status,
        )]

    async def web_search(query: str, max_results: int = 5):
        calls["web_search"].append(query)
        if query.casefold().startswith("vendor alpha pricing"):
            url = "https://vendor-alpha.example/pricing"
        elif second_competitor_url and "local vendors" in query.casefold():
            url = "https://example.test/local"
        else:
            url = "https://example.test/vendor-alpha"
        return result(
            "web_search",
            query,
            url=url,
        )

    async def read_url(url: str, query: str | None = None):
        calls["read_url"].append(url)
        if fail or (fail_read_urls is not None and url in fail_read_urls):
            return result(
                "jina_reader",
                query or url,
                status="error",
                url=url,
                snippet="Reader timed out after one retry.",
            )
        return result("jina_reader", query or url)

    async def hacker_news(query: str, max_results: int = 5):
        calls["hacker_news"].append(query)
        empty = short_keyword_only and len(query.split()) > 2
        return result(
            "hacker_news",
            query,
            status="empty" if empty and not fail else "ok",
        )

    async def google_trends(keyword: str, geo: str = "IN"):
        calls["google_trends"].append(keyword)
        empty = short_keyword_only and len(keyword.split()) > 2
        return result(
            "google_trends",
            keyword,
            status="empty" if empty and not fail else "ok",
            snippet="direction=rising; relative_index=65",
        )

    return {
        "web_search": web_search,
        "read_url": read_url,
        "hacker_news": hacker_news,
        "google_trends": google_trends,
    }, calls


def invoke(llm: FakeLLM, tools):
    graph = build_graph(llm, tools)
    return asyncio.run(graph.ainvoke({
        "idea": (
            "AI SaaS for Indian restaurants: price 100, customers 20, CAC 100 or "
            "100000, monthly churn 0.05, gross margin 0.8, fixed monthly costs 1000, "
            "build 3 months, initial investment 0, and funds available 1000 or 12000."
        ),
        "evidence": [],
        "issues": [],
        "node_status": {},
        "retry_count": 0,
    }))


def test_happy_path_fans_in_branches_and_builds_deterministic_report():
    llm = FakeLLM()
    tools, calls = make_tools()
    result = invoke(llm, tools)
    report = result["report"]

    assert report.scorecard is not None
    assert sum(item.weight for item in report.scorecard.criteria.values()) == pytest.approx(1)
    assert report.scorecard.total == pytest.approx(round(
        sum(item.value * item.weight for item in report.scorecard.criteria.values()),
        2,
    ))
    assert report.market.summary == "Vendor Alpha serves independent restaurants."
    assert [item.name for item in report.competitors] == ["Vendor Alpha"]
    assert set(report.node_status) >= {
        "planner", "market", "competitors", "finance", "validate", "report",
    }
    assert {"MarketFindings", "CompetitorsOutput"} <= llm.finance_prerequisites[0]
    assert len(result["evidence"]) == len({item.id for item in result["evidence"]})
    assert report.finance_model["monthly_revenue"] == (
        report.finance_inputs.price.value
        * report.finance_inputs.expected_customers.value
    )
    assert report.finance_model["ltv_cac"] == 16
    assert report.finance_model["runway_months"] is None
    assert report.investor_pitch is not None
    assert report.finance_inputs.price.value == report.product.pricing_hypothesis.amount.value
    assert len(report.product.competitor_gaps) == 1
    assert report.product.competitor_gaps[0].evidence_ids == (
        report.competitors[0].evidence_ids
    )
    assert set(calls["web_search"]) == EXPECTED_GRAPH_WEB_SEARCHES
    assert len(calls["web_search"]) == len(EXPECTED_GRAPH_WEB_SEARCHES)
    assert calls["read_url"] == [
        "https://example.test/vendor-alpha",
        "https://vendor-alpha.example/pricing",
    ]
    assert any(
        item.source == "jina_reader"
        and item.query == "restaurant management software India pricing"
        for item in result["evidence"]
    )
    assert report.product is not None
    assert report.node_status["product"] == "ok"
    assert {
        "ProductCoreOutput",
        "ProductRoadmapOutput",
        "ProductTechStackOutput",
    } <= set(llm.calls)
    assert report.risk_register is not None
    assert report.risk_exposure[0].exposure == 12
    assert report.investor_pitch is not None
    assert report.feasibility_report is not None
    assert report.feasibility_report.financial_feasibility.estimates
    assert report.feasibility_report.validation_experiments.recommendations
    assert set(report.node_status) >= {"product", "risk", "pitch"}


def test_investor_pitch_is_draft_for_review_and_reuses_report_financials():
    result = invoke(FakeLLM(), make_tools()[0])
    report = result["report"]
    pitch = report.investor_pitch

    assert pitch is not None
    assert pitch.readiness == "draft_for_review"
    assert pitch.before_you_present
    assert all(
        not getattr(pitch, section_name).open_questions
        for section_name in (
            "venture_overview",
            "problem_and_customers",
            "solution_and_value",
            "product_or_service",
            "market_opportunity",
            "business_model",
            "competition_and_differentiation",
            "go_to_market",
            "traction_and_validation",
            "financials_and_assumptions",
            "funding_requirement_and_use",
            "funding_milestones",
            "team_and_capability",
            "risks",
            "investment_proposition",
            "closing_statement",
        )
    )
    assert any("dated customer evidence" in item.casefold() for item in pitch.before_you_present)
    assert any("funding instrument" in item.casefold() for item in pitch.before_you_present)
    assert any("founder names" in item.casefold() for item in pitch.before_you_present)
    financial_estimates = pitch.financials_and_assumptions.estimates
    assert any(
        statement.text
        == (
            f"Modeled monthly revenue: "
            f"{report.finance_model['monthly_revenue']:g} INR / month."
        )
        for statement in financial_estimates
    )


def test_investor_pitch_schema_survives_report_api_json_serialization():
    pitch = InvestorPitch(
        venture_overview=ReportSection(
            user_inputs=[ReportStatement(
                text="Founder-supplied venture overview.",
                basis="Founder brief.",
            )],
        ),
        team_and_capability=ReportSection(
            open_questions=["Provide founder experience and responsibilities."],
        ),
    )
    serialized_report = Report(investor_pitch=pitch).model_dump_json()
    restored = Report.model_validate_json(serialized_report)

    assert restored.investor_pitch == pitch


def test_funding_ask_uses_founder_input_or_labeled_base_case_estimate():
    base_model = {
        "status": "ready",
        "currency": "INR",
        "unit": "orders",
        "break_even_monthly_units": 80,
        "break_even_units_per_operating_day": 4,
        "scenarios": {
            "base": {
                "startup_investment": {
                    "total_investment_required": 125_000,
                    "items": [],
                },
            },
        },
    }
    founder_pitch = _fallback_pitch({
        "idea": "A cafe serving weekday lunches.",
        "intake": FounderIntake(funding_ask=200_000),
        "finance_model": base_model,
    })
    estimated_pitch = _fallback_pitch({
        "idea": "A cafe serving weekday lunches.",
        "finance_model": base_model,
    })

    founder_ask = founder_pitch.funding_requirement_and_use.user_inputs
    estimated_ask = estimated_pitch.funding_requirement_and_use.estimates
    assert any("Founder-requested funding amount: INR 200000" in item.text for item in founder_ask)
    assert not any("Founder-requested funding amount" in item.text for item in estimated_ask)
    assert any(
        "Estimated capital required (base case): INR 125000" in item.text
        and "not yet approved" in item.text
        for item in estimated_ask
    )
    assert any(
        item.text.startswith("Break-even monthly orders:")
        for item in founder_pitch.financials_and_assumptions.estimates
    )


def test_cost_benchmark_numbers_are_supported_but_unprovided_numbers_are_not():
    benchmark = CostBenchmark(
        category="equipment",
        item="Kitchen equipment",
        frequency="one_time",
        low=10_000,
        base=20_000,
        high=30_000,
        currency="INR",
        label="estimate",
        basis="Illustrative local quote range for the test.",
    )
    state = {
        "cost_benchmarks": [benchmark],
        "finance_model": {},
        "evidence": [],
    }
    supported = InvestorPitch(venture_overview=ReportSection(estimates=[
        ReportStatement(
            text="Kitchen setup is estimated at INR 10,000 to 30,000.",
            basis="Supplied low/high cost benchmark.",
        )
    ]))
    invented = InvestorPitch(venture_overview=ReportSection(estimates=[
        ReportStatement(
            text="The launch will require INR 99,000.",
            basis="No supplied benchmark supports this value.",
        )
    ]))

    assert _unsupported_numbers(supported, state) == []
    assert _unsupported_numbers(invented, state) == ["99,000"]


def test_decision_summary_financial_ranges_and_deduplication_keep_traceability():
    scenarios = {
        case: {
            "startup_investment": {
                "total_investment_required": amount,
                "items": [],
            },
            "break_even_monthly_units": monthly_units,
            "break_even_units_per_day": daily_units,
            "payback_months_ramped": payback_months,
            "payback_reason": f"Recovered in month {payback_months}.",
        }
        for case, amount, monthly_units, daily_units, payback_months in (
            ("conservative", 100_000, 500, 20, 8),
            ("base", 150_000, 700, 28, 12),
            ("optimistic", 210_000, 900, 36, 18),
        )
    }
    state = {
        "idea": "A restaurant serving local customers.",
        "plan": competitor_plan(),
        "finance_inputs": finance_inputs(),
        "finance_model": {
            "status": "ready",
            "currency": "INR",
            "unit": "orders",
            "scenarios": scenarios,
        },
        "scorecard": Scorecard(
            criteria={},
            total=3,
            verdict="NEEDS WORK",
            data_confidence=0.7,
        ),
    }
    report = _fallback_report(state)
    decision = report.decision_summary
    pitch = _fallback_pitch(state)
    pitch_finance = pitch.financials_and_assumptions.estimates
    for case in ("conservative", "base", "optimistic"):
        scenario = scenarios[case]
        investment = scenario["startup_investment"]["total_investment_required"]
        assert getattr(decision.investment_required, case) == investment
        assert getattr(decision.break_even_monthly_units, case) == scenario.get(
            "break_even_monthly_units"
        )
        assert getattr(decision.break_even_units_per_day, case) == scenario.get(
            "break_even_units_per_day"
        )
        assert getattr(decision.payback_months, case) == scenario.get(
            "payback_months_ramped"
        )
        capital_claims = [
            item.text for item in pitch_finance
            if item.text.startswith(f"{case.title()} scenario:")
        ]
        if investment is None:
            assert not capital_claims
        else:
            assert len(capital_claims) == 1
    assert decision.verdict == "NEEDS WORK"
    assert len(report.prioritized_next_steps.recommendations) >= 3

    detailed = StartupFeasibilityReport(
        executive_summary=ReportSection(recommendations=[
            ReportStatement(
                text="Validate willingness to pay.",
                evidence_ids=["market-1"],
                basis="Market estimate is secondary research.",
            ),
        ]),
        problem_validation=ReportSection(recommendations=[
            ReportStatement(
                text="Validate willingness to pay.",
                evidence_ids=["customer-1"],
                basis="Customer evidence is not yet available.",
            ),
        ]),
    )
    deduped = _dedupe_report_claims(detailed)

    assert len(deduped.executive_summary.recommendations) == 1
    assert not deduped.problem_validation.recommendations
    assert deduped.executive_summary.recommendations[0].evidence_ids == [
        "market-1",
        "customer-1",
    ]
    assert deduped.executive_summary.recommendations[0].basis == (
        "Market estimate is secondary research. | "
        "Customer evidence is not yet available."
    )


def test_product_parts_merge_into_existing_product_plan_schema():
    core = ProductCoreOutput(
        positioning="Restaurant workflow automation",
        ideal_customer="Independent restaurants",
        pricing_hypothesis=ProductPrice(
            amount=claim(100),
            currency="INR",
            unit="per restaurant per month",
        ),
        mvp_features=MVPFeatures(must_have=["Orders"], later=["Forecasts"]),
        build_months=claim(3),
    )
    roadmap = ProductRoadmapOutput(
        roadmap=[RoadmapPhase(
            name="MVP",
            outcome="Launch",
            months=claim(3),
        )],
    )
    tech_stack = ProductTechStackOutput(
        tech_stack=[TechStackItem(name="Python", reason="Backend")],
    )
    competitors = [Competitor(
        name="Vendor Alpha",
        gap="Restaurant-specific workflows",
        evidence_ids=["e1"],
    )]
    merged = _merge_product_outputs(core, roadmap, tech_stack, competitors)
    expected_gap = CompetitorGap(
            competitor_name="Vendor Alpha",
            gap="Restaurant-specific workflows",
            evidence_ids=["e1"],
        )

    assert isinstance(merged, ProductPlan)
    assert merged == ProductPlan(
        positioning=core.positioning,
        ideal_customer=core.ideal_customer,
        pricing_hypothesis=core.pricing_hypothesis,
        mvp_features=core.mvp_features,
        roadmap=roadmap.roadmap,
        build_months=core.build_months,
        tech_stack=tech_stack.tech_stack,
        competitor_gaps=[expected_gap],
    )


def test_product_details_failure_keeps_core_and_marks_product_degraded():
    result = asyncio.run(product_node(
        {
            "idea": "AI SaaS for Indian restaurants",
            "plan": PlanOutput(
                normalized_idea="Restaurant SaaS",
                category="restaurant software",
                geography="India",
                target_customer="Restaurants",
            ),
            "evidence": [],
            "competitors": [],
        },
        FakeLLM(fail_schemas={"ProductRoadmapOutput"}),
    ))

    assert isinstance(result["product"], ProductPlan)
    assert result["product"].positioning == "Restaurant workflow automation"
    assert result["product"].roadmap == []
    assert result["product"].tech_stack
    assert result["node_status"]["product"] == "degraded"
    assert "roadmap:" in result["node_reasons"]["product"]


def test_product_parts_each_have_at_most_600_token_budget(monkeypatch):
    from app.llm import _output_budget

    monkeypatch.setattr(settings, "LLM_MAX_OUTPUT_TOKENS_PRODUCT_PART", 600)
    monkeypatch.setattr(settings, "LLM_OTPM_LIMIT", 1000)
    assert _output_budget(ProductCoreOutput) <= 600
    assert _output_budget(ProductRoadmapOutput) <= 600
    assert _output_budget(ProductTechStackOutput) <= 600


def test_all_tools_failing_keeps_valid_empty_competitor_output_ok():
    llm = FakeLLM()
    tools, _calls = make_tools(fail=True)
    result = invoke(llm, tools)

    assert result["report"] is not None
    assert result["node_status"]["market"] == "degraded"
    assert result["node_status"]["competitors"] == "ok"
    assert result["node_reasons"].get("competitors") is None
    assert result["scorecard"].data_confidence == 0


def test_market_llm_failure_is_contained_and_run_completes():
    llm = FakeLLM(fail_schemas={"MarketFindings"})
    tools, _calls = make_tools()
    result = invoke(llm, tools)

    assert result["report"] is not None
    assert result["node_status"]["market"] == "degraded"
    assert result["node_status"]["finance"] == "ok"
    assert result["report"].node_reasons["market"].startswith("RuntimeError:")
    assert any(
        "market: RuntimeError:" in limitation
        for limitation in result["report"].known_limitations
    )
    assert result["scorecard"].data_confidence < 1


def test_all_llm_nodes_degraded_produces_low_confidence_insufficient_scorecard():
    failing_schemas = {
        "PlanOutput",
        "MarketFindings",
        "CompetitorsOutput",
        "ProductCoreOutput",
        "ProductRoadmapOutput",
        "ProductTechStackOutput",
        "FinanceInputs",
        "RiskRegister",
        "InvestorPitchDraft",
    }
    result = invoke(FakeLLM(fail_schemas=failing_schemas), make_tools()[0])
    report = result["report"]

    assert report is not None
    assert all(
        report.node_status[node] == "degraded"
        for node in (
            "planner", "market", "competitors", "product",
            "finance", "risk", "pitch",
        )
    )
    assert report.scorecard.data_confidence == 0
    assert report.scorecard.insufficient_data is True
    assert report.scorecard.verdict != "GO"
    assert report.finance_model["status"] == "insufficient_data"
    assert report.finance_model["missing_inputs"] == [
        "price_per_unit",
        "monthly_units",
        "variable_cost_per_unit",
        "fixed_monthly_costs",
        "initial_investment",
        "funds_available",
    ]
    assert report.finance_placeholder_fields == report.finance_model["missing_inputs"]
    assert report.finance_placeholders == {}
    assert set(report.node_reasons) >= {
        "planner", "market", "competitors", "product",
        "finance", "risk", "pitch",
    }


def test_competitor_name_requires_successful_evidence_text():
    candidate = Competitor(name="Example Vendor", evidence_ids=["e1"])
    assert _verified_competitors(
        [candidate],
        [Evidence(
            id="e1",
            source="jina_reader",
            query="https://example.test",
            snippet="Example Vendor serves restaurants.",
            status="empty",
        )],
        competitor_plan(),
    ) == []


def test_list_only_competitors_are_retained_with_a_weak_support_class():
    limitations: list[str] = []
    verified = _verified_competitors(
        [Competitor(name="Example Vendor")],
        [Evidence(
            id="e1",
            source="web_search",
            query="best restaurant software",
            snippet=(
                "Top 10 restaurant POS products for Indian restaurant owners: "
                "Example Vendor is listed."
            ),
            status="ok",
        )],
        competitor_plan(),
        limitations=limitations,
    )
    assert len(verified) == 1
    assert verified[0].support_class == "third_party_list"
    assert verified[0].supporting_url is None
    assert limitations == []


def test_competitor_candidates_from_agencies_and_services_are_dropped():
    limitations: list[str] = []
    verified = _verified_competitors(
        [Competitor(name="Example Vendor")],
        [Evidence(
            id="e1",
            source="web_search",
            query="software development company",
            snippet=(
                "Example Vendor is a software development company providing "
                "services to restaurant owners in India."
            ),
            status="ok",
        )],
        competitor_plan(),
        limitations=limitations,
    )
    assert verified == []
    assert "agency or service provider" in limitations[0]


def test_verified_competitor_carries_supporting_ids_and_region_note():
    candidate = Competitor(name="Example Vendor")
    verified = _verified_competitors(
        [candidate],
        [Evidence(
            id="e1",
            source="web",
            query="software",
            snippet=(
                "Example Vendor provides restaurant POS software for "
                "restaurant owners in India."
            ),
            status="ok",
        )],
        competitor_plan(),
    )
    assert verified[0].evidence_ids == ["e1"]
    assert verified[0].region_note == "region confirmed (India)"
    assert verified[0].support_class == "other"


def test_relevance_gate_drops_adjacent_and_delivery_marketplace_candidates():
    limitations: list[str] = []
    candidates = [
        Competitor(name="Example Agriculture Product"),
        Competitor(name="Example Delivery App"),
        Competitor(name="Example Restaurant Product"),
    ]
    evidence = [
        Evidence(
            id="adjacent",
            source="web_search",
            query="adjacent product",
            snippet=(
                "Example Agriculture Product tracks crop yields and soil "
                "conditions for farms in India."
            ),
            status="ok",
        ),
        Evidence(
            id="marketplace",
            source="web_search",
            query="delivery marketplace",
            snippet=(
                "Example Delivery App is a food delivery marketplace "
                "connecting restaurants with diners in India."
            ),
            status="ok",
        ),
        Evidence(
            id="relevant",
            source="web_search",
            query="restaurant POS",
            snippet=(
                "Example Restaurant Product provides restaurant POS and "
                "billing software for restaurant owners in India."
            ),
            status="ok",
        ),
    ]

    verified = _verified_competitors(
        candidates,
        evidence,
        competitor_plan(),
        limitations,
    )

    assert [item.name for item in verified] == ["Example Restaurant Product"]
    assert sum(message.startswith("Competitor relevance drop:") for message in limitations) == 2
    assert any("delivery marketplace" in message for message in limitations)
    assert any("plan key terms" in message for message in limitations)


def test_competitor_support_classification_uses_generic_url_and_title_rules():
    assert _support_class("Sample Product", Evidence(
        id="official",
        source="web",
        query="product",
        url="https://sample-product.example/pricing",
        snippet="Pricing and product details.",
        status="ok",
    )) == "official_or_product_page"
    assert _support_class("Sample Product", Evidence(
        id="list",
        source="web",
        query="tools",
        url="https://review.example/best-tools",
        snippet="Top 10 tools for small businesses.",
        status="ok",
    )) == "third_party_list"
    assert _support_class("Sample Product", Evidence(
        id="article",
        source="web",
        query="profile",
        url="https://news.example/blog/sample-product-profile",
        snippet="A profile of a growing software product.",
        status="ok",
    )) == "article"


def test_competitor_support_classification_rejects_third_party_product_pages():
    assert _support_class("Example Product", Evidence(
        id="fitgap",
        source="web",
        query="Example Product product",
        url="https://directory.test/products/123/sample-product",
        snippet="Sample Product product overview.",
        status="ok",
    )) == "other"


@pytest.mark.parametrize(
    ("name", "url", "snippet", "expected"),
    [
        (
            "Example Vendor A",
            "https://example-vendor-a.com/blog/best-invoice-software",
            "Best invoice software for growing companies.",
            "third_party_list",
        ),
        (
            "Example Vendor B",
            "https://example-vendor-b.com/list-of-accounting-software",
            "Accounting software list.",
            "third_party_list",
        ),
        (
            "Example Vendor C",
            "https://www.example-vendor-c.com/pricing",
            "Example Vendor C pricing plans.",
            "official_or_product_page",
        ),
    ],
)
def test_vendor_list_pages_are_not_classified_as_official(
    name,
    url,
    snippet,
    expected,
):
    assert _support_class(name, Evidence(
        id="support",
        source="web",
        query=name,
        url=url,
        snippet=snippet,
        status="ok",
    )) == expected


def test_fewer_than_two_relevant_candidates_trigger_one_followup_search(monkeypatch):
    monkeypatch.setattr(settings, "COMPETITOR_SEARCH_CALL_LIMIT", 6)
    candidates = [Competitor(name="Example Vendor")]
    plan = competitor_plan()
    queries: list[str] = []

    async def search(query: str):
        queries.append(query)
        return [Evidence(
            id="followup",
            source="web_search",
            query=query,
            url="https://example-vendor.example/pricing",
            snippet=(
                "Example Vendor provides restaurant POS software for "
                "restaurant owners in India."
            ),
            status="ok",
        )]

    followup = asyncio.run(_follow_up_relevance_search(
        candidates,
        plan,
        search,
        retry_count=0,
        initial_search_count=5,
    ))

    assert queries == ["Example Vendor pricing India"]
    assert len(followup) == 1
    verified = _verified_competitors(
        candidates,
        followup,
        plan,
    )
    assert verified[0].support_class == "official_or_product_page"
    assert verified[0].supporting_url.endswith("/pricing")


def test_competitor_region_note_distinguishes_india_and_us_evidence():
    verified = _verified_competitors(
        [Competitor(name="Example Vendor A"), Competitor(name="Example Vendor B")],
        [
            Evidence(
                id="india",
                source="web",
                query="vendor India",
                snippet=(
                    "Example Vendor A sells restaurant POS software to "
                    "restaurant owners across India."
                ),
                status="ok",
            ),
            Evidence(
                id="us",
                source="web",
                query="vendor US",
                snippet=(
                    "Example Vendor B provides restaurant POS software to "
                    "restaurant owners in the United States."
                ),
                status="ok",
            ),
        ],
        competitor_plan(),
    )

    assert [item.region_note for item in verified] == [
        "region confirmed (India)",
        "outside target region",
    ]


def test_annual_price_evidence_without_conversion_adds_warning():
    product = ProductPlan(
        positioning="Restaurant operations",
        ideal_customer="Indian restaurants",
        pricing_hypothesis=ProductPrice(
            amount=NumericClaim(
                value=1200,
                tag="evidence",
                evidence_id="annual-price",
                basis="Annual plan price; used as a monthly price.",
            ),
            currency="INR",
        ),
        mvp_features=MVPFeatures(must_have=["Forecasting"]),
        build_months=claim(6),
    )
    evidence = [Evidence(
        id="annual-price",
        source="web",
        query="annual price",
        snippet="The software costs INR 1200 per year.",
        status="ok",
    )]

    cleaned, issues = _clean_product(product, evidence, "India", "INR")

    assert cleaned.pricing_hypothesis.source_period == "annual"
    assert cleaned.pricing_hypothesis.amount.value == 0
    assert any("without a stated conversion" in issue.message for issue in issues)


def test_one_time_competitor_price_is_not_used_as_subscription_price():
    product = ProductPlan(
        positioning="Invoice reconciliation",
        ideal_customer="Manufacturers",
        pricing_hypothesis=ProductPrice(
            amount=NumericClaim(
                value=6_200_000,
                tag="assumption",
                basis=(
                    "Competitor one-time pricing found; no monthly price is "
                    "evidenced. Not converted."
                ),
                currency="INR",
            ),
            currency="INR",
            unit="per active account per month",
            reference_note="Competitor one-time fee; monthly price is unknown.",
        ),
        mvp_features=MVPFeatures(),
        build_months=claim(6),
    )
    cleaned, issues = _clean_product(product, [], "India", "INR")

    assert cleaned.pricing_hypothesis.source_period == "one_time"
    assert cleaned.pricing_hypothesis.amount.value == 0
    assert cleaned.pricing_hypothesis.amount.basis.startswith("Placeholder only;")
    assert any(
        "one-time pricing evidence was not used" in issue.message.casefold()
        for issue in issues
    )

    plan = PlanOutput(
        normalized_idea="Subscription reconciliation software",
        category="accounts payable software",
        geography="India",
        target_customer="Mid-size manufacturers",
        revenue_model="subscription",
        revenue_unit="active paying account",
    )
    benchmarks = [
        CostBenchmark(
            category="selling_price",
            item="Monthly subscription price",
            frequency="monthly",
            unit="per company per month",
            low=8_000,
            base=25_000,
            high=60_000,
            currency="INR",
            label="estimate",
            basis="Estimated monthly subscription benchmark.",
        ),
        CostBenchmark(
            category="salaries",
            item="Monthly operating team",
            frequency="monthly",
            unit="per month",
            low=200_000,
            base=300_000,
            high=400_000,
            currency="INR",
            label="estimate",
            basis="Estimated monthly team cost.",
        ),
        CostBenchmark(
            category="setup",
            item="Initial setup",
            frequency="one_time",
            unit="per setup",
            low=450_000,
            base=500_000,
            high=600_000,
            currency="INR",
            label="estimate",
            basis="Estimated initial setup cost.",
        ),
    ]
    scenario_result = _attach_scenarios_and_decision(
        {
            "plan": plan,
            "product": cleaned,
            "cost_benchmarks": benchmarks,
            "cost_volume_estimate": {
                "conservative": 2,
                "base": 5,
                "optimistic": 12,
                "basis": "Planning scenarios; validate with customer pipeline.",
            },
        },
        {"finance_model": {"status": "insufficient_data"}},
    )
    base = scenario_result["finance_model"]["scenarios"]["base"]
    assert base["selling_price"] == 25_000
    assert base["monthly_revenue"] == 125_000
    assert base["variable_cost_per_unit"] is None
    assert base["monthly_profit"] is None
    assert base["break_even_monthly_units"] is None
    assert base["payback_months_ramped"] is None


def test_price_reference_ratio_downgrades_implausible_monthly_claim():
    product = ProductPlan(
        positioning="Invoice reconciliation",
        ideal_customer="Manufacturers",
        pricing_hypothesis=ProductPrice(
            amount=NumericClaim(
                value=749,
                tag="evidence",
                evidence_id="invoice-price",
                basis="Monthly subscription.",
            ),
            currency="INR",
            unit="per company per month",
        ),
        mvp_features=MVPFeatures(),
        build_months=claim(6),
    )
    evidence = [Evidence(
        id="invoice-price",
        source="web",
        query="invoice software pricing",
        snippet="A comparable invoice system is priced at INR 15,000.",
        status="ok",
    )]

    cleaned, issues = _clean_product(product, evidence, "India", "INR")

    assert cleaned.pricing_hypothesis.amount.tag == "assumption"
    assert cleaned.pricing_hypothesis.amount.evidence_id is None
    assert any("more than 10x" in issue.message for issue in issues)


def test_lending_principal_is_not_accepted_as_product_price():
    product = ProductPlan(
        positioning="Credit line",
        ideal_customer="Kirana stores",
        pricing_hypothesis=ProductPrice(
            amount=NumericClaim(
                value=150_000,
                tag="evidence",
                evidence_id="credit-principal",
                basis="Monthly credit price.",
            ),
            currency="INR",
            unit="per store per month",
        ),
        mvp_features=MVPFeatures(),
        build_months=claim(6),
    )
    evidence = [Evidence(
        id="credit-principal",
        source="web",
        query="credit line",
        snippet="A credit line provides INR 150,000 principal to eligible shops.",
        status="ok",
    )]

    cleaned, issues = _clean_product(product, evidence, "India", "INR")

    assert cleaned.pricing_hypothesis.amount.tag == "assumption"
    assert "loan principal" in cleaned.pricing_hypothesis.amount.basis
    assert any("lending principal" in issue.message for issue in issues)


def test_regulatory_flag_requires_specific_cited_authority_or_explicit_assumption():
    risk = Risk(
        description="Regulatory requirements may apply",
        category="regulatory",
        likelihood=2,
        impact=3,
        mitigation="Review applicable rules",
        evidence_ids=["law"],
        assumption=False,
    )
    register = RiskRegister(
        risks=[risk],
        regulatory_flag=True,
        regulatory_notes="The DPDP Act may apply.",
    )
    evidence = [Evidence(
        id="law",
        source="web",
        query="DPDP Act",
        snippet="The DPDP Act establishes privacy requirements.",
        status="ok",
    )]

    calibrated, changed = _calibrate_regulatory_flag(register, evidence)
    assert calibrated.regulatory_flag is True
    assert changed is False

    unsupported, changed = _calibrate_regulatory_flag(
        register.model_copy(update={
            "risks": [risk.model_copy(update={"evidence_ids": []})],
            "regulatory_notes": "Regulations may apply.",
        }),
        evidence,
    )
    assert unsupported.regulatory_flag is False
    assert unsupported.regulatory_notes == "not assessed from evidence"
    assert changed is True

    assumed = register.model_copy(update={
        "risks": [risk.model_copy(update={
            "evidence_ids": [],
            "assumption": True,
        })],
        "regulatory_notes": "Assumption: RBI oversight could apply.",
    })
    calibrated, changed = _calibrate_regulatory_flag(assumed, [])
    assert calibrated.regulatory_flag is True
    assert changed is False


def test_regulatory_guard_warning_keeps_valid_risk_node_ok():
    async def fake_llm(schema, _system: str, _user: str):
        assert schema is RiskRegister
        return RiskRegister(
            risks=[Risk(
                description="Regulatory requirements may apply",
                category="regulatory",
                likelihood=2,
                impact=3,
                mitigation="Review applicable rules",
                assumption=False,
            )],
            regulatory_flag=True,
            regulatory_notes="Regulatory requirements need review.",
        )

    result = asyncio.run(risk_node({"evidence": []}, fake_llm))

    assert result["risk_register"].regulatory_flag is False
    assert result["node_status"] == {"risk": "ok"}
    assert result["node_reasons"] == {}
    assert any("Regulatory flag was cleared" in issue.message for issue in result["issues"])

    report_result = asyncio.run(report_node({
        "issues": result["issues"],
        "node_status": result["node_status"],
        "risk_register": result["risk_register"],
    }))
    assert any(
        "Regulatory flag was cleared" in limitation
        for limitation in report_result["report"].known_limitations
    )


def test_report_synthesis_withholds_uncited_evidence_and_unsupported_numbers():
    async def fake_llm(schema, _system: str, _user: str):
        assert schema is FeasibilityReportDraft
        return FeasibilityReportDraft(
            sections=[
                FeasibilitySectionDraft(
                    section="problem_validation",
                    statements=[DraftReportStatement(
                        kind="verified_evidence",
                        text="Every customer has the same unmet need.",
                        evidence_ids=["missing-source"],
                    )],
                ),
                FeasibilitySectionDraft(
                    section="financial_feasibility",
                    statements=[DraftReportStatement(
                        kind="estimates",
                        text="Launch cost is 999 million.",
                        basis="Generated without a supplied finance input.",
                    )],
                ),
            ],
        )

    evidence = Evidence(
        id="source-1",
        source="web",
        query="startup demand",
        url="https://example.test/source",
        snippet="A source record with no financial figures.",
        status="ok",
    )
    result = asyncio.run(report_node({
        "idea": "A general startup concept",
        "evidence": [evidence],
        "node_status": {"market": "ok"},
    }, fake_llm))
    report = result["report"]

    assert report.feasibility_report is not None
    assert report.feasibility_report.problem_validation.verified_evidence == []
    assert any(
        "no valid successful-source citation" in question
        for question in report.feasibility_report.problem_validation.open_questions
    )
    assert report.feasibility_report.financial_feasibility.estimates == []
    assert any(
        "numeric claim was withheld" in question
        for question in report.feasibility_report.financial_feasibility.open_questions
    )
    assert report.node_status["report"] == "degraded"


def test_planner_adds_geography_to_web_and_competitor_queries():
    plan = PlanOutput(
        normalized_idea="Restaurant software",
        category="software",
        geography="India (primary)",
        target_customer="Restaurants",
        web_queries=["restaurant market demand"],
        competitor_queries=["restaurant POS pricing"],
    )

    guarded = ensure_geography_queries(plan)

    assert "India" in guarded.web_queries[0]
    assert all("India" in query for query in guarded.competitor_queries)
    assert all("software" in query for query in guarded.competitor_queries)
    assert sum(
        all(term in query.casefold() for term in ("software", "india"))
        for query in guarded.competitor_queries
    ) >= 2
    assert sum("alternatives" in query.casefold() for query in guarded.competitor_queries) <= 1
    assert sum("local vendors" in query for query in guarded.competitor_queries) <= 1
    assert guarded.currency == "INR"


def test_planner_bounds_alternatives_and_adds_category_searches():
    plan = PlanOutput(
        normalized_idea="Restaurant POS product",
        category="restaurant POS",
        geography="India",
        target_customer="Restaurant owners",
        competitor_queries=[
            "restaurant POS alternatives",
            "POS alternatives restaurant",
        ],
    )

    guarded = ensure_geography_queries(plan)
    qualifying = [
        query for query in guarded.competitor_queries
        if all(term in query.casefold() for term in ("restaurant", "pos", "india"))
        and any(term in query.casefold() for term in ("software", "platform", "pricing"))
    ]

    assert len(qualifying) >= 2
    assert len(guarded.competitor_queries) <= 5
    assert sum("alternatives" in query.casefold() for query in guarded.competitor_queries) <= 1


def test_dropped_competitor_is_a_warning_not_node_degradation():
    async def search(query: str):
        return [Evidence(
            id="marketplace",
            source="web_search",
            query=query,
            url="https://example.test/marketplace",
            snippet=(
                "Example Delivery App is a food delivery marketplace "
                "connecting restaurants with diners in India."
            ),
            status="ok",
        )]

    async def read_url(url: str, query: str | None = None):
        return [Evidence(
            id="read",
            source="jina_reader",
            query=query or url,
            url=url,
            snippet=(
                "Example Delivery App is a food delivery marketplace "
                "connecting restaurants with diners in India."
            ),
            status="ok",
        )]

    class MarketplaceFake:
        system = ""

        async def __call__(self, schema, _system: str, _user: str):
            assert schema is CompetitorsOutput
            self.system = _system
            return CompetitorsOutput(competitors=[
                Competitor(name="Example Delivery App", evidence_ids=["marketplace"]),
            ])

    llm = MarketplaceFake()
    plan = competitor_plan().model_copy(update={
        "competitor_queries": [
            "restaurant POS software India",
            "restaurant POS pricing India",
        ],
    })
    result = asyncio.run(competitors_node(
        {"plan": plan, "evidence": [], "retry_count": 0},
        llm,
        {"web_search": search, "read_url": read_url},
    ))

    assert "Product category: restaurant POS software" in llm.system
    assert "Target customer: Indian restaurant owners" in llm.system
    assert "same customer with a similar product" in llm.system
    assert "marketplaces" in llm.system
    assert result["competitors"] == []
    assert result["node_status"] == {"competitors": "ok"}
    assert result["node_reasons"] == {}
    assert any(
        "Only 0 relevant competitor(s) remained" in issue.message
        for issue in result["issues"]
    )


def test_product_currency_mismatch_downgrades_price_without_degrading_valid_output():
    product = ProductPlan(
        positioning="Restaurant operations",
        ideal_customer="Indian restaurants",
        pricing_hypothesis=ProductPrice(
            amount=NumericClaim(value=300, tag="evidence", evidence_id="price"),
            currency="USD",
        ),
        mvp_features=MVPFeatures(must_have=["Forecasting"]),
        build_months=claim(6, "assumption"),
    )
    evidence_list = [Evidence(
        id="price",
        source="web",
        query="restaurant pricing",
        snippet="Pricing is $300/month.",
        status="ok",
    )]

    cleaned, issues = _clean_product(
        product,
        evidence_list,
        "India (primary)",
        "INR",
    )

    assert cleaned.pricing_hypothesis.amount.tag == "assumption"
    assert cleaned.pricing_hypothesis.amount.evidence_id is None
    assert cleaned.pricing_hypothesis.currency == "INR"
    assert cleaned.pricing_hypothesis.reference_note is not None
    assert "$300" in cleaned.pricing_hypothesis.reference_note
    assert any("Currency mismatch" in issue.message for issue in issues)


def test_report_currency_mismatch_is_a_blocker():
    plan = PlanOutput(
        normalized_idea="Restaurant software",
        category="software",
        geography="India",
        currency="INR",
        target_customer="Restaurants",
    )
    product = ProductPlan(
        positioning="Restaurant operations",
        ideal_customer="Restaurants",
        pricing_hypothesis=ProductPrice(amount=claim(300), currency="USD"),
        mvp_features=MVPFeatures(),
        build_months=claim(4),
    )
    state = {
        "plan": plan,
        "product": product,
        "finance_inputs": finance_inputs(),
        "finance_model": {
            "ltv": 100,
            "ltv_cac": 16,
            "payback_months": 1.25,
            "monthly_revenue": 2000,
            "break_even_customers": 13,
            "runway_months": 12,
            "projection": [],
        },
        "finance_placeholders": {},
        "finance_placeholder_fields": [],
        "evidence": [],
        "competitors": [],
        "risk_register": RiskRegister(risks=[], regulatory_flag=False),
        "risk_exposure": [],
        "node_status": {node: "ok" for node in (
            "planner", "market", "competitors", "product", "finance", "risk"
        )},
    }
    result = asyncio.run(validate_node(state))
    assert any(
        issue.severity == "blocker" and "currency mismatch" in issue.message.casefold()
        for issue in result["issues"]
    )


def test_market_citations_drop_non_successful_evidence():
    findings = MarketFindings(
        demand_signals=[CitedInsight(
            text="Unsupported market demand",
            evidence_ids=["empty-id"],
        )],
    )
    filtered = _filter_findings(
        findings,
        [Evidence(
            id="empty-id",
            source="jina_reader",
            query="restaurant software",
            snippet="Jina reader rejected page: too short.",
            status="empty",
        )],
    )
    assert filtered.demand_signals == []


def test_market_size_requires_currency_annual_unit_and_basis():
    limitations: list[str] = []
    filtered = _filter_findings(
        MarketFindings(market_size_estimate=claim(1_000_000)),
        [],
        currency="INR",
        limitations=limitations,
    )
    assert filtered.market_size_estimate is None
    assert "annual unit" in limitations[0]


def test_market_size_with_currency_unit_and_basis_is_retained():
    estimate = NumericClaim(
        value=100_000,
        tag="evidence",
        evidence_id="market-size",
        basis="A reported annual segment estimate.",
        unit="INR per year",
        currency="INR",
    )
    source = Evidence(
        id="market-size",
        source="market research",
        query="annual segment size",
        url="https://example.test/market",
        snippet="The segment estimate is INR 100,000 per year using a bottom-up method.",
        status="ok",
    )
    filtered = _filter_findings(
        MarketFindings(
            market_size_estimate=estimate,
            market_size_methodology="The segment estimate uses a bottom-up method.",
        ),
        [source],
        currency="INR",
    )
    assert filtered.market_size_estimate == estimate


def test_implausible_market_size_is_downgraded():
    estimate = NumericClaim(
        value=1_000_000_000,
        tag="evidence",
        evidence_id="market",
        basis="Reported total market.",
        unit="INR per year",
        currency="INR",
    )
    downgraded, reason = _check_market_size(
        estimate,
        finance_inputs(),
        ceiling_inr_per_year=10_000_000_000_000,
    )
    assert downgraded.tag == "assumption"
    assert downgraded.evidence_id is None
    assert reason and "1,000x" in reason

    above_ceiling = estimate.model_copy(update={
        "value": 11_000_000_000_000,
        "basis": "A national market estimate.",
    })
    downgraded, reason = _check_market_size(
        above_ceiling,
        finance_inputs(),
        ceiling_inr_per_year=10_000_000_000_000,
    )
    assert downgraded.tag == "assumption"
    assert reason and "configured INR annual ceiling" in reason


def test_partial_and_failed_competitor_reads_are_limitations_not_node_failures():
    one_timeout_tools, _ = make_tools(
        fail_read_urls={"https://example.test/vendor-alpha"},
        second_competitor_url=True,
    )
    one_timeout = invoke(FakeLLM(), one_timeout_tools)
    assert one_timeout["node_status"]["competitors"] == "ok"
    assert any(
        "jina_reader returned error" in item
        for item in one_timeout["report"].known_limitations
    )

    all_failed_tools, _ = make_tools(
        fail_read_urls={
            "https://example.test/vendor-alpha",
            "https://example.test/local",
        },
        second_competitor_url=True,
    )
    all_failed = invoke(FakeLLM(), all_failed_tools)
    assert all_failed["node_status"]["competitors"] == "ok"
    assert sum(item.status == "ok" for item in all_failed["evidence"]) >= 2
    assert any(
        "jina_reader returned error" in item
        for item in all_failed["report"].known_limitations
    )


def test_product_failure_does_not_expose_unvalidated_price_placeholder():
    llm = FakeLLM(fail_schemas={"ProductCoreOutput"})
    tools, _calls = make_tools()
    result = invoke(llm, tools)

    assert result["report"] is not None
    assert result["finance_inputs"] is None
    assert result["report"].finance_placeholder_fields == ["price", "build_months"]
    assert "price" not in result["finance_placeholders"]
    assert result["finance_model"]["status"] == "insufficient_data"
    assert result["finance_model"]["missing_inputs"] == ["price", "build_months"]
    assert result["scorecard"].criteria["unit_economics"].inputs["ltv_cac"] is None
    assert result["scorecard"].criteria["feasibility"].inputs["runway_months"] is None
    assert "withheld" in result["scorecard"].criteria["unit_economics"].rule
    assert "withheld" in result["scorecard"].criteria["feasibility"].rule
    assert not any(
        "prices differ" in issue.message
        for issue in result["report"].issue_history
    )
    assert result["node_status"]["product"] == "degraded"


def test_finance_citation_downgrades_are_warnings_not_node_degradation():
    class UnsupportedFinanceFake(FakeLLM):
        async def __call__(self, schema, system: str, user: str):
            if schema is FinanceInputs:
                return FinanceInputs(
                    price=NumericClaim(
                        value=100,
                        tag="evidence",
                        evidence_id="missing-price",
                    ),
                    expected_customers=user_claim(20, "20 customers"),
                    cac=user_claim(100, "100 CAC"),
                    monthly_churn=user_claim(0.05, "0.05 monthly churn"),
                    gross_margin=user_claim(0.8, "0.8 gross margin"),
                    fixed_monthly_costs=user_claim(1000, "1000 fixed monthly costs"),
                    build_months=NumericClaim(
                        value=3,
                        tag="evidence",
                        evidence_id="missing-build",
                    ),
                    initial_investment=user_claim(0, "0 initial investment"),
                    funds_available=user_claim(12_000, "12000 available funds"),
                )
            return await super().__call__(schema, system, user)

    product = ProductPlan(
        positioning="Restaurant workflows",
        ideal_customer="Restaurants",
        pricing_hypothesis=ProductPrice(
            amount=claim(100),
            currency="INR",
            unit="per restaurant per month",
        ),
        mvp_features=MVPFeatures(),
        build_months=claim(3),
    )
    result = asyncio.run(finance_node(
        {
            "idea": (
                "Restaurant SaaS with 20 customers, 100 CAC, 0.05 monthly churn, "
                "0.8 gross margin, 1000 fixed monthly costs, 0 initial investment, "
                "and 12000 available funds."
            ),
            "plan": PlanOutput(
                normalized_idea="Restaurant SaaS",
                category="restaurant software",
                geography="India",
                currency="INR",
                target_customer="Restaurants",
                revenue_model="subscription",
                revenue_unit="restaurant",
            ),
            "product": product,
            "evidence": [],
            "competitors": [],
        },
        UnsupportedFinanceFake(),
    ))

    assert result["node_status"]["finance"] == "ok"
    assert "finance" not in result["node_reasons"]
    assert len(result["issues"]) == 2
    assert all(issue.severity == "warning" for issue in result["issues"])


def test_transactional_finance_node_returns_insufficient_status_for_missing_inputs():
    class MissingRestaurantInputs:
        async def __call__(self, schema, _system: str, _user: str):
            assert schema is UnitEconomicsFinanceInputs
            return UnitEconomicsFinanceInputs()

    product = ProductPlan(
        positioning="Restaurant",
        ideal_customer="Local diners",
        pricing_hypothesis=ProductPrice(
            amount=claim(450),
            currency="INR",
            unit="per meal",
        ),
        mvp_features=MVPFeatures(),
        build_months=claim(2),
    )
    result = asyncio.run(finance_node(
        {
            "idea": "Open a restaurant in Vijay Nagar, Indore.",
            "plan": PlanOutput(
                normalized_idea="Restaurant",
                category="Restaurant",
                geography="Indore, India",
                currency="INR",
                target_customer="Local diners",
                revenue_model="transactional",
                revenue_unit="order",
            ),
            "product": product,
            "evidence": [],
        },
        MissingRestaurantInputs(),
    ))

    assert result["finance_model"]["status"] == "insufficient_data"
    assert result["finance_model"]["missing_inputs"] == [
        "monthly_units",
        "variable_cost_per_unit",
        "fixed_monthly_costs",
        "initial_investment",
        "funds_available",
        "operating_days_per_month",
    ]
    assert "monthly_revenue" not in result["finance_model"]
    assert result["node_status"]["finance"] == "degraded"


def test_transactional_finance_node_preserves_founder_input_provenance():
    class CompleteRestaurantInputs:
        async def __call__(self, schema, _system: str, _user: str):
            assert schema is UnitEconomicsFinanceInputs
            return UnitEconomicsFinanceInputs(
                monthly_units=user_claim(800, "800 monthly orders"),
                variable_cost_per_unit=user_claim(200, "200 variable cost per order"),
                operating_days_per_month=user_claim(25, "25 operating days"),
                fixed_monthly_costs=user_claim(300_000, "300000 fixed monthly costs"),
                initial_investment=user_claim(500_000, "500000 initial investment"),
                funds_available=user_claim(800_000, "800000 available capital"),
            )

    product = ProductPlan(
        positioning="Restaurant",
        ideal_customer="Local diners",
        pricing_hypothesis=ProductPrice(
            amount=claim(500),
            currency="INR",
            unit="per order",
        ),
        mvp_features=MVPFeatures(),
        build_months=claim(2),
    )
    result = asyncio.run(finance_node(
        {
            "idea": (
                "Open a restaurant with 800 monthly orders, 200 variable cost per order, "
                "25 operating days, 300000 fixed monthly costs, 500000 initial investment, "
                "and 800000 available capital."
            ),
            "plan": PlanOutput(
                normalized_idea="Restaurant",
                category="Restaurant",
                geography="Indore, India",
                currency="INR",
                target_customer="Local diners",
                revenue_model="transactional",
                revenue_unit="order",
            ),
            "product": product,
            "evidence": [],
        },
        CompleteRestaurantInputs(),
    ))

    assert result["finance_model"]["status"] == "ready"
    assert result["finance_inputs"].monthly_units.tag == "user_input"
    assert result["finance_model"]["input_provenance"]["monthly_units"]["tag"] == "user_input"
    assert result["finance_model"]["monthly_revenue"] == 400_000
    assert result["finance_model"]["break_even_monthly_units"] == 1_000
    assert result["finance_model"]["break_even_units_per_operating_day"] == 40


def test_transactional_finance_node_recognizes_indian_currency_grouping():
    class CompleteRestaurantInputs:
        async def __call__(self, schema, _system: str, _user: str):
            assert schema is UnitEconomicsFinanceInputs
            return UnitEconomicsFinanceInputs(
                monthly_units=user_claim(800, "800 monthly orders"),
                variable_cost_per_unit=user_claim(200, "200 variable cost per order"),
                operating_days_per_month=user_claim(25, "25 operating days"),
                fixed_monthly_costs=user_claim(300_000, "300000 fixed monthly costs"),
                initial_investment=NumericClaim(
                    value=500_000,
                    tag="user_input",
                    basis="₹5,00,000 initial investment",
                    currency="INR",
                ),
                funds_available=user_claim(800_000, "800000 available capital"),
            )

    product = ProductPlan(
        positioning="Restaurant",
        ideal_customer="Local diners",
        pricing_hypothesis=ProductPrice(
            amount=claim(500),
            currency="INR",
            unit="per order",
        ),
        mvp_features=MVPFeatures(),
        build_months=claim(2),
    )
    result = asyncio.run(finance_node(
        {
            "idea": (
                "Open a restaurant with 800 monthly orders, 200 variable cost per order, "
                "25 operating days, 300000 fixed monthly costs, ₹5,00,000 initial investment, "
                "and 800000 available capital."
            ),
            "plan": PlanOutput(
                normalized_idea="Restaurant",
                category="Restaurant",
                geography="Indore, India",
                currency="INR",
                target_customer="Local diners",
                revenue_model="transactional",
                revenue_unit="order",
            ),
            "product": product,
            "evidence": [],
        },
        CompleteRestaurantInputs(),
    ))

    assert result["finance_model"]["status"] == "ready"
    assert result["finance_inputs"].initial_investment.tag == "user_input"


def test_finance_429_gets_one_deferred_retry_before_validation():
    class RateLimitOnceFake(FakeLLM):
        async def __call__(self, schema, system: str, user: str):
            if schema is FinanceInputs and self.finance_calls == 0:
                self.finance_calls += 1
                raise LLMCallError(
                    "fake rate limit",
                    cause_type="RateLimitError",
                    status_code=429,
                )
            return await super().__call__(schema, system, user)

    llm = RateLimitOnceFake()
    tools, _calls = make_tools()
    result = invoke(llm, tools)

    assert llm.finance_calls == 2
    assert result["node_status"]["finance"] == "ok"
    assert result["finance_inputs"] is not None
    assert result["retry_count"] == 1


@pytest.mark.parametrize(
    "failed_node",
    [
        "planner",
        "market",
        "competitors",
        "product",
        "finance",
        "risk",
        "validate",
        "pitch",
        "report",
    ],
)
def test_reports_round_trip_when_each_node_fails(failed_node):
    placeholders = {
        name: NumericClaim(
            value=0,
            tag="assumption",
            basis="Placeholder only; no valid finance estimate was produced.",
            currency="INR",
        )
        for name in (
            "price", "expected_customers", "cac", "monthly_churn",
            "gross_margin", "fixed_monthly_costs", "build_months",
            "funds_available",
        )
    }
    report = Report(
        finance_inputs=None if failed_node == "finance" else finance_inputs(),
        finance_placeholders=placeholders if failed_node == "finance" else {},
        finance_placeholder_fields=(
            list(placeholders) if failed_node == "finance" else []
        ),
        finance_model={},
        node_status={failed_node: "failed"},
    )

    loaded = Report.model_validate_json(report.model_dump_json())

    assert loaded.node_status == {failed_node: "failed"}
    if failed_node == "finance":
        assert loaded.finance_inputs is None
    else:
        assert loaded.finance_inputs is not None


def test_all_failed_report_round_trips():
    fields = (
        "price", "expected_customers", "cac", "monthly_churn",
        "gross_margin", "fixed_monthly_costs", "build_months",
        "funds_available",
    )
    report = Report(
        finance_inputs=None,
        finance_placeholders={
            name: NumericClaim(
                value=0,
                tag="assumption",
                basis="Placeholder only; no valid finance estimate was produced.",
                currency="INR",
            )
            for name in fields
        },
        finance_placeholder_fields=list(fields),
        finance_model={},
        node_status={
            node: "failed"
            for node in (
                "planner", "market", "competitors", "product", "finance",
                "risk", "validate", "pitch", "report",
            )
        },
    )

    loaded = Report.model_validate_json(report.model_dump_json())

    assert all(status == "failed" for status in loaded.node_status.values())
    assert loaded.finance_inputs is None
    assert set(loaded.finance_placeholders) == set(fields)


def test_saved_legacy_live_run_loads_with_finance_as_placeholders():
    saved_run = (
        Path(__file__).resolve().parents[1]
        / "runs_eval"
        / "20261226_140637_ai-saas-for-indian-restaurants.json"
    )
    data = json.loads(saved_run.read_text(encoding="utf-8"))

    report = Report.model_validate_json(json.dumps(data["report"]))

    assert report.finance_inputs is None
    assert set(report.finance_placeholder_fields) == {
        "price", "expected_customers", "cac", "monthly_churn",
        "gross_margin", "fixed_monthly_costs", "build_months",
        "funds_available",
    }


def test_risk_failure_is_visible_as_missing_score_input():
    llm = FakeLLM(fail_schemas={"RiskRegister"})
    tools, _calls = make_tools()
    result = invoke(llm, tools)

    assert result["node_status"]["risk"] == "degraded"
    assert result["risk_register"] is not None
    assert len(result["risk_register"].risks) >= 8
    assert all(risk.assumption for risk in result["risk_register"].risks)
    assert all("Launch area:" in risk.local_reason for risk in result["risk_register"].risks)
    risk_score = result["scorecard"].criteria["risk_exposure"]
    assert risk_score.value == 0
    assert "missing" in risk_score.rule


def test_pitch_number_check_accepts_formatting_without_accepting_invented_values():
    state = {
        "finance_model": {
            "ltv_cac": 31.893333333,
            "payback_months": 0.62709,
        },
        "scorecard": Scorecard(
            criteria={},
            total=3.43,
            verdict="NEEDS WORK",
            data_confidence=0.4,
        ),
        "evidence": [Evidence(
            id="finance",
            source="test",
            query="pricing",
            snippet="CAC INR 5,000; monthly churn 5%; addressable market 20 lakh.",
            status="ok",
        )],
    }
    supported = PitchSummary(
        one_liner="CAC is 5k with 5% churn.",
        problem="The market is 20 lakh.",
        solution="No numeric promises.",
        why_now="LTV:CAC is 31.89 and payback is 0.63 months.",
        market="Pitch score is 3.43.",
        traction_plan="Validate with customers.",
        ask_note="Funding remains open.",
    )
    invented = supported.model_copy(update={
        "ask_note": "Funding requested is 777.",
    })

    assert _unsupported_numbers(supported, state) == []
    assert _unsupported_numbers(invented, state) == ["777"]


def test_pitch_number_check_accepts_finance_losses_and_percent_margins():
    state = {
        "finance_model": {
            "monthly_profit": -40_140,
            "contribution_margin_percent": 99.7666666667,
        },
    }
    supported = InvestorPitch(financials_and_assumptions=ReportSection(
        estimates=[
            ReportStatement(text="Modeled monthly operating loss: INR 40,140."),
            ReportStatement(text="Contribution margin: 99.77%."),
        ],
    ))
    invented = supported.model_copy(update={
        "financials_and_assumptions": ReportSection(estimates=[
            ReportStatement(text="Modeled monthly operating loss: INR 40,141."),
            ReportStatement(text="Contribution margin: 99.77%."),
        ])
    })

    assert _unsupported_numbers(supported, state) == []
    assert _unsupported_numbers(invented, state) == ["40,141"]


def test_pitch_cleaner_removes_unfilled_presentation_placeholders():
    pitch = InvestorPitch(venture_overview=ReportSection(recommendations=[
        ReportStatement(text="Insert here: [company name]"),
    ]))

    cleaned, withheld = _clean_investor_pitch(
        pitch,
        {"idea": "A new cafe", "finance_model": {}, "evidence": []},
        set(),
    )

    assert withheld
    assert cleaned.venture_overview.recommendations == []
    assert all(
        "placeholder" not in statement.text.casefold()
        and "insert here" not in statement.text.casefold()
        for section_name in (
            "venture_overview",
            "problem_and_customers",
            "solution_and_value",
            "product_or_service",
            "market_opportunity",
            "business_model",
            "competition_and_differentiation",
            "go_to_market",
            "traction_and_validation",
            "financials_and_assumptions",
            "funding_requirement_and_use",
            "funding_milestones",
            "team_and_capability",
            "risks",
            "investment_proposition",
            "closing_statement",
        )
        for category in (
            "user_inputs",
            "verified_evidence",
            "estimates",
            "assumptions",
            "recommendations",
        )
        for statement in getattr(getattr(cleaned, section_name), category)
    )


def test_pitch_cleaner_rephrases_placeholder_basis_without_dropping_context():
    pitch = InvestorPitch(business_model=ReportSection(assumptions=[
        ReportStatement(
            text="A recurring subscription price has not been established.",
            basis=(
                "Placeholder only; a one-time fee is not a monthly subscription "
                "price, and no recurring price was supplied."
            ),
        ),
    ]))

    cleaned, withheld = _clean_investor_pitch(
        pitch,
        {"idea": "An invoice reconciliation SaaS", "finance_model": {}, "evidence": []},
        set(),
    )

    statement = cleaned.business_model.assumptions[0]
    assert not withheld
    assert "placeholder" not in statement.basis.casefold()
    assert "one-time fee is not a monthly subscription price" in statement.basis
    assert "no recurring price was supplied" in statement.basis


def test_fallback_pitch_does_not_present_unvalidated_zero_price():
    product = ProductPlan(
        positioning="Invoice reconciliation",
        ideal_customer="Manufacturing companies",
        pricing_hypothesis=ProductPrice(
            amount=NumericClaim(
                value=0,
                tag="assumption",
                basis="Placeholder only; no recurring price was supplied.",
            ),
            currency="INR",
            unit="account per month",
        ),
        mvp_features=MVPFeatures(),
        build_months=claim(0),
    )

    pitch = _fallback_pitch({"idea": "Invoice reconciliation SaaS", "product": product})

    assert pitch.business_model.assumptions == []
    assert any(
        "No validated price is available" in question
        for question in pitch.before_you_present
    )


def test_pitch_invented_number_is_flagged_and_degrades_node():
    llm = FakeLLM(invented_pitch_number="777")
    tools, _calls = make_tools()
    result = invoke(llm, tools)

    assert result["node_status"]["pitch"] == "degraded"
    assert any(
        "Unsupported pitch claims were withheld" in issue.message
        for issue in result["report"].issue_history
    )


def test_pitch_withheld_claim_log_includes_section_reason_and_claim(caplog):
    pitch = InvestorPitch(
        venture_overview=ReportSection(assumptions=[
            ReportStatement(
                text="The venture has 777 active customers.",
                basis="Test estimate.",
            )
        ])
    )

    with caplog.at_level("WARNING", logger="app.graph.pitch"):
        cleaned, withheld = _clean_investor_pitch(
            pitch,
            {"idea": "A new cafe", "finance_model": {}, "evidence": []},
            set(),
        )

    assert withheld is True
    assert cleaned.venture_overview.assumptions == []
    assert "section=venture_overview" in caplog.text
    assert "unsupported numeric values: 777" in caplog.text
    assert "The venture has 777 active customers." in caplog.text


def test_numeric_evidence_ids_and_founder_budget_are_not_misclassified():
    intake = FounderIntake(
        city="Indore",
        area="Bhawarkua",
        budget=500_000,
        funds_available=125_000,
    )
    statement = ReportStatement(
        text=(
            "Founder-provided launch budget ceiling: INR 500,000; "
            "this is not available cash."
        ),
        basis="Founder intake budget: INR 500,000",
        evidence_ids=["cost_r0_028"],
    )
    pitch = InvestorPitch(funding_requirement_and_use=ReportSection(
        user_inputs=[statement],
    ))
    state = {
        "idea": "Open a flower shop in Bhawarkua, Indore.",
        "intake": intake,
        "finance_model": {},
        "evidence": [],
    }

    cleaned_pitch, pitch_withheld = _clean_investor_pitch(
        pitch,
        state,
        set(),
    )
    draft_report = StartupFeasibilityReport(
        financial_feasibility=ReportSection(user_inputs=[statement]),
    )
    cleaned_report, report_withheld = _clean_report(draft_report, state, set())

    assert pitch_withheld is False
    assert cleaned_pitch.funding_requirement_and_use.user_inputs[0].text == statement.text
    assert cleaned_pitch.funding_requirement_and_use.user_inputs[0].evidence_ids == []
    assert report_withheld is False
    assert cleaned_report.financial_feasibility.user_inputs[0].text == statement.text
    assert cleaned_report.financial_feasibility.user_inputs[0].evidence_ids == []


def test_pitch_failure_uses_degraded_template():
    llm = FakeLLM(fail_schemas={"InvestorPitchDraft"})
    tools, _calls = make_tools()
    result = invoke(llm, tools)

    assert result["report"].investor_pitch is not None
    assert result["node_status"]["pitch"] == "degraded"
    assert result["report"].investor_pitch.readiness == "draft_for_review"
    assert result["report"].investor_pitch.before_you_present


def test_product_retry_recomputes_finance_and_risk(monkeypatch):
    llm = FakeLLM()
    tools, _calls = make_tools()

    def product_blocker(*_args, **_kwargs):
        return [Issue(
            target_node="product",
            severity="blocker",
            message="Product must be reviewed.",
        )]

    monkeypatch.setattr("app.graph.validate.validate_analysis", product_blocker)
    result = invoke(llm, tools)

    assert result["retry_count"] == 1
    assert llm.calls.count("ProductCoreOutput") == 2
    assert llm.calls.count("ProductRoadmapOutput") == 2
    assert llm.calls.count("ProductTechStackOutput") == 2
    assert llm.calls.count("FinanceInputs") == 2
    assert llm.calls.count("RiskRegister") == 2


def test_retried_research_uses_new_ids_without_breaking_prior_citations(monkeypatch):
    llm = FakeLLM()
    tools, _calls = make_tools()

    def market_blocker(*_args, **_kwargs):
        return [Issue(
            target_node="market",
            severity="blocker",
            message="Market evidence requires another pass.",
        )]

    monkeypatch.setattr("app.graph.validate.validate_analysis", market_blocker)
    result = invoke(llm, tools)
    evidence_ids = [item.id for item in result["evidence"]]

    assert result["retry_count"] == 1
    assert len(evidence_ids) == len(set(evidence_ids))
    assert any(item.startswith("mkt_r0_") for item in evidence_ids)
    assert any(item.startswith("mkt_r1_") for item in evidence_ids)
    assert all(
        evidence_id in set(evidence_ids)
        for finding in result["market"].demand_signals + result["market"].pain_points
        for evidence_id in finding.evidence_ids
    )


def test_persistent_blocker_triggers_exactly_one_targeted_retry():
    llm = FakeLLM(finance_factory=lambda _count: finance_inputs(expensive=True))
    tools, calls = make_tools()
    result = invoke(llm, tools)

    assert result["retry_count"] == 1
    assert llm.finance_calls == 2
    assert set(calls["web_search"]) == EXPECTED_GRAPH_WEB_SEARCHES
    assert len(calls["web_search"]) == len(EXPECTED_GRAPH_WEB_SEARCHES)
    assert any("LTV:CAC" in item for item in result["report"].known_limitations)
    assert result["report"] is not None


def test_invalid_citations_are_removed_or_downgraded():
    llm = FakeLLM()
    tools, _calls = make_tools()
    result = invoke(llm, tools)

    market = result["market"]
    assert all(
        evidence_id in {item.id for item in result["evidence"]}
        for finding in market.demand_signals + market.pain_points
        for evidence_id in finding.evidence_ids
    )
    assert "unknown-market-id" not in market.demand_signals[0].evidence_ids
    successful_ids = {
        item.id for item in result["evidence"] if item.status == "ok"
    }
    assert result["competitors"][0].evidence_ids
    assert set(result["competitors"][0].evidence_ids) <= successful_ids


def test_same_input_has_same_scorecard():
    tools1, _ = make_tools()
    tools2, _ = make_tools()
    first = invoke(FakeLLM(), tools1)["scorecard"]
    second = invoke(FakeLLM(), tools2)["scorecard"]
    assert first == second


def test_empty_keyword_results_retry_with_shorter_phrase():
    llm = FakeLLM(keyword_query="restaurant management software")
    tools, calls = make_tools(short_keyword_only=True)
    result = invoke(llm, tools)

    assert "restaurant management software" in calls["hacker_news"]
    assert "restaurant management" in calls["hacker_news"]
    assert "restaurant management software" in calls["google_trends"]
    assert "restaurant management" in calls["google_trends"]
    assert any(
        item.query == "restaurant management" and item.status == "ok"
        for item in result["evidence"]
    )
