import logging

from app.core_logic.state import (
    FinanceInputs,
    Issue,
    NumericClaim,
    RestaurantFinanceInputs,
    UnitEconomicsFinanceInputs,
)
from app.core_logic.checks import evidence_supports_text
from app.graph.common import LLMCall, call_model, node_failure_reason

logger = logging.getLogger(__name__)
from app.graph.pitch import _founder_intake_basis_matches, _unsupported_numbers
from app.graph.schemas import (
    FeasibilityReportDraft,
    PitchSummary,
    InvestorPitch,
    ProductPlan,
    Report,
    ReportDecisionSummary,
    ReportSection,
    ReportStatement,
    RiskRegister,
    ScenarioRange,
    StartupFeasibilityReport,
)
from app.graph.state import GraphState
from app.graph.prompt_context import build_prompt_context
from app.llm_budget import prompt_user_text


REPORT_SYSTEM = (
    "Write a decision-ready feasibility and opportunity report for any startup "
    "industry. Use only supplied state and successful evidence. Return concise, "
    "specific sections for the executive summary, problem, customer segments, "
    "market opportunity and sizing method, competitor intelligence, differentiation, "
    "business model, financial feasibility, operational requirements/dependencies, "
    "go-to-market, MVP roadmap, risks/regulation, validation experiments, prioritized "
    "next steps, and final recommendation. For each section, place statements in "
    "the statements list and classify each as user_inputs, verified_evidence, "
    "estimates, assumptions, or recommendations. Cite exact evidence_ids for "
    "source-backed statements. Preserve the source basis for founder-provided inputs. "
    "Explain the supplied calculation basis for estimates and the basis for assumptions. "
    "In go-to-market include target segments, positioning, channels, all 90-day launch "
    "phases, the finance-linked monthly marketing budget, acquisition-cost status, "
    "retention actions, and KPIs. For each risk include its local reason, early warning "
    "sign, mitigation, mitigation cost or explicit not-estimated status, and rating basis. "
    "Recommendations must be actionable and clearly be recommendations, never facts. "
    "If information "
    "is absent, do not fill the gap with a guess; put it in open_questions. Do not "
    "invent market sizes, competitor details, prices, costs, customer interviews, "
    "or traction. When critical inputs are missing, use the wording 'Validate first' "
    "and list them in plain language; never recommend scaling without evidence. Do not repeat "
    "a key agent finding across multiple sections; keep deterministic finance, "
    "competitor, and decision-summary values in their structured data rather than "
    "rephrasing the same figures in narrative. "
    "Name finance cases Conservative, Base, and Optimistic. Use only the deterministic "
    "24-month ramped cash-flow payback; if not reached, preserve the model's reason "
    "and do not substitute a flat/simple payback estimate. "
    "URLs or dates in prose; citations are linked to the source list in the report."
    "Each section's open_questions is a separate list of strings; do not use "
    "kind='open_questions' or place questions in statements. "
    "Return sections as a JSON array, never as a JSON-encoded string."
)
REPORT_SECTIONS = (
    "executive_summary",
    "problem_validation",
    "customer_analysis",
    "operational_requirements",
    "market_opportunity",
    "competitor_intelligence",
    "differentiation",
    "business_model",
    "financial_feasibility",
    "go_to_market",
    "mvp_roadmap",
    "risks",
    "validation_experiments",
    "prioritized_next_steps",
    "final_recommendation",
)
REPORT_CATEGORIES = (
    "user_inputs",
    "verified_evidence",
    "estimates",
    "assumptions",
    "recommendations",
)


def _decision_summary(
    state: GraphState,
    report: StartupFeasibilityReport,
) -> ReportDecisionSummary:
    model = state.get("finance_model", {})
    scenarios = model.get("scenarios", {}) if isinstance(model, dict) else {}

    def scenario_for(name: str) -> dict[str, object]:
        if not isinstance(scenarios, dict):
            return {}
        legacy_name = {
            "conservative": "low",
            "optimistic": "high",
        }.get(name, name)
        scenario = scenarios.get(name, scenarios.get(legacy_name))
        return scenario if isinstance(scenario, dict) else {}

    def scenario_range(
        field: str,
        *,
        parent: str | None = None,
    ) -> ScenarioRange:
        values: dict[str, float | None] = {}
        for name in ("conservative", "base", "optimistic"):
            scenario = scenario_for(name)
            container = scenario.get(parent, {}) if parent else scenario
            value = container.get(field) if isinstance(container, dict) else None
            values[name] = (
                float(value)
                if isinstance(value, (int, float)) and not isinstance(value, bool)
                else None
            )
        return ScenarioRange(**values)

    scorecard = state.get("scorecard")
    plan = state.get("plan")
    risk_register: RiskRegister | None = state.get("risk_register")
    risks = (
        sorted(
            risk_register.risks,
            key=lambda risk: risk.likelihood * risk.impact,
            reverse=True,
        )[:3]
        if risk_register is not None
        else []
    )
    actions = [
        statement.text
        for statement in report.prioritized_next_steps.recommendations[:3]
    ]
    return ReportDecisionSummary(
        verdict=(
            "Validate first"
            if scorecard is None or scorecard.insufficient_data
            else scorecard.verdict
        ),
        data_confidence=(
            scorecard.data_confidence if scorecard is not None else None
        ),
        currency=(
            str(model.get("currency") or plan.currency)
            if plan is not None
            else str(model.get("currency") or "INR")
        ),
        unit=(
            str(model.get("unit") or plan.revenue_unit)
            if plan is not None
            else str(model.get("unit") or "unit")
        ),
        investment_required=scenario_range(
            "total_investment_required",
            parent="startup_investment",
        ),
        break_even_monthly_units=scenario_range("break_even_monthly_units"),
        break_even_units_per_day=scenario_range("break_even_units_per_day"),
        payback_months=scenario_range("payback_months_ramped"),
        top_risks=[risk.description for risk in risks],
        next_actions=actions,
        payback_explanations={
            name: (
                str(scenario_for(name)["payback_reason"])
                if scenario_for(name).get("payback_reason")
                else "Not reached within the modeled horizon."
            )
            for name in ("conservative", "base", "optimistic")
        },
    )


def _statement(
    text: str,
    *,
    evidence_ids: list[str] | None = None,
    basis: str | None = None,
) -> ReportStatement:
    return ReportStatement(
        text=text,
        evidence_ids=evidence_ids or [],
        basis=basis,
    )


def _validation_items(state: GraphState) -> list[str]:
    model = state.get("finance_model", {})
    owner_decision = state.get("owner_decision", {})
    raw_missing: list[object] = []
    for source in (owner_decision, model):
        if not isinstance(source, dict):
            continue
        for key in ("missing_inputs", "scenario_missing_inputs"):
            values = source.get(key)
            if isinstance(values, list):
                raw_missing.extend(values)
    labels = {
        "selling_price": "Confirm a realistic selling price with local bouquet prices.",
        "evidence_based_selling_price": "Check local bouquet prices and test willingness to pay.",
        "variable_cost_per_unit": "Get per-order flower, packaging, delivery, and payment costs.",
        "monthly_fixed_cost_benchmarks": "Confirm monthly rent, staff, utilities, and marketing costs.",
        "startup_investment_benchmarks": "Get quotes for setup, equipment, deposit, and opening stock.",
        "monthly_sales_volume_base": "Validate realistic daily sales with a small local test.",
    }
    result: list[str] = []
    for item in raw_missing:
        if not isinstance(item, str):
            continue
        label = labels.get(item, item.replace("_", " ").capitalize() + ".")
        if label not in result:
            result.append(label)
        if len(result) == 3:
            break
    return result or [
        "Confirm local prices and customer willingness to pay.",
        "Validate daily demand and operating capacity.",
        "Get local quotes for rent, supplies, and setup.",
    ]


def _period_label(period: str) -> str:
    return {
        "days_1_30": "Days 1-30",
        "days_31_60": "Days 31-60",
        "days_61_90": "Days 61-90",
    }.get(period, period.replace("_", " "))


def _marketing_report_entries(
    product: ProductPlan | None,
    successful_ids: set[str] | None = None,
) -> tuple[
    list[ReportStatement],
    list[ReportStatement],
    list[ReportStatement],
    list[str],
]:
    if product is None:
        return [], [], [], ["Marketing plan was unavailable."]
    strategy = product.marketing_strategy
    recommendations: list[ReportStatement] = []
    estimates: list[ReportStatement] = []
    verified: list[ReportStatement] = []
    questions = list(strategy.open_questions)

    for segment in strategy.target_segments[:4]:
        recommendations.append(_statement(
            f"Target segment: {segment}",
            basis="Target segment from the product and marketing plan; validate through customer tests.",
        ))
    if strategy.positioning:
        recommendations.append(_statement(
            f"Positioning: {strategy.positioning}",
            basis="Positioning recommendation; test against customer alternatives.",
        ))
    for channel in strategy.channels[:6]:
        recommendations.append(_statement(
            f"Channel - {channel.name}: {channel.activity} "
            f"Measure {channel.success_measure}.",
            basis="Channel recommendation; confirm performance in a small pilot.",
        ))
    for phase in strategy.launch_plan_90_days:
        actions = "; ".join(phase.activities[:4])
        recommendations.append(_statement(
            f"{_period_label(phase.period)} — {phase.objective}"
            + (f" Actions: {actions}." if actions else ""),
            basis="Proposed launch plan; adjust using measured pilot results.",
        ))
    if strategy.retention_plan:
        recommendations.append(_statement(
            "Retention: " + "; ".join(strategy.retention_plan[:5]),
            basis="Retention recommendation; validate with customer behavior.",
        ))
    if strategy.kpis:
        recommendations.append(_statement(
            "KPIs: " + "; ".join(strategy.kpis[:7]),
            basis="Measures to track during the marketing pilot.",
        ))

    budget = strategy.monthly_budget
    if budget.amount is None:
        questions.append(
            "No monthly marketing amount is included in the finance base case; obtain a budget before launch."
        )
    else:
        estimates.append(_statement(
            f"Monthly marketing budget (finance base case): "
            f"{budget.currency or 'currency not set'} {budget.amount:,.2f} "
            f"({budget.label}).",
            evidence_ids=budget.evidence_ids,
            basis=(
                f"{budget.basis} "
                + (f"Formula: {budget.formula}." if budget.formula else "")
            ).strip(),
        ))
    if strategy.expected_acquisition_cost is None:
        questions.append(
            "Expected acquisition cost is unavailable; measure campaign spend per new paying customer during the pilot."
        )
    else:
        claim = strategy.expected_acquisition_cost
        evidence_id = (
            claim.evidence_id
            if claim.tag == "evidence"
            and claim.evidence_id
            and claim.evidence_id in (successful_ids or set())
            else None
        )
        if evidence_id:
            verified.append(_statement(
                f"Research-sourced expected acquisition cost: "
                f"{claim.currency or ''} {claim.value:g} {claim.unit or ''}.",
                evidence_ids=[evidence_id],
                basis=claim.basis,
            ))
        elif claim.tag in {"founder_input", "user_input"}:
            estimates.append(_statement(
                f"Founder-provided expected acquisition cost: "
                f"{claim.currency or ''} {claim.value:g} {claim.unit or ''}.",
                basis=claim.basis,
            ))
        else:
            estimates.append(_statement(
                f"Estimated expected acquisition cost: "
                f"{claim.currency or ''} {claim.value:g} {claim.unit or ''}.",
                basis=(
                    claim.basis
                    or "Unverified planning estimate; test using campaign spend and new paying customers."
                ),
            ))
    return recommendations, estimates, verified, list(dict.fromkeys(questions))


def _numeric_claim_statement(
    name: str,
    claim: NumericClaim,
    successful_ids: set[str],
    *,
    unit: str | None = None,
) -> tuple[str, ReportStatement]:
    label = name.replace("_", " ")
    value = f"{claim.value:g}"
    if claim.currency:
        value = f"{claim.currency} {value}"
    if unit or claim.unit:
        value = f"{value} {unit or claim.unit}"
    statement = _statement(
        f"{label}: {value}.",
        evidence_ids=(
            [claim.evidence_id]
            if claim.tag == "evidence"
            and claim.evidence_id in successful_ids
            else []
        ),
        basis=claim.basis,
    )
    if claim.tag == "evidence" and statement.evidence_ids:
        return "verified_evidence", statement
    if claim.tag in {"user_input", "founder_input"}:
        return "user_inputs", statement
    return "assumptions", statement.model_copy(update={
        "basis": claim.basis or "This value is unverified and must be validated.",
    })


def _fallback_report(state: GraphState) -> StartupFeasibilityReport:
    evidence = state.get("evidence", [])
    successful_ids = {
        item.id for item in evidence if item.status == "ok"
    }
    plan = state.get("plan")
    is_flower_shop = bool(
        plan is not None
        and any(
            term in f"{plan.category} {plan.normalized_idea}".casefold()
            for term in ("flower", "florist")
        )
    )
    market = state.get("market")
    product: ProductPlan | None = state.get("product")
    finance = state.get("finance_inputs")
    intake = state.get("intake")
    intake_currency = (
        plan.currency
        if plan is not None
        else finance.currency
        if finance is not None
        else "INR"
    )
    risk_register: RiskRegister | None = state.get("risk_register")
    scorecard = state.get("scorecard")
    sections = {
        name: ReportSection() for name in REPORT_SECTIONS
    }

    def add(
        section_name: str,
        category: str,
        statement: ReportStatement,
    ) -> None:
        section = sections[section_name]
        current = getattr(section, category)
        sections[section_name] = section.model_copy(update={
            category: [*current, statement],
        })

    if intake is not None:
        if intake.budget is not None:
            add(
                "financial_feasibility",
                "user_inputs",
                _statement(
                    f"Founder-provided launch budget ceiling: "
                    f"{intake_currency} {intake.budget:,.2f}; "
                    "this is not the same as cash available.",
                    basis=(
                        f"Founder intake budget: "
                        f"{intake_currency} {intake.budget:,.2f}"
                    ),
                ),
            )
        if intake.funds_available is not None:
            add(
                "financial_feasibility",
                "user_inputs",
                _statement(
                    f"Founder-provided capital available before launch: "
                    f"{intake_currency} {intake.funds_available:,.2f}.",
                    basis=(
                        "Founder intake funds_available: "
                        f"{intake_currency} {intake.funds_available:,.2f}"
                    ),
                ),
            )

    def add_market_insights(section_name: str, field: str) -> None:
        if market is None:
            return
        insights = getattr(market, field)
        for insight in insights:
            ids = [
                evidence_id
                for evidence_id in insight.evidence_ids
                if evidence_id in successful_ids
            ]
            if ids:
                add(
                    section_name,
                    "verified_evidence",
                    _statement(insight.text, evidence_ids=ids),
                )
        if not insights:
            sections[section_name].open_questions.append(
                "No cited market research was available for this section."
            )

    if plan is not None:
        add(
            "executive_summary",
            "user_inputs",
            _statement(
                state.get("idea", plan.normalized_idea),
                basis=state.get("idea", plan.normalized_idea),
            ),
        )
    sections["executive_summary"].open_questions.append(
        "Primary customer interviews and paid-demand tests were not supplied."
    )

    add_market_insights("problem_validation", "pain_points")
    if not sections["problem_validation"].verified_evidence:
        sections["problem_validation"].open_questions.append(
            "Customer pain is not validated by cited market findings."
        )

    if plan is not None:
        add(
            "customer_analysis",
            "assumptions",
            _statement(
                f"Initial target customer: {plan.target_customer}.",
                basis="Planner hypothesis; no primary customer interviews were supplied.",
            ),
        )
    if product is not None:
        add(
            "customer_analysis",
            "assumptions",
            _statement(
                f"Ideal customer hypothesis: {product.ideal_customer}.",
                basis="Product-agent hypothesis; validate with prospective customers.",
            ),
        )
    sections["customer_analysis"].open_questions.append(
        "Confirm buyer, user, purchase authority, current alternatives, and willingness to pay."
    )
    sections["operational_requirements"].recommendations.append(_statement(
        "Map the facilities, equipment, people, suppliers, technology, permissions, "
        "and dependencies required to deliver the chosen product or service."
    ))
    sections["operational_requirements"].open_questions.extend([
        "Confirm the operating location, delivery workflow, supplier availability, and required resources.",
        "Identify permits, insurance, contracts, and sector-specific compliance with a qualified local adviser.",
    ])

    add_market_insights("market_opportunity", "demand_signals")
    if market is not None and market.market_size_estimate is not None:
        category, statement = _numeric_claim_statement(
            "Market size estimate",
            market.market_size_estimate,
            successful_ids,
        )
        add("market_opportunity", category, statement)
        if market.market_size_methodology:
            add(
                "market_opportunity",
                "verified_evidence" if category == "verified_evidence" else "assumptions",
                _statement(
                    f"Sizing method: {market.market_size_methodology}",
                    evidence_ids=(
                        [market.market_size_estimate.evidence_id]
                        if category == "verified_evidence"
                        and market.market_size_estimate.evidence_id
                        else []
                    ),
                    basis=(
                        None
                        if category == "verified_evidence"
                        else "Methodology supplied with an unverified market estimate."
                    ),
                ),
            )
    if market is None or market.market_size_estimate is None:
        sections["market_opportunity"].open_questions.append(
            "No defensible market-size estimate was available."
        )

    for competitor in state.get("competitors", []):
        ids = [
            evidence_id
            for evidence_id in competitor.evidence_ids
            if evidence_id in successful_ids
        ]
        if ids:
            add(
                "competitor_intelligence",
                "verified_evidence",
                _statement(
                    competitor.name,
                    evidence_ids=ids,
                    basis="Source supports the competitor's presence, not unlisted attributes.",
                ),
            )
    if not sections["competitor_intelligence"].verified_evidence:
        sections["competitor_intelligence"].open_questions.append(
            "No competitor passed the evidence and relevance checks; this is not proof of no competition."
        )

    if product is not None:
        if (
            product.positioning.strip()
            and "unavailable" not in product.positioning.casefold()
        ):
            add(
                "differentiation",
                "assumptions",
                _statement(
                    product.positioning,
                    basis="Product positioning hypothesis; no customer preference test was supplied.",
                ),
            )
        for gap in product.competitor_gaps:
            ids = [
                evidence_id
                for evidence_id in gap.evidence_ids
                if evidence_id in successful_ids
            ]
            competitor_sources = [
                item for item in evidence
                if item.id in ids and item.status == "ok"
            ]
            if ids and evidence_supports_text(gap.gap, competitor_sources, ids):
                add(
                    "differentiation",
                    "verified_evidence",
                    _statement(
                        f"{gap.competitor_name}: {gap.gap}",
                        evidence_ids=ids,
                    ),
                )
    sections["differentiation"].recommendations.append(_statement(
        "Test the proposed advantage against the strongest verified alternatives.",
    ))

    if product is not None:
        price_claim = product.pricing_hypothesis.amount
        if (
            price_claim.value > 0
            and not (
                price_claim.basis
                and price_claim.basis.startswith("Placeholder only;")
            )
        ):
            price_category, price_statement = _numeric_claim_statement(
                "Proposed price",
                price_claim,
                successful_ids,
                unit=product.pricing_hypothesis.unit,
            )
            add("business_model", price_category, price_statement)
        else:
            sections["business_model"].open_questions.append(
                "Confirm a nonzero selling price with comparable offers and customer tests."
            )
    if plan is not None:
        model_statements = {
            "subscription": "Revenue is expected from recurring customer subscriptions.",
            "transactional": (
                f"Revenue is expected from individual sales by {plan.revenue_unit}."
                if plan.revenue_unit.strip().casefold() not in {"", "unit"}
                else "Revenue is expected from individual customer purchases."
            ),
            "services": (
                f"Revenue is expected from completed {plan.revenue_unit}."
                if plan.revenue_unit.strip().casefold() not in {"", "unit"}
                else "Revenue is expected from completed service work."
            ),
        }
        model_statement = model_statements.get(plan.revenue_model)
        if model_statement:
            add(
                "business_model",
                "assumptions",
                _statement(
                    model_statement,
                    basis="Working business-model assumption; confirm the payer and payment terms.",
                ),
            )
        else:
            sections["business_model"].open_questions.append(
                "Confirm what customers will pay for and whether purchases are one-time or recurring."
            )
        for stream in plan.revenue_streams[:4]:
            add(
                "business_model",
                "assumptions",
                _statement(
                    stream,
                    basis="Potential revenue stream identified during planning; not validated.",
                ),
            )
    sections["business_model"].open_questions.append(
        "Validate payer, packaging, recurring versus one-time revenue, and willingness to pay."
    )

    if finance is not None:
        currency = finance.currency
        finance_values = finance.model_dump()
        unit = (
            finance.unit
            if isinstance(finance, UnitEconomicsFinanceInputs)
            else plan.revenue_unit
            if plan is not None
            else "customer"
        )
        finance_model = state.get("finance_model", {})
        modeled_unit = str(finance_model.get("unit") or unit)
        modeled_unit_plural = (
            modeled_unit
            if modeled_unit.casefold().endswith("s")
            else f"{modeled_unit}s"
        )
        field_labels = {
            "price": "Price per paying customer per month",
            "expected_customers": "Monthly active paying customers",
            "cac": "Customer acquisition cost",
            "monthly_churn": "Monthly customer churn",
            "gross_margin": "Gross margin assumption",
            "price_per_unit": f"Price per {unit}",
            "monthly_units": f"Monthly {modeled_unit_plural} (not unique customers)",
            "variable_cost_per_unit": f"Variable cost per {unit}",
            "operating_days_per_month": "Operating days per month",
            "fixed_monthly_costs": "Fixed operating costs per month",
            "build_months": "Estimated build duration",
            "initial_investment": "Initial investment",
            "funds_available": "Capital available before initial investment",
        }
        for field_name, raw_claim in finance_values.items():
            if not isinstance(raw_claim, dict) or "value" not in raw_claim:
                continue
            claim = NumericClaim.model_validate(raw_claim)
            claim_unit = (
                f"{currency} / month"
                if field_name in {
                    "fixed_monthly_costs",
                    "funds_available",
                    "initial_investment",
                }
                else f"{currency} / {unit}"
                if field_name in {"price_per_unit", "variable_cost_per_unit"}
                else "customers / month"
                if field_name == "expected_customers"
                else f"{modeled_unit_plural} / month"
                if field_name == "monthly_units"
                else "days / month"
                if field_name == "operating_days_per_month"
                else currency
                if field_name in {"price", "cac"}
                else None
            )
            category, statement = _numeric_claim_statement(
                field_labels.get(field_name, field_name.replace("_", " ")),
                claim,
                successful_ids,
                unit=claim_unit,
            )
            add("financial_feasibility", category, statement)

        model = finance_model
        model_status = model.get("status")
        missing = model.get("missing_inputs", [])
        if model_status != "ready":
            missing_labels = (
                ", ".join(field_labels.get(str(name), str(name).replace("_", " "))
                          for name in missing)
                if isinstance(missing, list) and missing
                else "a supported model or consistent financial inputs"
            )
            sections["financial_feasibility"].open_questions.append(
                f"Financial scenario unavailable or incomplete. Missing or unresolved: {missing_labels}."
            )
        if model_status == "underfunded":
            sections["financial_feasibility"].open_questions.append(
                "Available capital is below the modeled initial investment; runway is withheld."
            )

        metric_labels = {
            "monthly_revenue": ("Modeled monthly revenue", f"{currency} / month"),
            "monthly_variable_costs": ("Modeled variable costs", f"{currency} / month"),
            "monthly_gross_profit": ("Modeled gross profit", f"{currency} / month"),
            "monthly_acquisition_spend": (
                "Modeled replacement acquisition spend",
                f"{currency} / month",
            ),
            "contribution_margin_per_unit": (
                f"Contribution per {unit}",
                f"{currency} / {unit}",
            ),
            "contribution_margin_percent": ("Contribution margin", "%"),
            "gross_margin": ("Gross margin", "%"),
            "fixed_monthly_costs": ("Fixed costs", f"{currency} / month"),
            "operating_profit_loss": ("Operating profit / loss", f"{currency} / month"),
            "monthly_cash_burn": ("Monthly cash burn", f"{currency} / month"),
            "break_even_customers": ("Break-even active customers", "customers / month"),
            "break_even_monthly_units": (
                f"Break-even monthly {modeled_unit_plural}",
                f"{modeled_unit_plural} / month",
            ),
            "break_even_units_per_operating_day": (
                f"Break-even {modeled_unit_plural} per operating day",
                f"{modeled_unit_plural} / day",
            ),
            "break_even_monthly_orders": ("Break-even monthly orders", "orders / month"),
            "break_even_orders_per_operating_day": (
                "Break-even orders per operating day",
                "orders / day",
            ),
            "initial_investment": ("Initial investment", currency),
            "funds_available": ("Capital available before investment", currency),
            "capital_after_initial_investment": (
                "Capital after initial investment",
                currency,
            ),
            "capital_shortfall": ("Initial investment shortfall", currency),
            "runway_months": ("Cash runway", "months"),
            "ltv": ("Lifetime value scenario", currency),
            "ltv_cac": ("Lifetime value to acquisition cost", "ratio"),
            "payback_months": ("Customer acquisition payback", "months"),
        }
        if model_status in {"ready", "underfunded"}:
            for name, (label, metric_unit) in metric_labels.items():
                value = model.get(name)
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    continue
                if metric_unit.endswith("%") and name == "gross_margin":
                    value *= 100
                add(
                    "financial_feasibility",
                    "estimates",
                    _statement(
                        f"{label}: {value:g} {metric_unit}.",
                        basis=(
                            "Deterministic scenario calculation from the labeled inputs; "
                            "not an actual result or growth forecast."
                        ),
                    ),
                )
        acquisition_scope = (
            "Subscription acquisition spend assumes replacement of churned customers "
            "only and excludes growth acquisition. "
            if model.get("model_type") == "subscription"
            else ""
        )
        sections["financial_feasibility"].open_questions.append(
            acquisition_scope
            + "Taxes, debt service, depreciation, working-capital timing, and "
            "unlisted launch costs are not modeled."
        )
    else:
        model = state.get("finance_model", {})
        has_scenarios = (
            isinstance(model, dict)
            and isinstance(model.get("scenarios"), dict)
            and bool(model["scenarios"])
        )
        if not has_scenarios:
            sections["financial_feasibility"].open_questions.append(
                "Financial inputs or a validated model were unavailable."
            )
        sections["financial_feasibility"].open_questions.append(
            "One-time launch costs, taxes, and working-capital needs are not modeled."
        )

    finance_model = state.get("finance_model", {})
    scenarios = (
        finance_model.get("scenarios", {})
        if isinstance(finance_model, dict)
        else {}
    )
    if is_flower_shop and isinstance(scenarios, dict):
        currency_value = (
            finance_model.get("currency")
            if isinstance(finance_model, dict)
            else None
        )
        currency = str(currency_value or intake_currency)
        unit_value = (
            finance_model.get("unit")
            if isinstance(finance_model, dict)
            else None
        )
        unit = str(unit_value or (plan.revenue_unit if plan is not None else "order"))
        unit_plural = unit if unit.casefold().endswith("s") else f"{unit}s"
        for scenario_name in ("conservative", "base", "optimistic"):
            scenario = scenarios.get(scenario_name)
            if not isinstance(scenario, dict):
                continue
            details: list[str] = []
            price = scenario.get("selling_price")
            variable_cost = scenario.get("variable_cost_per_unit")
            fixed_costs = scenario.get("monthly_fixed_costs")
            monthly_volume = scenario.get("monthly_volume")
            monthly_profit = scenario.get("monthly_profit")
            if isinstance(price, (int, float)) and not isinstance(price, bool) and price > 0:
                details.append(f"price {currency} {price:,.2f} per {unit}")
            if isinstance(variable_cost, (int, float)) and not isinstance(variable_cost, bool):
                details.append(f"variable cost {currency} {variable_cost:,.2f} per {unit}")
            if isinstance(fixed_costs, (int, float)) and not isinstance(fixed_costs, bool):
                details.append(f"fixed costs {currency} {fixed_costs:,.2f} per month")
            if isinstance(monthly_volume, (int, float)) and not isinstance(monthly_volume, bool):
                details.append(f"modeled volume {monthly_volume:,.1f} {unit_plural} per month")
            if isinstance(monthly_profit, (int, float)) and not isinstance(monthly_profit, bool):
                details.append(
                    f"modeled operating profit/loss {currency} {monthly_profit:,.2f} per month"
                )

            investment = scenario.get("startup_investment")
            investment = investment if isinstance(investment, dict) else {}
            required_investment = investment.get("total_investment_required")
            setup_costs = investment.get("capex_subtotal")
            if isinstance(required_investment, (int, float)) and not isinstance(
                required_investment, bool
            ):
                details.append(
                    f"estimated startup investment {currency} {required_investment:,.2f}"
                )
            elif isinstance(setup_costs, (int, float)) and not isinstance(setup_costs, bool):
                details.append(
                    f"estimated setup costs {currency} {setup_costs:,.2f}; "
                    "working capital is not included"
                )

            break_even_daily = scenario.get("break_even_units_per_day")
            if isinstance(break_even_daily, (int, float)) and not isinstance(
                break_even_daily, bool
            ):
                details.append(
                    f"break-even sales per operating day: about {break_even_daily:g}"
                )
            payback = scenario.get("payback_months_ramped")
            if isinstance(payback, (int, float)) and not isinstance(payback, bool):
                details.append(f"modeled payback {payback:g} months")
            else:
                reason = scenario.get("payback_reason")
                if isinstance(reason, str) and reason.strip():
                    details.append(f"payback not reached: {reason.strip().rstrip('.')}")
            if not details:
                continue

            basis_parts = [
                scenario.get("selling_price_basis"),
                scenario.get("variable_cost_basis"),
                scenario.get("monthly_volume_basis"),
                scenario.get("operating_days_basis"),
                investment.get("formula"),
            ]
            basis = " ".join(
                value.strip()
                for value in basis_parts
                if isinstance(value, str) and value.strip()
            )
            if isinstance(monthly_volume, (int, float)) and not isinstance(monthly_volume, bool):
                basis += (
                    f" Profit and payback depend on reaching this modeled volume "
                    f"of {monthly_volume:g} {unit_plural} per month; it is not a sales forecast."
                )
            else:
                basis += (
                    " Profit and payback depend on validated sales volume, which is not established."
                )
            add(
                "financial_feasibility",
                "estimates",
                _statement(
                    f"{scenario_name.title()} scenario: " + "; ".join(details) + ".",
                    basis=basis,
                ),
            )

    sections["go_to_market"].recommendations.append(_statement(
        "Reach a clearly defined target segment through a small pilot; measure "
        "problem frequency, adoption, repeat use, and willingness to pay."
    ))
    (
        marketing_recommendations,
        marketing_estimates,
        marketing_verified,
        marketing_questions,
    ) = _marketing_report_entries(product, successful_ids)
    sections["go_to_market"].recommendations.extend(marketing_recommendations)
    sections["go_to_market"].estimates.extend(marketing_estimates)
    sections["go_to_market"].verified_evidence.extend(marketing_verified)
    sections["go_to_market"].open_questions.extend(marketing_questions)

    if product is not None:
        for feature in product.mvp_features.must_have:
            add(
                "mvp_roadmap",
                "recommendations",
                _statement(
                    feature,
                    basis="MVP feature hypothesis; confirm through customer discovery.",
                ),
            )
        for phase in product.roadmap:
            add(
                "mvp_roadmap",
                "estimates",
                _statement(
                    f"{phase.name}: {phase.outcome} ({phase.months.value:g} months).",
                    basis=phase.months.basis or "Product-agent roadmap estimate; validate before committing.",
                    evidence_ids=(
                        [phase.months.evidence_id]
                        if phase.months.tag == "evidence"
                        and phase.months.evidence_id in successful_ids
                        else []
                    ),
                ),
            )
    if not sections["mvp_roadmap"].recommendations:
        sections["mvp_roadmap"].open_questions.append(
            "No validated MVP scope or roadmap is available."
        )

    if risk_register is not None:
        for risk in risk_register.risks:
            ids = [
                evidence_id
                for evidence_id in risk.evidence_ids
                if evidence_id in successful_ids
            ]
            cost = risk.mitigation_cost
            if cost is not None and cost.evidence_id in successful_ids:
                ids.append(cost.evidence_id)
            cost_text = (
                f"{cost.label} mitigation-cost range "
                f"{cost.currency} {cost.low:,.2f}/{cost.base:,.2f}/{cost.high:,.2f} "
                f"{cost.unit}; {cost.basis}"
                if cost is not None
                else risk.mitigation_cost_note
            )
            add(
                "risks",
                "assumptions",
                _statement(
                    f"{risk.category.title()}: {risk.description} "
                    f"Likelihood {risk.likelihood}/5, impact {risk.impact}/5. "
                    f"Local reason: {risk.local_reason} "
                    f"Early warning: {risk.early_warning_sign} "
                    f"Mitigation: {risk.mitigation} "
                    f"Mitigation cost: {cost_text}",
                    evidence_ids=list(dict.fromkeys(ids)),
                    basis=(
                        risk.rating_basis
                        or "Likelihood and impact are model assessments, not observed probabilities."
                    ),
                ),
            )
    else:
        sections["risks"].open_questions.append(
            "Risk register was unavailable; operational and regulatory exposure need review."
        )

    sections["validation_experiments"].recommendations.extend([
        _statement(
            "Interview prospective buyers in the target segment about problem frequency, "
            "current workaround, purchasing authority, and switching barriers."
        ),
        _statement(
            "Test willingness to pay with a concrete offer and record commitments before "
            "investing in a full build."
        ),
        _statement(
            "Run a narrow pilot with agreed success criteria; measure repeat use, delivery "
            "cost, retention, and paid conversion."
        ),
    ])

    sections["prioritized_next_steps"].recommendations.extend([
        _statement(
            "First, confirm the target buyer, user, problem, and existing alternative through direct conversations."
        ),
        _statement(
            "Second, gather sourced market and competitor evidence for the launch geography; record publication dates and scope."
        ),
        _statement(
            "Third, replace missing financial inputs with founder-verified quotes, supplier quotes, or observed pilot data and rerun break-even/runway."
        ),
        _statement(
            "Before committing capital, verify the operating dependencies, permits, and highest-impact risks for the chosen industry."
        ),
    ])

    if scorecard is not None:
        recommendation = (
            "Validate first; close the highest-impact evidence gaps before committing major spend."
            if scorecard.insufficient_data
            else (
                "Proceed to the next validation milestone, keeping spending conditional "
                "on measured customer demand."
            )
        )
        sections["final_recommendation"].recommendations.append(
            _statement(recommendation)
        )
    else:
        sections["final_recommendation"].open_questions.append(
            "The deterministic scorecard was unavailable; no go/no-go recommendation is supported."
        )
    report = StartupFeasibilityReport(**sections)
    finance_model = state.get("finance_model", {})
    return report.model_copy(update={
        "decision_summary": _decision_summary(state, report),
        "validation_required": (
            scorecard is None
            or scorecard.insufficient_data
            or (
                isinstance(finance_model, dict)
                and finance_model.get("scenario_status")
                in {"insufficient_data", "invalid_inputs"}
            )
        ),
        "validation_items": _validation_items(state),
    })


def _unsupported_number(text: str, state: GraphState) -> bool:
    probe = PitchSummary(
        one_liner=text,
        problem="",
        solution="",
        why_now="",
        market="",
        traction_plan="",
        ask_note="",
    )
    return bool(_unsupported_numbers(probe, state))


def _is_founder_quote(statement: ReportStatement, state: GraphState) -> bool:
    idea = state.get("idea", "")
    basis = statement.basis or ""

    def normalize(value: str) -> str:
        return " ".join(value.casefold().split())

    normalized_basis = normalize(basis)
    if not normalized_basis:
        return False
    if normalized_basis in normalize(idea):
        return True
    intake = state.get("intake")
    if _founder_intake_basis_matches(statement, intake):
        return True
    if intake is not None:
        for value in intake.model_dump(exclude_none=True).values():
            if isinstance(value, str) and normalized_basis in normalize(value):
                return True
    return False


def _clean_report(
    draft: StartupFeasibilityReport,
    state: GraphState,
    successful_ids: set[str],
) -> tuple[StartupFeasibilityReport, bool]:
    withheld = False
    withheld_claims: list[dict[str, str]] = []
    cleaned: dict[str, ReportSection] = {}
    for section_name in REPORT_SECTIONS:
        section = getattr(draft, section_name)
        open_questions = list(section.open_questions[:5])
        values: dict[str, object] = {}

        def log_withheld(
            category: str,
            statement: ReportStatement,
            reason: str,
        ) -> None:
            withheld_claims.append({
                "section": section_name,
                "kind": category,
                "reason": reason,
                "text": statement.text[:500],
            })
            logger.warning(
                "Report statement withheld section=%s kind=%s reason=%s "
                "evidence_ids=%s basis=%r text=%r",
                section_name,
                category,
                reason,
                statement.evidence_ids,
                statement.basis,
                statement.text[:500],
            )

        for category in REPORT_CATEGORIES:
            kept: list[ReportStatement] = []
            for statement in getattr(section, category)[:4]:
                ids = list(dict.fromkeys(
                    evidence_id
                    for evidence_id in statement.evidence_ids
                    if evidence_id in successful_ids
                ))
                if category == "verified_evidence" and not ids:
                    withheld = True
                    log_withheld(
                        category,
                        statement,
                        "no valid successful-source citation",
                    )
                    open_questions.append(
                        "An evidence claim was omitted because it had no valid successful-source citation."
                    )
                    continue
                if category == "verified_evidence" and not evidence_supports_text(
                    statement.text,
                    [
                        item for item in state.get("evidence", [])
                        if item.status == "ok" and item.id in ids
                    ],
                    ids,
                ):
                    withheld = True
                    log_withheld(
                        category,
                        statement,
                        "cited source does not support claim wording",
                    )
                    open_questions.append(
                        "A cited claim was omitted because the cited source text did not support its wording."
                    )
                    continue
                if category in {"estimates", "assumptions"} and not (
                    statement.basis and statement.basis.strip()
                ):
                    withheld = True
                    log_withheld(
                        category,
                        statement,
                        f"{category[:-1]} has no stated basis",
                    )
                    open_questions.append(
                        f"A {category[:-1]} was omitted because its basis was not stated."
                    )
                    continue
                if category == "user_inputs" and not _is_founder_quote(statement, state):
                    withheld = True
                    log_withheld(
                        category,
                        statement,
                        "founder-input basis does not match the supplied idea or intake",
                    )
                    open_questions.append(
                        "A founder input was omitted because its source text did not match the idea provided."
                    )
                    continue
                if _unsupported_number(statement.text, state):
                    withheld = True
                    log_withheld(
                        category,
                        statement,
                        "numeric value is not supported by evidence, intake, or model",
                    )
                    open_questions.append(
                        "A numeric claim was withheld because it was not present in the supplied evidence or structured model."
                    )
                    continue
                kept.append(statement.model_copy(update={"evidence_ids": ids}))
            values[category] = kept
        valid_questions = [
            question
            for question in open_questions
            if isinstance(question, str)
            and question.strip()
            and not _unsupported_number(question, state)
        ]
        if len(valid_questions) != len(open_questions):
            withheld = True
            for question in open_questions:
                if question not in valid_questions:
                    log_withheld(
                        "open_questions",
                        ReportStatement(text=question),
                        "question contains an unsupported numeric detail",
                    )
        values["open_questions"] = list(dict.fromkeys(valid_questions))[:6]
        cleaned[section_name] = section.model_copy(update=values)
    return StartupFeasibilityReport(**cleaned).model_copy(update={
        "withheld_claims": withheld_claims,
    }), withheld


def _expand_report_draft(
    draft: FeasibilityReportDraft,
) -> StartupFeasibilityReport:
    sections: dict[str, ReportSection] = {}
    for draft_section in draft.sections:
        section = sections.setdefault(
            draft_section.section,
            ReportSection(),
        )
        for statement in draft_section.statements:
            getattr(section, statement.kind).append(ReportStatement(
                text=statement.text,
                evidence_ids=statement.evidence_ids,
                basis=statement.basis,
            ))
        section.open_questions.extend(draft_section.open_questions)
    return StartupFeasibilityReport(**{
        section_name: section
        for section_name, section in sections.items()
    })


def _merge_fallback(
    report: StartupFeasibilityReport,
    fallback: StartupFeasibilityReport,
    state: GraphState,
) -> StartupFeasibilityReport:
    merged: dict[str, ReportSection] = {}
    fallback_filled: list[str] = []
    for section_name in REPORT_SECTIONS:
        section = getattr(report, section_name)
        backup = getattr(fallback, section_name)
        updates: dict[str, object] = {}
        filled_categories: list[str] = []
        for category in REPORT_CATEGORIES:
            if not getattr(section, category) and getattr(backup, category):
                updates[category] = getattr(backup, category)
                filled_categories.append(category)
        if not section.open_questions and backup.open_questions:
            updates["open_questions"] = backup.open_questions
        if filled_categories:
            fallback_filled.append(f"{section_name}({','.join(filled_categories)})")
        merged[section_name] = section.model_copy(update=updates)

    go_to_market = merged["go_to_market"]
    existing_marketing_text = " ".join(
        statement.text.casefold()
        for category in REPORT_CATEGORIES
        for statement in getattr(go_to_market, category)
    )
    marketing_updates: dict[str, object] = {}
    recommendations = list(go_to_market.recommendations)
    recommendation_markers = (
        "target segment:",
        "positioning:",
        "Channel -",
        "days 1-30",
        "days 31-60",
        "days 61-90",
        "retention:",
        "kpis:",
    )
    fallback_recommendations = fallback.go_to_market.recommendations
    for recommendation in fallback_recommendations:
        marker = next(
            (
                value for value in recommendation_markers
                if recommendation.text.casefold().startswith(value)
            ),
            None,
        )
        if marker and marker not in existing_marketing_text:
            recommendations.append(recommendation)
            existing_marketing_text += " " + recommendation.text.casefold()
    if len(recommendations) != len(go_to_market.recommendations):
        marketing_updates["recommendations"] = recommendations

    estimates = list(go_to_market.estimates)
    for estimate in fallback.go_to_market.estimates:
        if estimate.text.casefold().startswith(
            "monthly marketing budget (finance base case):"
        ):
            amount = estimate.text.split(":", 1)[1].split("(", 1)[0].strip().casefold()
            if amount not in existing_marketing_text:
                estimates.append(estimate)
    if len(estimates) != len(go_to_market.estimates):
        marketing_updates["estimates"] = estimates

    questions = list(go_to_market.open_questions)
    for question in fallback.go_to_market.open_questions:
        if (
            "expected acquisition cost" in question.casefold()
            and not any(
                "acquisition cost" in current.casefold()
                or "cac" in current.casefold()
                for current in questions
            )
        ):
            questions.append(question)
    if len(questions) != len(go_to_market.open_questions):
        marketing_updates["open_questions"] = list(dict.fromkeys(questions))
    if marketing_updates:
        merged["go_to_market"] = go_to_market.model_copy(
            update=marketing_updates
        )

    risk_register = state.get("risk_register")
    if risk_register is not None:
        risk_section = merged["risks"]
        existing_risk_text = " ".join(
            statement.text.casefold()
            for category in REPORT_CATEGORIES
            for statement in getattr(risk_section, category)
        )
        fallback_risks = fallback.risks.assumptions
        risk_statements = list(risk_section.assumptions)
        for risk in risk_register.risks:
            cost_detail = (
                risk.mitigation_cost.basis
                if risk.mitigation_cost is not None
                else risk.mitigation_cost_note
            )
            required_details = (
                risk.description,
                risk.local_reason,
                risk.early_warning_sign,
                risk.mitigation,
                cost_detail,
            )
            if not all(
                detail and detail.casefold() in existing_risk_text
                for detail in required_details
            ):
                fallback_statement = next(
                    (
                        statement for statement in fallback_risks
                        if risk.description.casefold() in statement.text.casefold()
                    ),
                    None,
                )
                if (
                    fallback_statement is not None
                    and fallback_statement.text.casefold() not in existing_risk_text
                ):
                    risk_statements.append(fallback_statement)
                    existing_risk_text += " " + fallback_statement.text.casefold()
        if len(risk_statements) != len(risk_section.assumptions):
            merged["risks"] = risk_section.model_copy(update={
                "assumptions": risk_statements,
            })

    if fallback_filled:
        logger.warning(
            "Report categories filled from fallback node=report filled=%s",
            ";".join(fallback_filled),
        )
    return StartupFeasibilityReport(
        withheld_claims=report.withheld_claims,
        **merged,
    )


def _dedupe_report_claims(
    report: StartupFeasibilityReport,
) -> StartupFeasibilityReport:
    claims: dict[str, dict[str, list[ReportStatement]]] = {}
    seen: dict[str, tuple[str, str, int]] = {}
    for section_name in REPORT_SECTIONS:
        section = getattr(report, section_name)
        claims[section_name] = {}
        for category in REPORT_CATEGORIES:
            retained: list[ReportStatement] = []
            claims[section_name][category] = retained
            for statement in getattr(section, category):
                key = " ".join(statement.text.casefold().split())
                if not key:
                    continue
                previous = seen.get(key)
                if previous is not None:
                    previous_section, previous_category, previous_index = previous
                    previous_claim = claims[previous_section][previous_category][
                        previous_index
                    ]
                    claims[previous_section][previous_category][previous_index] = (
                        previous_claim.model_copy(update={
                            "evidence_ids": list(dict.fromkeys([
                                *previous_claim.evidence_ids,
                                *statement.evidence_ids,
                            ])),
                            "basis": " | ".join(dict.fromkeys(
                                basis
                                for basis in (
                                    previous_claim.basis,
                                    statement.basis,
                                )
                                if basis
                            )) or None,
                        })
                    )
                    continue
                retained.append(statement)
                seen[key] = (section_name, category, len(retained) - 1)
    sections = {
        section_name: getattr(report, section_name).model_copy(update=values)
        for section_name, values in claims.items()
    }
    return StartupFeasibilityReport(
        decision_summary=report.decision_summary,
        withheld_claims=report.withheld_claims,
        **sections,
    )


async def report_node(
    state: GraphState,
    llm_call: LLMCall | None = None,
) -> dict[str, object]:
    node_status = dict(state.get("node_status", {}))
    node_reasons = dict(state.get("node_reasons", {}))
    issues = list(state.get("issues", []))
    current_issues = state.get("current_issues", [])
    limitations = [
        issue.message
        for issue in issues
        if issue.severity == "warning" or issue in current_issues
    ]
    limitations.extend(
        f"{name}: {reason}"
        for name, reason in node_reasons.items()
        if node_status.get(name) != "ok"
    )

    fallback = _fallback_report(state)
    feasibility_report = fallback
    degraded = llm_call is None
    withheld = False
    if llm_call is None:
        logger.warning(
            "Report using structured fallback node=report reason=no_llm_call"
        )
    if llm_call is not None:
        plan = state.get("plan")
        try:
            draft = await call_model(
                llm_call,
                FeasibilityReportDraft,
                REPORT_SYSTEM,
                prompt_user_text(
                    "Complete every section of the Startup Feasibility & Opportunity Report. "
                    "Be explicit about unknowns, source support, estimate bases, and next actions.",
                    upstream={
                        **build_prompt_context(state),
                        "reporting_status": {
                            "node_status": node_status,
                            "degraded_agents": [
                                node
                                for node, status in node_status.items()
                                if status != "ok"
                            ],
                            "warning_count": len([
                                issue for issue in issues
                                if issue.severity == "warning"
                            ]),
                        },
                    },
                    evidence=[
                        item for item in state.get("evidence", [])
                        if item.status == "ok"
                    ],
                    keywords=[
                        state.get("idea", ""),
                        plan.category if plan else "",
                        plan.geography if plan else "",
                        plan.target_customer if plan else "",
                    ],
                ),
            )
            expanded_draft = _expand_report_draft(draft)
            successful_ids = {
                item.id for item in state.get("evidence", [])
                if item.status == "ok"
            }
            feasibility_report, withheld = _clean_report(
                expanded_draft,
                state,
                successful_ids,
            )
            feasibility_report = _merge_fallback(
                feasibility_report,
                fallback,
                state,
            )
        except Exception as exc:
            reason = node_failure_reason("report", exc)
            node_reasons["report"] = reason
            limitations.append(
                f"Full report synthesis unavailable; structured agent outputs are shown instead ({reason})."
            )
            issues.append(
                Issue(
                    target_node="report",
                    severity="warning",
                    message="Full report synthesis failed; a structured fallback was assembled.",
                )
            )
            degraded = True

    if withheld:
        logger.warning(
            "Report withheld unsupported claims node=report "
            "reason=unsupported_or_uncited"
        )
        limitations.append(
            "Unsupported or uncited report claims were withheld; see open questions."
        )
        degraded = True
    if degraded and "report" not in node_reasons:
        node_reasons["report"] = (
            "Full narrative synthesis was unavailable; structured report sections were assembled."
        )
    feasibility_report = _dedupe_report_claims(feasibility_report)
    scorecard = state.get("scorecard")
    finance_model = state.get("finance_model", {})
    validation_required = (
        scorecard is None
        or scorecard.insufficient_data
        or (
            isinstance(finance_model, dict)
            and finance_model.get("scenario_status")
            in {"insufficient_data", "invalid_inputs"}
        )
    )
    feasibility_report = feasibility_report.model_copy(update={
        "decision_summary": _decision_summary(state, feasibility_report),
        "validation_required": validation_required,
        "validation_items": (
            _validation_items(state) if validation_required else []
        ),
    })
    node_status["report"] = "degraded" if degraded else "ok"
    report = Report(
        intake=state.get("intake"),
        plan=state.get("plan"),
        market=state.get("market"),
        competitors=state.get("competitors", []),
        competitor_comparison=state.get("competitor_comparison", ""),
        competitor_where_to_win=state.get("competitor_where_to_win", []),
        competitor_search_summary=state.get("competitor_search_summary", ""),
        competitor_searched_queries=state.get("competitor_searched_queries", []),
        product=state.get("product"),
        risk_register=state.get("risk_register"),
        risk_exposure=state.get("risk_exposure"),
        finance_inputs=state.get("finance_inputs"),
        finance_placeholders=state.get("finance_placeholders", {}),
        finance_placeholder_fields=state.get("finance_placeholder_fields", []),
        finance_model=state.get("finance_model", {}),
        cost_benchmarks=state.get("cost_benchmarks", []),
        customer_profile=state.get("customer_profile"),
        owner_decision=state.get("owner_decision", {}),
        llm_metrics=state.get("llm_metrics", {}),
        scorecard=state.get("scorecard"),
        investor_pitch=(
            state.get("pitch")
            if isinstance(state.get("pitch"), InvestorPitch)
            else None
        ),
        feasibility_report=feasibility_report,
        evidence=state.get("evidence", []),
        node_status=node_status,
        node_reasons=node_reasons,
        known_limitations=list(dict.fromkeys(limitations)),
        pipeline_warnings=list(dict.fromkeys(limitations)),
        issue_history=issues,
    )
    return {"report": report, "node_status": node_status}
