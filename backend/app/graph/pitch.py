import logging
import re
from decimal import Decimal, InvalidOperation
from decimal import ROUND_HALF_UP
from typing import Any, Literal

from app.core_logic.checks import evidence_supports_text
from app.core_logic.state import Issue
from app.graph.common import LLMCall, call_model, node_failure_reason

logger = logging.getLogger(__name__)
from app.graph.schemas import (
    InvestorPitchDraft,
    InvestorPitch,
    PitchSummary,
    ReportSection,
    ReportStatement,
)
from app.graph.state import GraphState
from app.graph.prompt_context import build_prompt_context
from app.llm_budget import prompt_user_text


SYSTEM = (
    "Build an investor-presentation narrative, not a feasibility-report summary. "
    "Complete all 16 named sections, but keep each claim concise and grounded only "
    "in supplied state. For each section, put claims in its statements list and "
    "classify them as verified_evidence, user_inputs, estimates, assumptions, or "
    "recommendations. Cite exact successful evidence_ids for sourced facts; preserve "
    "founder-provided statements and their basis; label estimates and assumptions "
    "with their basis. "
    "Do not invent traction, customers, revenue, team credentials, partnerships, "
    "funding amounts, financial projections, market sizes, or investment terms. "
    "Distinguish actual traction from proposed validation milestones. Put missing "
    "investor information in open_questions. Financial values must exactly match "
    "the deterministic finance model and be described as scenarios, not actual results. "
    "Name the finance cases Conservative, Base, and Optimistic. Use only the model's "
    "24-month ramped cash-flow payback; when it is null, say not reached and preserve "
    "the model's reason. Never substitute a flat/simple payback estimate. Do not leave "
    "placeholders such as TBD, TODO, or bracketed fill-in text in the pitch. "
    "Return sections as a JSON array, never as a JSON-encoded string. "
    "Write 3 to 5 concise, read-aloud sentences or bullets where the supplied facts "
    "support them. Do not prefix the narrative with internal labels such as "
    "'hypothesis', 'assumption', or 'not validated'; classifications, evidence, "
    "and assumption bases belong in the supporting appendix. Never pad a slide "
    "with invented or repetitive claims."
    "Each section's open_questions is a separate list of strings; do not use "
    "kind='open_questions' or place questions in statements."
)
_FORMATTED_NUMBER = re.compile(
    r"(?<![A-Za-z0-9])(?P<number>[-+]?\d[\d,]*(?:\.\d+)?)"
    r"\s*(?P<suffix>%|k|thousand|lakh|lakhs|lac|crore|crores|million|billion)?",
    re.IGNORECASE,
)
_NUMBER_SCALES = {
    "k": Decimal("1000"),
    "thousand": Decimal("1000"),
    "lakh": Decimal("100000"),
    "lakhs": Decimal("100000"),
    "lac": Decimal("100000"),
    "crore": Decimal("10000000"),
    "crores": Decimal("10000000"),
    "million": Decimal("1000000"),
    "billion": Decimal("1000000000"),
}
_LOSS_CONTEXT = re.compile(
    r"\b(?:loss|deficit|shortfall|negative|cash burn)\b",
    re.IGNORECASE,
)
_PERCENT_FIELD = re.compile(
    r"\b(?:margin|churn|rate|percent|percentage)\b",
    re.IGNORECASE,
)
_PLACEHOLDER_TEXT = re.compile(
    r"\b(?:tbd|todo|placeholder|insert here|replace this|to be completed)\b"
    r"|\[(?:company|founder|amount|date|market|customer|funding)[^]]*\]",
    re.IGNORECASE,
)


def _decimal(value: str) -> Decimal | None:
    try:
        return Decimal(value.replace(",", ""))
    except InvalidOperation:
        return None


def _formatted_number_values(text: str) -> set[Decimal]:
    found: set[Decimal] = set()
    for match in _FORMATTED_NUMBER.finditer(text):
        value = _decimal(match.group("number"))
        if value is None:
            continue
        suffix = (match.group("suffix") or "").casefold()
        if suffix == "%":
            value /= 100
        elif suffix in _NUMBER_SCALES:
            value *= _NUMBER_SCALES[suffix]
        found.add(value)
    return found


def _number_values(value: Any) -> set[Decimal]:
    found: set[Decimal] = set()
    if isinstance(value, bool) or value is None:
        return found
    if isinstance(value, (int, float, Decimal)):
        try:
            found.add(Decimal(str(value)))
        except InvalidOperation:
            pass
    elif isinstance(value, str):
        found.update(_formatted_number_values(value))
    elif isinstance(value, dict):
        for item in value.values():
            found.update(_number_values(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            found.update(_number_values(item))
    return found


def _pitch_number_tokens(
    pitch: PitchSummary | InvestorPitch,
) -> list[tuple[str, Decimal, int, str, str]]:
    tokens: list[tuple[str, Decimal, int, str, str]] = []
    narrative: list[tuple[str, str]] = []
    if isinstance(pitch, InvestorPitch):
        for section_name in PITCH_SECTIONS:
            section = getattr(pitch, section_name)
            for category in PITCH_CATEGORIES:
                narrative.extend(
                    (statement.text, f"{section_name}: {statement.text}")
                    for statement in getattr(section, category)
                )
            narrative.extend(
                (question, f"{section_name}: {question}")
                for question in section.open_questions
            )
        narrative.extend(
            (question, f"before_you_present: {question}")
            for question in pitch.before_you_present
        )
    else:
        narrative.extend(
            (getattr(pitch, name), getattr(pitch, name))
            for name in (
                "one_liner",
                "problem",
                "solution",
                "why_now",
                "market",
                "traction_plan",
                "ask_note",
            )
        )

    for field, context in narrative:
        for match in _FORMATTED_NUMBER.finditer(field):
            number = _decimal(match.group("number"))
            if number is None:
                continue
            suffix = (match.group("suffix") or "").casefold()
            precision = (
                len(match.group("number").partition(".")[2])
                if "." in match.group("number")
                else 0
            )
            tokens.append((match.group(), number, precision, suffix, context))
    return tokens


def _matches_supported_number(
    number: Decimal,
    precision: int,
    suffix: str,
    supported: set[Decimal],
    *,
    percentage_values: set[Decimal] | None = None,
    allow_absolute: bool = False,
) -> bool:
    scale = _NUMBER_SCALES.get(suffix, Decimal(1))
    if suffix == "%":
        candidates = (
            [value * 100 for value in supported]
            + list(percentage_values or set())
        )
    else:
        candidates = [value / scale for value in supported]
    if allow_absolute:
        candidates.extend(abs(value) / scale for value in supported)
    quantum = Decimal(1).scaleb(-precision)
    return any(
        candidate.quantize(quantum, rounding=ROUND_HALF_UP) == number
        for candidate in candidates
    )


def _unsupported_numbers(
    pitch: PitchSummary | InvestorPitch,
    state: GraphState,
) -> list[str]:
    supported: set[Decimal] = set()
    percentage_values: set[Decimal] = set()
    supported.update(_number_values(state.get("finance_model", {})))
    def collect_percentage_values(value: object) -> None:
        if isinstance(value, dict):
            for name, nested in value.items():
                field_name = re.sub(r"[_-]+", " ", str(name))
                if _PERCENT_FIELD.search(field_name):
                    percentage_values.update(_number_values(nested))
                elif isinstance(nested, (dict, list, tuple)):
                    collect_percentage_values(nested)
        elif isinstance(value, (list, tuple)):
            for nested in value:
                collect_percentage_values(nested)

    collect_percentage_values(state.get("finance_model", {}))
    finance_inputs = state.get("finance_inputs")
    if finance_inputs is not None:
        finance_values = finance_inputs.model_dump()
        supported.update(_number_values(finance_values))
        collect_percentage_values(finance_values)
    market = state.get("market")
    if market is not None:
        supported.update(_number_values(market.model_dump()))
    scorecard = state.get("scorecard")
    if scorecard is not None:
        supported.update(_number_values(scorecard.model_dump()))
    intake = state.get("intake")
    if intake is not None:
        supported.update(_number_values(intake.model_dump(exclude_none=True)))
    for benchmark in state.get("cost_benchmarks", []):
        benchmark_values = (
            benchmark.model_dump()
            if hasattr(benchmark, "model_dump")
            else benchmark
        )
        if isinstance(benchmark_values, dict):
            supported.update(_number_values({
                name: benchmark_values.get(name)
                for name in ("low", "base", "high")
            }))
    supported.update(_number_values(state.get("idea", "")))
    for evidence in state.get("evidence", []):
        if evidence.status == "ok":
            supported.update(_number_values(evidence.snippet))
            for match in _FORMATTED_NUMBER.finditer(evidence.snippet):
                number = _decimal(match.group("number"))
                suffix = (match.group("suffix") or "").casefold()
                if suffix == "%" and number is not None:
                    percentage_values.add(number)
    unsupported: list[str] = []
    for surface, value, precision, suffix, context in _pitch_number_tokens(pitch):
        if not _matches_supported_number(
            value,
            precision,
            suffix,
            supported,
            percentage_values=percentage_values,
            allow_absolute=bool(_LOSS_CONTEXT.search(context)),
        ):
            unsupported.append(surface)
    return unsupported


PITCH_SECTIONS = (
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
PITCH_CATEGORIES = (
    "user_inputs",
    "verified_evidence",
    "estimates",
    "assumptions",
    "recommendations",
)


def _expand_pitch_draft(draft: InvestorPitchDraft) -> InvestorPitch:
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
    return InvestorPitch(**sections)


def _is_pitch_placeholder(value: str | None) -> bool:
    return not value or bool(re.search(
        r"\b(?:not specified|not provided|not yet established|unavailable|unknown)\b",
        value,
        re.IGNORECASE,
    ))


def _fallback_pitch(state: GraphState) -> InvestorPitch:
    pitch = InvestorPitch()
    plan = state.get("plan")
    market = state.get("market")
    product = state.get("product")
    finance = state.get("finance_inputs")
    model = state.get("finance_model", {})
    intake = state.get("intake")
    currency = (
        finance.currency if finance is not None
        else plan.currency if plan is not None
        else "INR"
    )
    finance_unit = str(model.get("unit") or "unit")
    finance_unit_plural = (
        finance_unit
        if finance_unit.casefold().endswith("s")
        else f"{finance_unit}s"
    )
    evidence = [
        item for item in state.get("evidence", []) if item.status == "ok"
    ]
    successful_ids = {item.id for item in evidence}
    idea = state.get("idea", "")

    def add(
        section_name: str,
        category: str,
        text: str,
        *,
        basis: str | None = None,
        evidence_ids: list[str] | None = None,
    ) -> None:
        section = getattr(pitch, section_name)
        statement = ReportStatement(
            text=text,
            basis=basis,
            evidence_ids=evidence_ids or [],
        )
        setattr(pitch, section_name, section.model_copy(update={
            category: [*getattr(section, category), statement],
        }))

    def question(_section_name: str, text: str) -> None:
        pitch.before_you_present.append(text)

    def add_market_insights(section_name: str, field: str) -> None:
        if market is None:
            return
        for insight in getattr(market, field):
            ids = [
                evidence_id for evidence_id in insight.evidence_ids
                if evidence_id in successful_ids
            ]
            if ids:
                add(
                    section_name,
                    "verified_evidence",
                    insight.text,
                    evidence_ids=ids,
                )

    if idea:
        add(
            "venture_overview",
            "user_inputs",
            idea,
            basis=idea,
        )
        if plan is not None:
            add(
                "venture_overview",
                "user_inputs",
                f"The proposed launch geography is {plan.geography}.",
                basis=idea,
            )
    else:
        question("venture_overview", "Provide the venture name, stage, entity status, and launch location.")
    if not idea:
        add(
            "venture_overview",
            "recommendations",
            "The company name, launch stage, legal entity, and launch location remain to be confirmed.",
        )
    question(
        "venture_overview",
        "Provide the company name, current stage, legal entity status, and founder-approved launch location.",
    )

    if plan is not None:
        if _is_pitch_placeholder(plan.target_customer):
            add(
                "problem_and_customers",
                "recommendations",
                "The founder has not yet provided an initial target-customer segment.",
            )
        else:
            add(
                "problem_and_customers",
                "assumptions",
                f"The initial target customer is {plan.target_customer}.",
                basis="Planner interpretation of the idea; not primary customer validation.",
            )
    else:
        add(
            "problem_and_customers",
            "recommendations",
            "The target buyer and the problem they need solved are not yet specified.",
        )
    add_market_insights("problem_and_customers", "pain_points")
    question(
        "problem_and_customers",
        "Provide direct customer discovery evidence, including buyer role, current workaround, and urgency.",
    )
    add(
        "problem_and_customers",
        "recommendations",
        "Customer interviews should establish problem frequency, current workarounds, purchase authority, and urgency.",
    )

    if product is not None:
        if _is_pitch_placeholder(product.positioning):
            add(
                "solution_and_value",
                "recommendations",
                "The founder has not yet defined the product's differentiation or customer value proposition.",
            )
        else:
            add(
                "solution_and_value",
                "assumptions",
                f"The proposed value is {product.positioning}",
                basis="Product-positioning hypothesis; customer preference has not been validated.",
            )
        if _is_pitch_placeholder(product.ideal_customer):
            add(
                "product_or_service",
                "recommendations",
                "The founder has not yet identified the initial customer segment for the offer.",
            )
        else:
            add(
                "product_or_service",
                "assumptions",
                f"The initial offer is designed for {product.ideal_customer}.",
                basis="Product-agent hypothesis; confirm with prospective buyers.",
            )
        for feature in product.mvp_features.must_have[:5]:
            add(
                "product_or_service",
                "assumptions",
                feature,
                basis="Proposed MVP capability; not yet tested with customers.",
            )
    else:
        question("solution_and_value", "Describe the proposed solution and its customer value.")
        question("product_or_service", "Describe the product or service and how customers use it.")
    question(
        "solution_and_value",
        "Validate that the proposed solution is meaningfully better than current alternatives.",
    )
    if product is None:
        add(
            "solution_and_value",
            "recommendations",
            "The solution and the customer value it is expected to deliver still need to be defined.",
        )
        add(
            "product_or_service",
            "recommendations",
            "The product or service workflow and its first usable release still need to be specified.",
        )

    add_market_insights("market_opportunity", "demand_signals")
    if market is not None and market.market_size_estimate is not None:
        claim = market.market_size_estimate
        category = "verified_evidence" if claim.tag == "evidence" else "assumptions"
        add(
            "market_opportunity",
            category,
            f"The current market estimate is {claim.currency or ''} {claim.value:g} {claim.unit or ''}.".strip(),
            basis=claim.basis or "Market estimate supplied without a transparent sizing method.",
            evidence_ids=(
                [claim.evidence_id]
                if category == "verified_evidence" and claim.evidence_id
                else []
            ),
        )
        if market.market_size_methodology:
            add(
                "market_opportunity",
                category,
                f"Scope/method: {market.market_size_methodology}",
                basis=(
                    None if category == "verified_evidence"
                    else "Market-sizing methodology is unverified."
                ),
                evidence_ids=(
                    [claim.evidence_id]
                    if category == "verified_evidence" and claim.evidence_id
                    else []
                ),
            )
    question(
        "market_opportunity",
        "Add a launch-geography-specific TAM/SAM/SOM method using sourced market inputs; do not rely on an unsupported top-down number.",
    )
    if market is None or market.market_size_estimate is None:
        add(
            "market_opportunity",
            "recommendations",
            "A launch-area market size is not established; build it from reachable buyers, purchase frequency, and price.",
        )

    if plan is not None:
        add(
            "business_model",
            "assumptions",
            f"The proposed revenue model is {plan.revenue_model}, measured per {plan.revenue_unit}.",
            basis="Planner classification from the short idea; confirm the actual payer and payment cadence.",
        )
        for stream in plan.revenue_streams[:4]:
            add(
                "business_model",
                "assumptions",
                stream,
                basis="Potential revenue stream from planning; not customer-validated.",
            )
    if product is not None:
        price = product.pricing_hypothesis
        basis = price.amount.basis or ""
        price_is_unvalidated_zero = (
            price.amount.value == 0
            and (
                not basis.strip()
                or re.search(
                    r"\b(?:placeholder|not supplied|not validated|unavailable|missing)\b",
                    basis,
                    re.IGNORECASE,
                )
            )
        )
        if price_is_unvalidated_zero:
            question(
                "business_model",
                "No validated price is available; confirm the payer, price, payment cadence, and willingness to pay.",
            )
        else:
            add(
                "business_model",
                "assumptions" if price.amount.tag == "assumption" else (
                    "user_inputs" if price.amount.tag in {"user_input", "founder_input"} else "verified_evidence"
                ),
                f"The proposed price is {price.currency} {price.amount.value:g} {price.unit}.",
                basis=price.amount.basis,
                evidence_ids=(
                    [price.amount.evidence_id]
                    if price.amount.tag == "evidence" and price.amount.evidence_id
                    else []
                ),
            )
    question(
        "business_model",
        "Confirm payer, pricing, packaging, recurring versus one-time revenue, and validated willingness to pay.",
    )
    if plan is None:
        add(
            "business_model",
            "recommendations",
            "The paying customer, revenue unit, and payment cadence need to be confirmed.",
        )

    for competitor in state.get("competitors", []):
        ids = [
            item_id for item_id in competitor.evidence_ids if item_id in successful_ids
        ]
        if ids:
            add(
                "competition_and_differentiation",
                "verified_evidence",
                competitor.name,
                evidence_ids=ids,
                basis="Evidence supports the competitor's presence, not unverified product attributes.",
            )
            if competitor.gap and evidence_supports_text(
                competitor.gap,
                evidence,
                ids,
            ):
                add(
                    "competition_and_differentiation",
                    "verified_evidence",
                    f"Observed product gap: {competitor.gap}",
                    evidence_ids=ids,
                )
    question(
        "competition_and_differentiation",
        "Compare feature, pricing, distribution, and customer proof against the strongest direct alternatives.",
    )
    if not any(
        item_id in successful_ids
        for competitor in state.get("competitors", [])
        for item_id in competitor.evidence_ids
    ):
        search_summary = state.get("competitor_search_summary", "").strip()
        if re.search(r"\buncategorized\b", search_summary, re.IGNORECASE):
            search_summary = (
                "The planner did not classify the business, so category-based "
                "search terms could not be used as competitor evidence."
            )
        add(
            "competition_and_differentiation",
            "recommendations",
            (
                f"No relevant named competitor passed the evidence checks. {search_summary}"
                if search_summary
                else "No relevant named competitor passed the evidence checks; this does not mean the venture has no competition."
            ),
        )

    strategy = product.marketing_strategy if product is not None else None
    if strategy is not None:
        for segment in strategy.target_segments[:3]:
            if _is_pitch_placeholder(segment):
                continue
            add(
                "go_to_market",
                "assumptions",
                f"The initial launch will focus on {segment}.",
                basis="Product-agent segment selection; reachability and demand need customer validation.",
            )
        if strategy.positioning and not _is_pitch_placeholder(strategy.positioning):
            add(
                "go_to_market",
                "assumptions",
                strategy.positioning,
                basis="Proposed positioning; test it with target buyers.",
            )
        for channel in strategy.channels[:3]:
            add(
                "go_to_market",
                "recommendations",
                f"{channel.name}: {channel.activity} Measure success by {channel.success_measure}.",
            )
        for phase in strategy.launch_plan_90_days:
            period = phase.period.replace("_", " ").title()
            actions = "; ".join(phase.activities[:3])
            add(
                "go_to_market",
                "recommendations",
                f"{period}: {phase.objective}"
                + (f" Activities: {actions}." if actions else ""),
            )
        budget = strategy.monthly_budget
        if budget.amount is not None:
            budget_category = (
                "user_inputs" if budget.label == "founder_input"
                else "verified_evidence" if budget.label == "sourced"
                else "estimates"
            )
            add(
                "go_to_market",
                budget_category,
                f"Monthly marketing budget: {budget.currency or currency} {budget.amount:g}.",
                basis=budget.basis,
                evidence_ids=budget.evidence_ids,
            )
        if strategy.expected_acquisition_cost is not None:
            claim = strategy.expected_acquisition_cost
            category = (
                "user_inputs" if claim.tag in {"user_input", "founder_input"}
                else "verified_evidence" if claim.tag == "evidence"
                else "assumptions"
            )
            add(
                "go_to_market",
                category,
                f"Expected acquisition cost: {claim.currency or currency} "
                f"{claim.value:g} {claim.unit or ''}.",
                basis=claim.basis,
                evidence_ids=(
                    [claim.evidence_id]
                    if claim.tag == "evidence" and claim.evidence_id
                    else []
                ),
            )
        for action in strategy.retention_plan[:3]:
            add("go_to_market", "recommendations", action)
        for kpi in strategy.kpis[:4]:
            add("go_to_market", "recommendations", f"Track {kpi}.")
    if strategy is None or not strategy.channels:
        add(
            "go_to_market",
            "recommendations",
            "Test one reachable acquisition channel and measure paid conversion and repeat use before scaling spend.",
        )
    question(
        "go_to_market",
        "Provide channel-level acquisition costs, conversion evidence, and launch geography.",
    )

    if intake is not None and intake.traction:
        add(
            "traction_and_validation",
            "user_inputs",
            f"Founder-reported traction: {intake.traction}",
            basis=f"Founder intake traction: {intake.traction}",
        )
    else:
        add(
            "traction_and_validation",
            "recommendations",
            "No customer, revenue, signed-pilot, or retention evidence was supplied for this analysis.",
        )
    question(
        "traction_and_validation",
        "Provide dated customer evidence and separate achieved traction from proposed validation milestones.",
    )

    add(
        "traction_and_validation",
        "recommendations",
        "The next validation milestone is to secure a paid pilot and record conversion, repeat use, and retention.",
    )
    finance_input_labels = {
        "price": "Price",
        "price_per_unit": "Price per unit",
        "expected_customers": "Monthly active paying customers",
        "monthly_units": "Monthly sales volume",
        "monthly_orders": "Monthly orders",
        "cac": "Customer acquisition cost",
        "monthly_churn": "Monthly customer churn",
        "gross_margin": "Gross margin",
        "variable_cost_per_unit": "Variable cost per unit",
        "variable_cost_per_order": "Variable cost per order",
        "fixed_monthly_costs": "Fixed operating costs per month",
        "operating_days_per_month": "Operating days per month",
        "build_months": "Estimated build duration",
        "initial_investment": "Initial investment input",
        "funds_available": "Capital available before initial investment",
    }
    if finance is not None:
        for name, value in finance.model_dump().items():
            if not isinstance(value, dict) or "value" not in value:
                continue
            claim = value
            raw_value = claim["value"]
            if name in {
                "price", "price_per_unit", "cac", "variable_cost_per_unit",
                "fixed_monthly_costs", "initial_investment", "funds_available",
            }:
                display = f"{currency} {raw_value:g}"
            elif name in {"gross_margin", "monthly_churn"}:
                display = f"{raw_value * 100:g}%"
            else:
                display = f"{raw_value:g}"
            tag = claim.get("tag")
            category = (
                "user_inputs" if tag in {"user_input", "founder_input"}
                else "verified_evidence" if tag == "evidence"
                else "assumptions"
            )
            add(
                "financials_and_assumptions",
                category,
                f"{finance_input_labels.get(name, name.replace('_', ' '))}: {display}.",
                basis=claim.get("basis"),
                evidence_ids=(
                    [claim["evidence_id"]]
                    if tag == "evidence" and claim.get("evidence_id")
                    else []
                ),
            )
    metric_labels = {
        "monthly_revenue": ("Modeled monthly revenue", f"{currency} / month"),
        "monthly_variable_costs": ("Modeled monthly variable costs", f"{currency} / month"),
        "monthly_gross_profit": ("Modeled gross profit", f"{currency} / month"),
        "monthly_acquisition_spend": (
            "Modeled replacement acquisition spend",
            f"{currency} / month",
        ),
        "operating_profit_loss": ("Modeled operating profit / loss", f"{currency} / month"),
        "contribution_margin_per_unit": (
            f"Contribution per {model.get('unit', 'unit')}",
            f"{currency} / {model.get('unit', 'unit')}",
        ),
        "contribution_margin_percent": ("Contribution margin", "%"),
        "gross_margin": ("Gross margin", "%"),
        "break_even_customers": ("Break-even active customers", "customers / month"),
        "break_even_monthly_units": (
            f"Break-even monthly {finance_unit_plural}",
            f"{finance_unit_plural} / month",
        ),
        "break_even_units_per_operating_day": (
            f"Break-even {finance_unit_plural} per operating day",
            f"{finance_unit_plural} / day",
        ),
        "monthly_cash_burn": ("Modeled monthly cash burn", f"{currency} / month"),
        "capital_after_initial_investment": ("Capital after initial investment", currency),
        "capital_shortfall": ("Initial investment shortfall", currency),
        "runway_months": ("Modeled cash runway", "months"),
        "ltv_cac": ("LTV:CAC scenario", "ratio"),
    }
    scenario_model_ready = model.get("scenario_status") == "ready"
    if model.get("status") in {"ready", "underfunded"} and not scenario_model_ready:
        for name, (label, unit) in metric_labels.items():
            value = model.get(name)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            if name == "gross_margin":
                value *= 100
            add(
                "financials_and_assumptions",
                "estimates",
                f"{label}: {value:g} {unit}.",
                basis="Deterministic calculation from the shared model; scenario only, not actual results or a growth forecast.",
            )
    else:
        missing = model.get("missing_inputs", [])
        add(
            "financials_and_assumptions",
            "recommendations",
            "Financial planning inputs remain unconfirmed. Missing: "
            + (
                ", ".join(str(item).replace("_", " ") for item in missing)
                if isinstance(missing, list) and missing
                else "a supported model and required input assumptions"
            )
            + ".",
        )
    question(
        "financials_and_assumptions",
        "Validate the scenario with quotes and observed customer volume; taxes, working capital, and financing terms may be outside the model.",
    )
    scenarios = model.get("scenarios", {})
    if isinstance(scenarios, dict):
        for scenario_name in ("conservative", "base", "optimistic"):
            scenario = scenarios.get(scenario_name)
            if not isinstance(scenario, dict):
                continue
            investment = scenario.get("startup_investment", {})
            investment_value = (
                investment.get("total_investment_required")
                if isinstance(investment, dict)
                else None
            )
            details: list[str] = []
            volume = scenario.get("monthly_volume")
            price = scenario.get("selling_price")
            variable_cost = scenario.get("variable_cost_per_unit")
            fixed_costs = scenario.get("monthly_fixed_costs")
            revenue = scenario.get("monthly_revenue")
            variable_total = scenario.get("monthly_variable_costs")
            operating_profit = scenario.get("monthly_profit")
            if isinstance(volume, (int, float)):
                details.append(
                    f"volume {volume:g} {finance_unit_plural}/month; "
                    "profit and payback depend on reaching this modeled volume"
                )
            if isinstance(price, (int, float)):
                details.append(f"price {currency} {price:,.2f} per {finance_unit}")
            if isinstance(variable_cost, (int, float)):
                details.append(
                    f"variable cost {currency} {variable_cost:,.2f} per {finance_unit}"
                )
            if isinstance(revenue, (int, float)):
                details.append(f"revenue {currency} {revenue:,.2f}/month")
            if isinstance(variable_total, (int, float)):
                details.append(
                    f"total variable costs {currency} {variable_total:,.2f}/month"
                )
            if isinstance(fixed_costs, (int, float)):
                details.append(f"fixed costs {currency} {fixed_costs:,.2f}/month")
            if isinstance(operating_profit, (int, float)):
                details.append(
                    f"operating profit/loss {currency} {operating_profit:,.2f}/month"
                )
            if isinstance(investment_value, (int, float)):
                details.append(f"startup investment {currency} {investment_value:,.2f}")
            for key, label in (
                ("break_even_monthly_units", f"break-even {finance_unit_plural}/month"),
                ("break_even_units_per_day", f"break-even {finance_unit_plural}/operating day"),
            ):
                value = scenario.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    details.append(f"{label} {value:g}")
            ramp = scenario.get("cash_flow_24m")
            if isinstance(ramp, list) and ramp and isinstance(ramp[0], dict):
                factor = ramp[0].get("ramp_factor")
                if isinstance(factor, (int, float)) and not isinstance(factor, bool):
                    details.append(f"month-one ramp factor {factor:g}")
            payback = scenario.get("payback_months_ramped")
            if isinstance(payback, (int, float)) and not isinstance(payback, bool):
                details.append(f"ramped payback {payback:g} months")
            else:
                details.append(
                    "payback not reached: "
                    + str(scenario.get("payback_reason") or "reason not supplied").rstrip(".")
                )
            acq_cost = scenario.get("expected_acquisition_cost_per_new_customer")
            if isinstance(acq_cost, (int, float)) and not isinstance(acq_cost, bool):
                details.append(
                    f"expected acquisition cost {currency} {acq_cost:,.2f} per new customer"
                )
            else:
                details.append(
                    "expected acquisition cost not estimated: "
                    + str(
                        scenario.get("acquisition_cost_basis")
                        or "no separate CAC benchmark was supplied"
                    )
                )
            add(
                "financials_and_assumptions",
                "estimates",
                f"{scenario_name.title()} scenario: " + "; ".join(details) + ".",
                basis=(
                    "Deterministic shared finance scenario with a 24-month ramped "
                    "cash-flow payback method; modeled estimates, not actual results "
                    "or a founder-approved funding ask."
                ),
            )

            if scenario_name == "base":
                cost_evidence_ids: list[str] = []
                cost_lines: list[str] = []
                groups = (
                    ("Startup cost", investment.get("items", [])),
                    ("Monthly fixed cost", scenario.get("fixed_cost_items", [])),
                    ("Per-unit variable cost", scenario.get("variable_cost_items", [])),
                )
                for prefix, items in groups:
                    if not isinstance(items, list):
                        continue
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        label = str(item.get("item") or item.get("category") or prefix)
                        amount = item.get("amount")
                        if not isinstance(amount, (int, float)) or isinstance(amount, bool):
                            continue
                        evidence_id = item.get("evidence_id")
                        if item.get("label") == "sourced" and isinstance(evidence_id, str):
                            cost_evidence_ids.append(evidence_id)
                            provenance = "sourced; see cited source"
                        else:
                            provenance = (
                                "estimate: "
                                + str(item.get("basis") or "basis not supplied")
                            )
                        cost_lines.append(
                            f"{prefix} {label}: {currency} {amount:g} "
                            f"({provenance})"
                        )
                if cost_lines:
                    add(
                        "financials_and_assumptions",
                        "assumptions",
                        "Base-scenario itemized costs: " + "; ".join(cost_lines) + ".",
                        basis=(
                            "Sourced items link to their research evidence; estimates "
                            "retain their stated basis."
                        ),
                        evidence_ids=list(dict.fromkeys(cost_evidence_ids)),
                    )

    if product is not None:
        for phase in product.roadmap:
            add(
                "funding_milestones",
                "estimates",
                f"{phase.name}: {phase.outcome} ({phase.months.value:g} months).",
                basis=phase.months.basis or "Product-agent estimate; confirm owners, cost, and dependencies.",
                evidence_ids=(
                    [phase.months.evidence_id]
                    if phase.months.tag == "evidence" and phase.months.evidence_id
                    else []
                ),
            )
    funding_ask = intake.funding_ask if intake is not None else None
    scenarios = model.get("scenarios", {})
    base_scenario = scenarios.get("base", {}) if isinstance(scenarios, dict) else {}
    base_investment = (
        base_scenario.get("startup_investment", {})
        if isinstance(base_scenario, dict)
        else {}
    )
    if funding_ask is not None:
        add(
            "funding_requirement_and_use",
            "user_inputs",
            f"Founder-requested funding amount: {currency} {funding_ask:g}.",
            basis=f"Founder intake funding_ask: {funding_ask:g}",
        )
    else:
        estimated_ask = (
            base_investment.get("total_investment_required")
            if isinstance(base_investment, dict)
            else None
        )
        if isinstance(estimated_ask, (int, float)) and not isinstance(
            estimated_ask, bool
        ):
            add(
                "funding_requirement_and_use",
                "estimates",
                f"Estimated capital required (base case): {currency} {estimated_ask:g}; "
                "not yet approved by the founder.",
                basis=(
                    str(base_investment.get("formula", ""))
                    or "Deterministic base-case startup-investment calculation."
                ),
            )
        else:
            add(
                "funding_requirement_and_use",
                "recommendations",
                "A defensible capital requirement cannot be estimated from the available cost inputs.",
            )
            question(
                "funding_requirement_and_use",
                "Provide a founder-approved funding ask or validate the missing cost inputs before setting one.",
            )
    if intake is not None and intake.budget is not None:
        add(
            "funding_requirement_and_use",
            "user_inputs",
            f"Founder-provided launch budget ceiling: {currency} {intake.budget:g}; "
            "this is not the same as available cash.",
            basis=f"Founder intake budget: {currency} {intake.budget:g}",
        )
    if intake is not None and intake.funds_available is not None:
        add(
            "funding_requirement_and_use",
            "user_inputs",
            f"Founder-provided cash/capital available before launch: "
            f"{currency} {intake.funds_available:g}.",
            basis=(
                f"Founder intake funds_available: {currency} "
                f"{intake.funds_available:g}"
            ),
        )
    if isinstance(base_investment, dict):
        use_items = [
            item.get("item") or item.get("category")
            for item in base_investment.get("items", [])
            if isinstance(item, dict)
            and (item.get("item") or item.get("category"))
        ]
        working_capital = base_investment.get("working_capital_6m")
        if use_items or isinstance(working_capital, (int, float)):
            uses = [str(item) for item in use_items[:4]]
            if isinstance(working_capital, (int, float)):
                uses.append(f"six months of working capital ({currency} {working_capital:g})")
            add(
                "funding_requirement_and_use",
                "estimates",
                "The modeled use of funds covers " + ", ".join(uses) + ".",
                basis="Allocated from the base-case finance scenario; confirm with supplier and operating quotes.",
            )
    question(
        "funding_requirement_and_use",
        "Confirm the funding instrument, target runway, and allocation with the founder; the modeled capital requirement is not an approved ask.",
    )
    question(
        "funding_milestones",
        "Define measurable milestones and costs that a specific funding amount would enable.",
    )
    if intake is not None and intake.founder_background:
        add(
            "team_and_capability",
            "user_inputs",
            f"Founder-reported experience: {intake.founder_background}",
            basis=f"Founder intake founder_background: {intake.founder_background}",
        )
    else:
        add(
            "team_and_capability",
            "recommendations",
            "Founder experience, operating roles, and capability gaps have not been provided.",
        )
        question(
            "team_and_capability",
            "Provide founder names, relevant experience, operating responsibilities, and capability gaps.",
        )

    risk_register = state.get("risk_register")
    if risk_register is not None and risk_register.risks:
        top_risks = sorted(
            risk_register.risks,
            key=lambda risk: risk.likelihood * risk.impact,
            reverse=True,
        )[:3]
        for risk in top_risks:
            add(
                "risks",
                "assumptions",
                f"{risk.description} Mitigation: {risk.mitigation}",
                basis=(
                    risk.rating_basis
                    or "Risk screening assessment; likelihood and impact are not observed probabilities."
                ),
                evidence_ids=[
                    item_id for item_id in risk.evidence_ids
                    if item_id in successful_ids
                ],
            )
    else:
        add(
            "risks",
            "recommendations",
            "Operational, customer, market, and regulatory risks require local review before investment.",
        )
        question(
            "risks",
            "Review location-specific risks, customer safeguards, permits, and mitigation costs with local evidence.",
        )

    add(
        "investment_proposition",
        "recommendations",
        "The investment case depends on verified customer demand, a defensible launch-market estimate, validated unit economics, and a founder-approved funding plan.",
    )
    question(
        "investment_proposition",
        "Set investor terms only after the founder validates the funding ask, evidence, and milestones.",
    )
    add(
        "closing_statement",
        "recommendations",
        "Use this draft to guide diligence and validation; it is not an investment offer or a claim of investor readiness.",
    )
    question(
        "closing_statement",
        "Add a founder-approved funding ask and evidence-backed milestones before presenting this to investors.",
    )
    pitch.before_you_present = list(dict.fromkeys(pitch.before_you_present))
    pitch.readiness = _pitch_readiness(pitch, bool(idea))
    return pitch


def _pitch_readiness(
    pitch: InvestorPitch,
    has_idea: bool,
) -> Literal["incomplete", "draft_for_review"]:
    populated_sections = sum(
        any(
            getattr(getattr(pitch, name), category)
            for category in PITCH_CATEGORIES
        )
        for name in PITCH_SECTIONS
    )
    if has_idea and populated_sections >= 12:
        return "draft_for_review"
    return "incomplete"


def _statement_has_unsupported_number(
    section_name: str,
    statement: ReportStatement,
    state: GraphState,
) -> bool:
    probe = InvestorPitch(**{
        section_name: ReportSection(
            assumptions=[statement],
        ),
    })
    return bool(_unsupported_numbers(probe, state))


def _founder_intake_basis_matches(
    statement: ReportStatement,
    intake: object,
) -> bool:
    if intake is None or not statement.basis:
        return False
    match = re.match(
        r"^\s*founder\s+intake\s+([a-z_]+)\s*:\s*(.+?)\s*$",
        statement.basis,
        re.IGNORECASE,
    )
    if match:
        field_name = match.group(1).casefold()
        raw_value = match.group(2)
        if hasattr(intake, field_name):
            actual = getattr(intake, field_name)
            if actual is not None:
                if isinstance(actual, (int, float)) and not isinstance(actual, bool):
                    basis_nums = _formatted_number_values(raw_value)
                    text_nums = _formatted_number_values(statement.text)
                    expected = Decimal(str(actual))
                    basis_ok = any(
                        abs(num - expected) <= Decimal("0.01")
                        for num in basis_nums
                    )
                    text_ok = (
                        not text_nums
                        or any(
                            abs(num - expected) <= Decimal("0.01")
                            for num in text_nums
                        )
                    )
                    if basis_ok and text_ok:
                        return True
                elif " ".join(raw_value.casefold().split()) in " ".join(
                    str(actual).casefold().split()
                ):
                    return True

    numeric_aliases = {
        "budget": r"\b(?:budget|spending limit|spending ceiling)\b",
        "funds_available": (
            r"\b(?:funds available|available (?:cash|capital|funds)|cash in hand)\b"
        ),
        "funding_ask": r"\b(?:funding ask|funding amount|amount sought)\b",
        "expected_price": r"\b(?:expected price|product price|sale price)\b",
    }
    normalized_basis = " ".join(statement.basis.casefold().split())
    statement_numbers = _formatted_number_values(statement.text)
    basis_numbers = _formatted_number_values(statement.basis)
    for field_name, alias in numeric_aliases.items():
        if not re.search(alias, normalized_basis):
            continue
        actual = getattr(intake, field_name, None)
        if actual is None or isinstance(actual, bool) or not isinstance(
            actual,
            (int, float),
        ):
            continue
        expected = Decimal(str(actual))
        basis_matches = any(
            abs(value - expected) <= Decimal("0.01")
            for value in basis_numbers
        )
        text_matches = (
            not statement_numbers
            or any(
                abs(value - expected) <= Decimal("0.01")
                for value in statement_numbers
            )
        )
        if basis_matches and text_matches:
            return True

    textual_aliases = {
        "city": r"\bcity\b",
        "area": r"\b(?:area|locality|neighbourhood|neighborhood)\b",
        "target_customer": r"\btarget customer\b",
        "founder_background": r"\b(?:founder background|founder experience)\b",
        "traction": r"\btraction\b",
    }
    normalized_text = " ".join(statement.text.casefold().split())
    for field_name, alias in textual_aliases.items():
        actual = getattr(intake, field_name, None)
        if (
            actual
            and re.search(alias, normalized_basis)
            and " ".join(str(actual).casefold().split()) in normalized_text
        ):
            return True
    return False


def _clean_investor_pitch(
    draft: InvestorPitch,
    state: GraphState,
    successful_ids: set[str],
) -> tuple[InvestorPitch, bool]:
    cleaned: dict[str, object] = {}
    before_you_present = list(draft.before_you_present)
    withheld = False
    withheld_claims: list[dict[str, str]] = []
    idea = state.get("idea", "").casefold()
    evidence = [
        item for item in state.get("evidence", []) if item.status == "ok"
    ]

    def log_withheld(
        section_name: str,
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
            "Pitch statement withheld section=%s kind=%s reason=%s "
            "evidence_ids=%s basis=%r text=%r",
            section_name,
            category,
            reason,
            statement.evidence_ids,
            statement.basis,
            statement.text[:500],
        )

    for section_name in PITCH_SECTIONS:
        section: ReportSection = getattr(draft, section_name)
        open_questions = list(section.open_questions[:6])
        values: dict[str, object] = {}
        for category in PITCH_CATEGORIES:
            kept: list[ReportStatement] = []
            for statement in getattr(section, category)[:5]:
                if _PLACEHOLDER_TEXT.search(statement.text):
                    withheld = True
                    log_withheld(
                        section_name,
                        category,
                        statement,
                        "unfilled presentation placeholder",
                    )
                    open_questions.append(
                        "Replace the unfilled pitch template text with founder-approved details before presenting."
                    )
                    continue
                basis = statement.basis
                if basis:
                    basis = re.sub(
                        r"\bplaceholder\s+only\b",
                        "Not validated",
                        basis,
                        flags=re.IGNORECASE,
                    )
                    basis = re.sub(
                        r"\bplaceholder\b",
                        "unverified estimate",
                        basis,
                        flags=re.IGNORECASE,
                    )
                ids = list(dict.fromkeys(
                    evidence_id for evidence_id in statement.evidence_ids
                    if evidence_id in successful_ids
                ))
                if category == "verified_evidence" and (
                    not ids
                    or not evidence_supports_text(statement.text, evidence, ids)
                ):
                    withheld = True
                    log_withheld(
                        section_name,
                        category,
                        statement,
                        (
                            "no valid successful-source citation"
                            if not ids
                            else "cited source does not support claim wording"
                        ),
                    )
                    open_questions.append(
                        "A pitch claim was omitted because its cited source did not support the wording."
                    )
                    continue
                if category == "user_inputs":
                    normalized_basis = (
                        " ".join(statement.basis.casefold().split())
                        if statement.basis
                        else ""
                    )
                    intake = state.get("intake")
                    intake_strings = (
                        [
                            str(value).casefold()
                            for value in intake.model_dump(exclude_none=True).values()
                            if isinstance(value, str)
                        ]
                        if intake is not None
                        else []
                    )
                    basis_matches = bool(
                        normalized_basis
                        and (
                            normalized_basis in " ".join(idea.split())
                            or _founder_intake_basis_matches(statement, intake)
                            or any(
                                normalized_basis in " ".join(text.split())
                                for text in intake_strings
                            )
                        )
                    )
                    if not basis_matches:
                        withheld = True
                        log_withheld(
                            section_name,
                            category,
                            statement,
                            "founder-input basis does not match supplied idea or intake",
                        )
                        open_questions.append(
                            "A founder input was omitted because its source text did not match the supplied idea."
                        )
                        continue
                if category in {"estimates", "assumptions"} and not (
                    statement.basis and statement.basis.strip()
                ):
                    withheld = True
                    log_withheld(
                        section_name,
                        category,
                        statement,
                        f"{category[:-1]} has no stated basis",
                    )
                    open_questions.append(
                        f"A pitch {category[:-1]} was omitted because its basis was not stated."
                    )
                    continue
                if _statement_has_unsupported_number(section_name, statement, state):
                    unsupported_values = _unsupported_numbers(
                        InvestorPitch(**{
                            section_name: ReportSection(
                                assumptions=[statement],
                            ),
                        }),
                        state,
                    )
                    withheld = True
                    log_withheld(
                        section_name,
                        category,
                        statement,
                        "unsupported numeric values: "
                        + ", ".join(unsupported_values),
                    )
                    open_questions.append(
                        "A pitch number was withheld because it was not present in the supplied idea, model, or successful evidence."
                    )
                    continue
                kept.append(statement.model_copy(update={
                    "evidence_ids": ids,
                    "basis": basis,
                }))
            values[category] = kept
        valid_questions = []
        for question in open_questions:
            if not isinstance(question, str) or not question.strip():
                continue
            if _PLACEHOLDER_TEXT.search(question):
                withheld_claims.append({
                    "section": section_name,
                    "kind": "open_questions",
                    "reason": "unfilled presentation placeholder",
                    "text": question[:500],
                })
                logger.warning(
                    "Pitch open question withheld section=%s "
                    "reason=unfilled_presentation_placeholder text=%r",
                    section_name,
                    question[:500],
                )
                withheld = True
                continue
            if _statement_has_unsupported_number(
                section_name,
                ReportStatement(text=question),
                state,
            ):
                unsupported_values = _unsupported_numbers(
                    InvestorPitch(**{
                        section_name: ReportSection(
                            assumptions=[ReportStatement(text=question)],
                        ),
                    }),
                    state,
                )
                withheld_claims.append({
                    "section": section_name,
                    "kind": "open_questions",
                    "reason": "unsupported numeric detail: " + ", ".join(unsupported_values),
                    "text": question[:500],
                })
                logger.warning(
                    "Pitch open question withheld section=%s "
                    "reason=unsupported_numeric_detail values=%s text=%r",
                    section_name,
                    ", ".join(unsupported_values),
                    question[:500],
                )
                withheld = True
                continue
            valid_questions.append(question)
        before_you_present.extend(valid_questions)
        values["open_questions"] = []
        cleaned[section_name] = section.model_copy(update=values)
    valid_checklist: list[str] = []
    for question in before_you_present:
        if not isinstance(question, str) or not question.strip():
            continue
        if _PLACEHOLDER_TEXT.search(question):
            withheld_claims.append({
                "section": "before_you_present",
                "kind": "open_questions",
                "reason": "unfilled presentation placeholder",
                "text": question[:500],
            })
            logger.warning(
                "Pitch checklist item withheld "
                "reason=unfilled_presentation_placeholder text=%r",
                question[:500],
            )
            withheld = True
            continue
        statement = ReportStatement(text=question)
        unsupported_values = _unsupported_numbers(
            InvestorPitch(venture_overview=ReportSection(
                assumptions=[statement],
            )),
            state,
        )
        if unsupported_values:
            withheld_claims.append({
                "section": "before_you_present",
                "kind": "open_questions",
                "reason": "unsupported numeric detail: " + ", ".join(unsupported_values),
                "text": question[:500],
            })
            logger.warning(
                "Pitch checklist item withheld reason=unsupported_numeric_detail "
                "values=%s text=%r",
                ", ".join(unsupported_values),
                question[:500],
            )
            withheld = True
            continue
        valid_checklist.append(question)
    return InvestorPitch(
        readiness="incomplete",
        before_you_present=list(dict.fromkeys(valid_checklist)),
        withheld_claims=withheld_claims,
        **cleaned,
    ), withheld


def _merge_pitch_fallback(
    pitch: InvestorPitch,
    fallback: InvestorPitch,
) -> InvestorPitch:
    merged: dict[str, ReportSection] = {}
    empty_fallback_sections: list[str] = []
    for section_name in PITCH_SECTIONS:
        section = getattr(pitch, section_name)
        backup = getattr(fallback, section_name)
        had_model_content = any(
            getattr(section, category) for category in PITCH_CATEGORIES
        )
        updates: dict[str, object] = {}
        for category in PITCH_CATEGORIES:
            values = list(getattr(section, category))
            seen = {statement.text.casefold() for statement in values}
            values.extend(
                statement for statement in getattr(backup, category)
                if statement.text.casefold() not in seen
            )
            updates[category] = values
        if not had_model_content and any(updates[category] for category in PITCH_CATEGORIES):
            empty_fallback_sections.append(section_name)
        questions = list(dict.fromkeys([
            *section.open_questions,
            *backup.open_questions,
        ]))
        updates["open_questions"] = questions
        merged[section_name] = section.model_copy(update=updates)
    before_you_present = list(dict.fromkeys([
        *pitch.before_you_present,
        *fallback.before_you_present,
        *(
            question
            for section_name in PITCH_SECTIONS
            for question in getattr(pitch, section_name).open_questions
        ),
    ]))
    if empty_fallback_sections:
        logger.warning(
            "Pitch sections filled from fallback node=pitch sections=%s",
            ",".join(empty_fallback_sections),
        )
    merged_pitch = InvestorPitch(
        before_you_present=before_you_present,
        withheld_claims=pitch.withheld_claims,
        **merged,
    )
    return merged_pitch.model_copy(update={
        "readiness": _pitch_readiness(
            merged_pitch,
            bool(merged_pitch.venture_overview.user_inputs),
        ),
    })


async def pitch_node(
    state: GraphState,
    llm_call: LLMCall,
) -> dict[str, object]:
    degraded = False
    withheld = False
    issues: list[Issue] = []
    node_reasons: dict[str, str] = {}
    fallback = _fallback_pitch(state)
    pitch = fallback
    try:
        plan = state.get("plan")
        market = state.get("market")
        product = state.get("product")
        draft = await call_model(
            llm_call,
            InvestorPitchDraft,
            SYSTEM,
            prompt_user_text(
                "Create the separate investor pitch narrative. Do not copy the full founder feasibility analysis. Fill every section and explicitly surface missing diligence information.",
                upstream=build_prompt_context(state),
                evidence=[
                    item for item in state.get("evidence", [])
                    if item.status == "ok"
                ],
                keywords=[
                    plan.normalized_idea if plan else state.get("idea", ""),
                    plan.target_customer if plan else "",
                ],
            ),
        )
        expanded_draft = _expand_pitch_draft(draft)
        successful_ids = {
            item.id for item in state.get("evidence", [])
            if item.status == "ok"
        }
        pitch, withheld = _clean_investor_pitch(
            expanded_draft,
            state,
            successful_ids,
        )
        # These are built directly from the shared deterministic inputs/model.
        pitch.financials_and_assumptions = fallback.financials_and_assumptions
        pitch = _merge_pitch_fallback(pitch, fallback)
    except Exception as exc:
        reason = node_failure_reason("pitch", exc)
        node_reasons["pitch"] = reason
        degraded = True
        issues.append(Issue(
            target_node="pitch",
            severity="warning",
            message=f"Structured pitch draft used because synthesis failed ({reason}).",
        ))

    if withheld:
        degraded = True
        logger.warning(
            "Pitch withheld unsupported claims node=pitch "
            "reason=unsupported_uncited_or_mismatched"
        )
        issues.append(Issue(
            target_node="pitch",
            severity="warning",
            message="Unsupported pitch claims were withheld; see the pitch's missing-information notes.",
        ))
        node_reasons.setdefault(
            "pitch",
            "Unsupported, uncited, or mismatched pitch claims were withheld.",
        )
    return {
        "pitch": pitch,
        "issues": issues,
        "node_status": {"pitch": "degraded" if degraded else "ok"},
        "node_reasons": node_reasons,
    }
