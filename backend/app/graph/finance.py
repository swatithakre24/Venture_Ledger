from collections.abc import Sequence
import re
from statistics import median

from app.core_logic.finance_math import (
    build_owner_decision,
    calculate_financials,
    calculate_scenario_model,
    calculate_unit_financials,
)
from app.core_logic.checks import evidence_supports_claim
from app.core_logic.state import (
    Evidence,
    FinanceInputs,
    FounderIntake,
    Issue,
    NumericClaim,
    UnitEconomicsFinanceInputs,
)
from app.graph.common import LLMCall, call_model, node_failure_reason
from app.graph.schemas import MarketingBudget, ProductPlan
from app.graph.state import GraphState
from app.llm_budget import prompt_user_text


SYSTEM = (
    "Extract only the supplied subscription finance inputs. Do not invent missing "
    "inputs or propose assumptions; use null unless a number appears in the founder's "
    "idea or a successful evidence item. Tag direct founder values 'user_input' and "
    "quote their exact source text in basis; cite sourced values with an evidence tag "
    "and exact evidence_id. Do not copy founder_intake.budget into initial_investment "
    "— budget is a spending limit only, not the actual setup cost. Do not calculate "
    "revenue, costs, margin, break-even, profit, runway, LTV, or projections. Product "
    "price and build duration are supplied separately. Use the plan currency for "
    "monetary inputs."
)

UNIT_ECONOMICS_SYSTEM = (
    "Return unit-economics inputs for the selected transactional or services "
    "revenue model only. Do not invent or estimate "
    "missing values: use null unless a value is directly present in the founder's "
    "idea, supported by a supplied successful evidence item, or is an explicitly "
    "labeled assumption provided in the founder's idea. Tag direct founder values "
    "'user_input' and quote their exact source text in basis; cite sourced values "
    "with an evidence tag and exact evidence_id; mark reasoned scenarios as "
    "assumptions only when explicitly stated by the founder. Do not copy "
    "founder_intake.budget into initial_investment — budget is a spending limit "
    "only, not the actual setup cost. Do not supply revenue, "
    "gross profit, contribution margin, break-even, operating profit, or runway; "
    "the deterministic model calculates those. Use plan currency for every monetary "
    "input. operating_days_per_month is optional, but when supplied must be a whole "
    "number from 1 to 31. funds_available means capital available before paying "
    "initial_investment."
)

_FINANCE_FIELDS = (
    "price",
    "expected_customers",
    "cac",
    "monthly_churn",
    "gross_margin",
    "fixed_monthly_costs",
    "build_months",
    "initial_investment",
    "funds_available",
)
_UNIT_FINANCE_FIELDS = (
    "price_per_unit",
    "monthly_units",
    "variable_cost_per_unit",
    "operating_days_per_month",
    "fixed_monthly_costs",
    "initial_investment",
    "funds_available",
)
_USER_NUMBER = re.compile(
    r"(?<![\w.])(?P<number>"
    r"\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3}|\d+(?:\.\d+)?"
    r")(?:\s*(?P<scale>k|m|thousand|lakh|lakhs|crore|crores|million))?"
    r"(?![\w.])",
    re.IGNORECASE,
)
_USER_NUMBER_SCALES = {
    "k": 1_000,
    "m": 1_000_000,
    "thousand": 1_000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
    "million": 1_000_000,
}


def _uses_unit_economics_model(state: GraphState) -> bool:
    plan = state.get("plan")
    return plan is not None and plan.revenue_model != "subscription"


def _placeholder_values(
    *,
    product: ProductPlan | None = None,
    source_inputs: FinanceInputs | None = None,
) -> dict[str, NumericClaim]:
    source = source_inputs.model_dump() if source_inputs is not None else {}
    placeholders: dict[str, NumericClaim] = {}
    for name in _FINANCE_FIELDS:
        # price and build_months come from product only; never from LLM finance
        # inputs when product is unavailable, because the product price is unknown.
        if name == "price" and product is not None:
            raw = product.pricing_hypothesis.amount.model_dump()
        elif name == "build_months" and product is not None:
            raw = product.build_months.model_dump()
        elif name in {"price", "build_months"}:
            raw = None  # product unavailable; zero placeholder
        else:
            raw = source.get(name)
        if isinstance(raw, dict):
            claim = NumericClaim.model_validate(raw)
            if claim.basis and claim.basis.startswith("Placeholder only;"):
                continue
            placeholders[name] = claim
    return placeholders


_FINANCE_TO_INTAKE_FIELD = {
    "funds_available": "funds_available",
    "price": "expected_price",
    "price_per_unit": "expected_price",
}
_FIELD_QUANTITY_PATTERNS: dict[str, re.Pattern[str]] = {
    "price": re.compile(
        r"\b(?:price|priced|pricing|charge|charging|ticket|aov|mrp|fee|subscription)"
        r"\b|per\s+(?:month|user|customer|seat)|/\s*(?:mo|month)",
        re.IGNORECASE,
    ),
    "price_per_unit": re.compile(
        r"\b(?:price|priced|pricing|charge|charging|ticket|aov|mrp|fee)"
        r"\b|per\s+(?:order|unit|cup|item|booking|session|project|client)",
        re.IGNORECASE,
    ),
    "variable_cost_per_unit": re.compile(
        r"\b(?:variable\s+cost|cogs|unit\s+cost|cost\s+per\s+(?:order|unit|cup|item|booking|session))\b",
        re.IGNORECASE,
    ),
    "fixed_monthly_costs": re.compile(
        r"\b(?:fixed\s+(?:monthly\s+)?cost|monthly\s+(?:cost|expense|overhead|burn|rent)|opex|rent\s+per\s+month)\b"
        r"|/\s*(?:mo|month)",
        re.IGNORECASE,
    ),
    "initial_investment": re.compile(
        r"\b(?:initial\s+investment|setup\s+cost|startup\s+cost|capex|fit-?out\s+cost|invested|investment\s+of)\b",
        re.IGNORECASE,
    ),
    "funds_available": re.compile(
        r"\b(?:funds?\s+available|available\s+(?:capital|funds?)|cash\s+in\s+hand|savings?\s+available|capital\s+available)\b",
        re.IGNORECASE,
    ),
    "cac": re.compile(
        r"\b(?:cac|acquisition\s+cost|cost\s+(?:per|to\s+acquire)\s+(?:a\s+)?customer)\b",
        re.IGNORECASE,
    ),
    "expected_customers": re.compile(
        r"\b(?:paying\s+customers?|active\s+customers?|paid\s+(?:users?|subscribers?)|monthly\s+customers?|subscribers?)\b",
        re.IGNORECASE,
    ),
    "monthly_units": re.compile(
        r"\b(?:monthly\s+(?:orders?|units?|sales|cups?|bookings?|sessions?|projects?)|"
        r"(?:orders?|units?|sales|cups?|bookings?|sessions?|projects?)\s+per\s+month)\b"
        r"|/\s*(?:mo|month)",
        re.IGNORECASE,
    ),
    "monthly_churn": re.compile(r"\bchurn\b", re.IGNORECASE),
    "gross_margin": re.compile(r"\bgross\s+margin\b", re.IGNORECASE),
    "build_months": re.compile(
        r"\b(?:build\s+(?:time|duration|months?)|months?\s+to\s+(?:build|launch))\b",
        re.IGNORECASE,
    ),
    "operating_days_per_month": re.compile(
        r"\b(?:operating\s+days?|days?\s+per\s+month|open\s+\d+\s+days?)\b",
        re.IGNORECASE,
    ),
}
_MONETARY_FINANCE_FIELDS = frozenset({
    "price",
    "price_per_unit",
    "variable_cost_per_unit",
    "fixed_monthly_costs",
    "initial_investment",
    "funds_available",
    "cac",
})
_CURRENCY_HINT = re.compile(r"(?:₹|INR|Rs\.?|rupees?|USD|US\$|\$|GBP|£|EUR|€|AED)", re.IGNORECASE)
_DISQUALIFYING_EXPERIENCE_OR_VANITY = re.compile(
    r"\b(?:years?\s+(?:of\s+)?experience|years?\s+(?:in|running|at)|"
    r"followers?|likes?|views?|impressions?|waitlist|email\s+list)\b",
    re.IGNORECASE,
)


def _format_intake_number(value: float) -> str:
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def _founder_input_claims(
    intake: FounderIntake | None,
    currency: str,
    *,
    price_field: str = "price",
) -> dict[str, NumericClaim]:
    if intake is None:
        return {}
    claims: dict[str, NumericClaim] = {}
    if intake.funds_available is not None:
        claims["funds_available"] = NumericClaim(
            value=intake.funds_available,
            tag="founder_input",
            currency=currency,
            basis=f"Founder intake funds_available: {currency} {_format_intake_number(intake.funds_available)}",
        )
    if intake.expected_price is not None:
        claims[price_field] = NumericClaim(
            value=intake.expected_price,
            tag="founder_input",
            currency=currency,
            basis=f"Founder intake expected_price: {currency} {_format_intake_number(intake.expected_price)}",
        )
    return claims


def _numbers_match(left: float, right: float) -> bool:
    return abs(left - right) <= max(0.01, abs(right) * 0.000001)


def _basis_matches_value(text: str, target: float) -> bool:
    for match in _USER_NUMBER.finditer(text):
        scale = _USER_NUMBER_SCALES.get(
            (match.group("scale") or "").casefold(),
            1,
        )
        value = float(match.group("number").replace(",", "")) * scale
        if _numbers_match(value, target):
            return True
    return False


def _text_states_field_quantity(
    field_name: str,
    claim_value: float,
    basis: str,
    source_text: str,
) -> bool:
    def normalize(value: str) -> str:
        return " ".join(value.casefold().split())

    norm_basis = normalize(basis)
    norm_source = normalize(source_text)
    if not norm_basis or norm_basis not in norm_source:
        return False
    if not _basis_matches_value(basis, claim_value):
        return False
    pattern = _FIELD_QUANTITY_PATTERNS.get(field_name)
    if pattern is None or not pattern.search(basis):
        return False
    if field_name in _MONETARY_FINANCE_FIELDS and not _CURRENCY_HINT.search(basis):
        return False
    # Reject clauses where the number is describing experience years or vanity metrics.
    if _DISQUALIFYING_EXPERIENCE_OR_VANITY.search(basis):
        return False
    return True


def _verify_numeric_citations(
    inputs: FinanceInputs,
    evidence: Sequence[Evidence],
    idea: str,
    intake: FounderIntake | None = None,
) -> tuple[FinanceInputs, list[str]]:
    values = inputs.model_dump()
    changed_fields: list[str] = []
    for name, value in values.items():
        if name in {"currency"}:
            continue
        if not isinstance(value, dict):
            continue
        claim = NumericClaim.model_validate(value)
        supported = (
            evidence_supports_claim(claim, evidence)
            if claim.tag == "evidence"
            else _user_input_is_supported(claim, idea, intake=intake, field_name=name)
            if claim.tag in {"user_input", "founder_input", "assumption"}
            else False
        )
        if not supported:
            values[name] = None
            changed_fields.append(name)
            continue
        values[name] = claim.model_dump()
    return FinanceInputs.model_validate(
        values,
    ), changed_fields


def _user_input_is_supported(
    claim: NumericClaim,
    idea: str,
    *,
    intake: FounderIntake | None = None,
    field_name: str | None = None,
) -> bool:
    if not claim.basis:
        return False

    def normalize(value: str) -> str:
        return " ".join(value.casefold().split())

    normalized_basis = normalize(claim.basis)

    # Strict check for founder_input: must match the exact value in the matching
    # intake field; a "Founder intake" prefix alone is never enough.
    if claim.tag == "founder_input":
        if intake is not None and field_name is not None:
            intake_key = _FINANCE_TO_INTAKE_FIELD.get(field_name)
            if intake_key is not None:
                expected = getattr(intake, intake_key)
                if expected is not None:
                    return (
                        _numbers_match(claim.value, expected)
                        and _basis_matches_value(claim.basis, expected)
                    )
                # Structured field is absent: fall through to strict idea/text check below.
        if field_name is not None and intake is not None:
            for text_field in (intake.traction, intake.founder_background):
                if text_field and _text_states_field_quantity(
                    field_name,
                    claim.value,
                    claim.basis,
                    text_field,
                ):
                    return True
        if normalized_basis in normalize(idea) and _basis_matches_value(claim.basis, claim.value):
            return True
        return False

    # user_input / assumption: allow exact quote from idea text (legacy behavior),
    # or strictly typed quantity from traction/founder_background when field_name is known.
    if normalized_basis in normalize(idea) and _basis_matches_value(claim.basis, claim.value):
        return True
    if intake is not None and field_name is not None:
        intake_key = _FINANCE_TO_INTAKE_FIELD.get(field_name)
        if intake_key is not None:
            expected = getattr(intake, intake_key)
            if expected is not None and _numbers_match(claim.value, expected):
                if (
                    intake_key in normalized_basis
                    or intake_key.replace("_", " ") in normalized_basis
                ):
                    return True
        for text_field in (intake.traction, intake.founder_background):
            if text_field and _text_states_field_quantity(
                field_name,
                claim.value,
                claim.basis,
                text_field,
            ):
                return True
    return False


def _verify_unit_inputs(
    inputs: UnitEconomicsFinanceInputs,
    evidence: Sequence[Evidence],
    idea: str,
    intake: FounderIntake | None = None,
) -> tuple[UnitEconomicsFinanceInputs, list[str]]:
    values = inputs.model_dump()
    rejected: list[str] = []
    for name in _UNIT_FINANCE_FIELDS:
        if name == "price_per_unit":
            continue
        raw = values.get(name)
        if not isinstance(raw, dict):
            continue
        claim = NumericClaim.model_validate(raw)
        supported = (
            evidence_supports_claim(claim, evidence)
            if claim.tag == "evidence"
            else _user_input_is_supported(claim, idea, intake=intake, field_name=name)
            if claim.tag in {"user_input", "founder_input", "assumption"}
            else False
        )
        if not supported:
            values[name] = None
            rejected.append(name)
    return UnitEconomicsFinanceInputs.model_validate(values), rejected


def _unit_missing_result(
    state: GraphState,
    currency: str,
    revenue_model: str,
    *,
    reason: str | None = None,
) -> dict[str, object]:
    product = state.get("product")
    plan = state.get("plan")
    intake = state.get("intake")
    founder_claims = _founder_input_claims(
        intake,
        currency,
        price_field="price_per_unit",
    )
    unit = (
        plan.revenue_unit
        if plan is not None and plan.revenue_unit.strip()
        else "unit"
    )
    price_claim = founder_claims.get("price_per_unit") or (
        product.pricing_hypothesis.amount
        if (
            product is not None
            and product.pricing_hypothesis.amount.value > 0
            and not (
                product.pricing_hypothesis.amount.basis
                and product.pricing_hypothesis.amount.basis.startswith("Placeholder only;")
            )
        )
        else None
    )
    inputs = UnitEconomicsFinanceInputs(
        price_per_unit=price_claim,
        initial_investment=founder_claims.get("initial_investment"),
        funds_available=founder_claims.get("funds_available"),
        unit=unit,
        currency=currency,
    )
    required_fields = (
        _UNIT_FINANCE_FIELDS
        if revenue_model == "transactional"
        else tuple(
            name for name in _UNIT_FINANCE_FIELDS
            if name != "operating_days_per_month"
        )
    )
    missing = [
        name for name in required_fields
        if getattr(inputs, name) is None
    ]
    validation_issues = [reason] if reason else []
    return {
        "finance_inputs": inputs,
        "finance_model": {
            "model_type": revenue_model,
            "status": "insufficient_data",
            "missing_inputs": missing,
            "validation_issues": validation_issues,
        },
        "finance_placeholders": {},
        "finance_placeholder_fields": missing,
        "node_status": {"finance": "degraded"},
        "node_reasons": {
            "finance": reason or "Required unit-economics inputs are missing."
        },
        "issues": [Issue(
            target_node="finance",
            severity="warning",
            message=(
                "Unit-economics calculations are unavailable; missing "
                f"inputs: {', '.join(missing)}."
            ),
        )],
    }


async def _unit_finance_node(
    state: GraphState,
    llm_call: LLMCall,
) -> dict[str, object]:
    plan = state.get("plan")
    product = state.get("product")
    intake = state.get("intake")
    currency = plan.currency if plan is not None else "INR"
    revenue_model = plan.revenue_model if plan is not None else "other"
    founder_claims = _founder_input_claims(
        intake,
        currency,
        price_field="price_per_unit",
    )
    unit = (
        plan.revenue_unit
        if plan is not None and plan.revenue_unit.strip()
        else "unit"
    )
    resolved_price = founder_claims.get("price_per_unit")
    if resolved_price is None and product is not None:
        candidate = product.pricing_hypothesis.amount
        if candidate.value > 0 and not (
            candidate.basis and candidate.basis.startswith("Placeholder only;")
        ):
            resolved_price = candidate
    if resolved_price is None:
        return _unit_missing_result(
            state,
            currency,
            revenue_model,
            reason=(
                None
                if product is None
                else "A validated product price is unavailable."
            ),
        )

    evidence = state.get("evidence", [])
    successful_evidence = [item for item in evidence if item.status == "ok"]
    evidence_ids = {item.id for item in successful_evidence}
    idea = state.get("idea", "")
    issues: list[Issue] = []
    try:
        inputs = await call_model(
            llm_call,
            UnitEconomicsFinanceInputs,
            UNIT_ECONOMICS_SYSTEM,
            prompt_user_text(
                "Extract only inputs required for this unit-economics model. "
                "Do not fill missing values. Product price is supplied separately; "
                "monthly_units, variable_cost_per_unit, fixed_monthly_costs, "
                "initial_investment, and funds_available are required. Include "
                + (
                    "operating_days_per_month is required for transactional models "
                    "and may be null for services; include it only when supported."
                    if revenue_model == "transactional"
                    else "operating_days_per_month is optional for services and should "
                    "be null unless supported."
                ),
                upstream={
                    "idea": idea,
                    "founder_intake": (
                        intake.model_dump(exclude_none=True)
                        if intake is not None
                        else None
                    ),
                    "plan_currency": currency,
                    "revenue_model": revenue_model,
                    "revenue_unit": unit,
                    "product_price": {
                        "amount": resolved_price.model_dump(),
                        "currency": currency,
                        "unit": (
                            product.pricing_hypothesis.unit
                            if product is not None
                            else unit
                        ),
                    },
                    "evidence": [
                        {
                            "id": item.id,
                            "url": item.url,
                            "snippet": item.snippet,
                        }
                        for item in successful_evidence
                    ],
                    "available_evidence_ids": sorted(evidence_ids),
                },
            ),
        )
        if inputs.currency != currency:
            raise ValueError(
                f"Finance output currency {inputs.currency} differs from plan currency {currency}."
            )
        inputs = inputs.model_copy(update={
            "price_per_unit": resolved_price,
            "unit": unit,
            "currency": currency,
        })
        inputs, rejected = _verify_unit_inputs(
            inputs,
            evidence,
            idea,
            intake=intake,
        )
        founder_updates = {
            name: claim
            for name, claim in founder_claims.items()
            if name != "price_per_unit"
        }
        if founder_updates:
            inputs = inputs.model_copy(update=founder_updates)
            rejected = [name for name in rejected if name not in founder_updates]
        for name in rejected:
            issues.append(Issue(
                target_node="finance",
                severity="warning",
                message=(
                    f"Finance {name.replace('_', ' ')} was withheld because its "
                    "user/evidence source could not be verified."
                ),
            ))
        for name in (
            "price_per_unit",
            "variable_cost_per_unit",
            "fixed_monthly_costs",
            "initial_investment",
            "funds_available",
        ):
            claim = getattr(inputs, name)
            if claim is not None and claim.currency not in (None, currency):
                result = {
                    "model_type": revenue_model,
                    "status": "invalid_inputs",
                    "missing_inputs": [],
                    "validation_issues": [
                        f"{name.replace('_', ' ').capitalize()} currency "
                        f"{claim.currency} differs from plan currency {currency}."
                    ],
                }
                return {
                    "finance_inputs": inputs,
                    "finance_model": result,
                    "finance_placeholders": {},
                    "finance_placeholder_fields": [],
                    "node_status": {"finance": "degraded"},
                    "node_reasons": {"finance": result["validation_issues"][0]},
                    "issues": [*issues, Issue(
                        target_node="finance",
                        severity="warning",
                        message=result["validation_issues"][0],
                    )],
                }

        model = calculate_unit_financials(
            inputs,
            model_type=revenue_model,
            require_operating_days=revenue_model == "transactional",
        )
        status = model["status"]
        missing = model.get("missing_inputs", [])
        if status != "ready":
            detail = (
                f"Missing inputs: {', '.join(missing)}."
                if missing
                else "; ".join(model.get("validation_issues", []))
            )
            if status == "underfunded":
                detail = (
                    "Available capital is below initial investment; cash runway "
                    "cannot be calculated."
                )
            issues.append(Issue(
                target_node="finance",
                severity="warning",
                message=f"Financial scenario status: {status}. {detail}",
            ))
        return {
            "finance_inputs": inputs,
            "finance_model": model,
            "finance_placeholders": {},
            "finance_placeholder_fields": list(missing),
            "node_status": {"finance": "ok" if status == "ready" else "degraded"},
            "node_reasons": (
                {} if status == "ready" else {"finance": str(status)}
            ),
            "issues": issues,
        }
    except Exception as exc:
        reason = node_failure_reason("finance", exc)
        result = _unit_missing_result(
            state,
            currency,
            revenue_model,
            reason=reason,
        )
        result["issues"] = [
            *result["issues"],
            Issue(
                target_node="finance",
                severity="warning",
                message=f"Unit-economics inputs could not be validated ({reason}).",
            ),
        ]
        return result


async def _finance_node_impl(
    state: GraphState,
    llm_call: LLMCall,
) -> dict[str, object]:
    if _uses_unit_economics_model(state):
        return await _unit_finance_node(state, llm_call)

    plan = state.get("plan")
    if plan is None or plan.revenue_model != "subscription":
        reason = (
            "The primary revenue model is missing or unsupported by a deterministic calculator."
            if plan is None or plan.revenue_model == "other"
            else f"No financial calculator is configured for {plan.revenue_model!r}."
        )
        return {
            "finance_inputs": None,
            "finance_model": {
                "model_type": plan.revenue_model if plan is not None else "unsupported",
                "status": "insufficient_data",
                "missing_inputs": ["supported_revenue_model"],
                "validation_issues": [reason],
            },
            "finance_placeholders": {},
            "finance_placeholder_fields": ["supported_revenue_model"],
            "node_status": {"finance": "degraded"},
            "node_reasons": {"finance": reason},
            "issues": [Issue(
                target_node="finance",
                severity="warning",
                message=reason,
            )],
        }

    evidence = state.get("evidence", [])
    evidence_ids = {
        item.id for item in evidence if item.status == "ok"
    }
    issues: list[Issue] = []
    node_reasons: dict[str, str] = {}
    degraded = False
    product = state.get("product")
    market = state.get("market")
    competitors = state.get("competitors", [])
    intake = state.get("intake")
    currency = plan.currency if plan is not None else "INR"
    founder_claims = _founder_input_claims(intake, currency, price_field="price")
    resolved_price = founder_claims.get("price") or (
        product.pricing_hypothesis.amount
        if (
            product is not None
            and product.pricing_hypothesis.amount.value > 0
            and not (
                product.pricing_hypothesis.amount.basis
                and product.pricing_hypothesis.amount.basis.startswith("Placeholder only;")
            )
        )
        else None
    )
    finance_failed = False
    inputs: FinanceInputs | None = None
    if resolved_price is None:
        reason = "A validated product price and build duration are unavailable."
        return {
            "finance_inputs": None,
            "finance_model": {
                "model_type": "subscription",
                "status": "insufficient_data",
                "missing_inputs": ["price", "build_months"],
                "validation_issues": [reason],
            },
            "finance_placeholders": {},
            "finance_placeholder_fields": ["price", "build_months"],
            "node_status": {"finance": "degraded"},
            "node_reasons": {"finance": reason},
            "issues": [Issue(
                target_node="finance",
                severity="warning",
                message=reason,
            )],
        }
    try:
        inputs = await call_model(
            llm_call,
            FinanceInputs,
            SYSTEM,
            prompt_user_text(
                "Extract only explicitly supplied subscription inputs. Use product "
                "price and build duration exactly; do not calculate. All monetary "
                "values must use the plan currency. Return null for missing inputs; "
                "do not substitute averages or assumptions.",
                # Finance needs product price/build time, market summary, competitor names,
                # and evidence IDs only; its deterministic model computes all metrics.
                upstream={
                    "idea": state.get("idea", ""),
                    "founder_intake": (
                        intake.model_dump(exclude_none=True)
                        if intake is not None
                        else None
                    ),
                    "plan_currency": currency,
                    "product": ({
                        "price": resolved_price.model_dump(),
                        "currency": currency,
                        "build_months": product.build_months.model_dump(),
                    } if product else {
                        "price": resolved_price.model_dump(),
                        "currency": currency,
                    }),
                    "market_summary": market.summary if market else None,
                    "competitor_names": [item.name for item in competitors],
                    "evidence_ids": sorted(evidence_ids),
                },
            ),
        )
        if inputs.currency != currency:
            raise ValueError(
                f"Finance output currency {inputs.currency} differs from plan currency {currency}."
            )
        for name in (
            "price",
            "cac",
            "fixed_monthly_costs",
            "initial_investment",
            "funds_available",
        ):
            claim = getattr(inputs, name)
            if claim is not None and claim.currency is not None and claim.currency != currency:
                raise ValueError(
                    f"Finance {name} currency {claim.currency} differs from plan currency {currency}."
                )
        inputs, changed_fields = _verify_numeric_citations(
            inputs,
            evidence,
            state.get("idea", ""),
            intake=intake,
        )
        founder_updates = {
            name: claim
            for name, claim in founder_claims.items()
            if name != "price"
        }
        if founder_updates:
            inputs = inputs.model_copy(update=founder_updates)
            changed_fields = [
                name for name in changed_fields if name not in founder_updates
            ]
        if changed_fields:
            issues.extend(
                Issue(
                    target_node="finance",
                    severity="warning",
                    message=(
                        f"Finance {name.replace('_', ' ')} number was not found "
                        "in the supplied idea or its cited evidence; withheld."
                    ),
                )
                for name in changed_fields
            )
    except Exception as exc:
        reason = node_failure_reason("finance", exc)
        node_reasons["finance"] = reason
        degraded = True
        finance_failed = True
        issues.append(Issue(
            target_node="finance",
            severity="warning",
            message=f"Financial inputs were withheld ({reason}).",
        ))

    if finance_failed or inputs is None:
        placeholders = _placeholder_values(product=product)
        return {
            "finance_inputs": None,
            "finance_model": {},
            "finance_placeholders": placeholders,
            "finance_placeholder_fields": list(_FINANCE_FIELDS),
            "node_status": {"finance": "degraded"},
            "node_reasons": node_reasons,
            "issues": issues,
        }

    try:
        finance_values = inputs.model_dump() | {
            "price": resolved_price.model_dump(),
            "currency": currency,
        }
        if product is not None:
            finance_values["build_months"] = product.build_months.model_dump()
        inputs = FinanceInputs.model_validate(finance_values)
    except Exception as exc:
        reason = node_failure_reason("finance", exc)
        node_reasons["finance"] = reason
        degraded = True
        issues.append(Issue(
            target_node="finance",
            severity="warning",
            message=f"Finance inputs are unavailable ({reason}).",
        ))
        return {
            "finance_inputs": None,
            "finance_model": {},
            "finance_placeholders": _placeholder_values(
                product=product,
                source_inputs=inputs,
            ),
            "finance_placeholder_fields": list(_FINANCE_FIELDS),
            "node_status": {"finance": "degraded"},
            "node_reasons": node_reasons,
            "issues": issues,
        }
    try:
        model = calculate_financials(inputs)
    except Exception as exc:
        reason = node_failure_reason("finance", exc)
        node_reasons["finance"] = reason
        issues.append(Issue(
            target_node="finance",
            severity="warning",
            message=f"Financial model is unavailable ({reason}).",
        ))
        return {
            "finance_inputs": None,
            "finance_model": {},
            "finance_placeholders": _placeholder_values(
                product=product,
                source_inputs=inputs,
            ),
            "finance_placeholder_fields": list(_FINANCE_FIELDS),
            "node_status": {"finance": "degraded"},
            "node_reasons": node_reasons,
            "issues": issues,
        }
    if model["status"] != "ready":
        degraded = True
        missing = model.get("missing_inputs", [])
        detail = (
            "Missing inputs: " + ", ".join(str(item) for item in missing)
            if missing
            else "; ".join(str(item) for item in model.get("validation_issues", []))
        )
        issues.append(Issue(
            target_node="finance",
            severity="warning",
            message=f"Subscription financial scenario status: {model['status']}. {detail}",
        ))
    if degraded and "finance" not in node_reasons and issues:
        node_reasons["finance"] = issues[0].message
    return {
        "finance_inputs": inputs,
        "finance_model": model,
        "finance_placeholders": {},
        "finance_placeholder_fields": [],
        "node_status": {"finance": "degraded" if degraded else "ok"},
        "node_reasons": node_reasons,
        "issues": issues,
    }


def _is_flower_shop_state(state: GraphState) -> bool:
    plan = state.get("plan")
    return bool(re.search(
        r"\b(?:flower|florist)\w*\b",
        " ".join((
            plan.category if plan is not None else "",
            plan.normalized_idea if plan is not None else "",
            state.get("idea", ""),
        )),
        re.IGNORECASE,
    ))


def _flower_area_sqft(benchmarks: list[dict[str, object]]) -> tuple[float, str]:
    text = " ".join(
        f"{item.get('item', '')} {item.get('unit', '')} {item.get('basis', '')}"
        for item in benchmarks
    )
    match = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:-|–|to)\s*(\d+(?:\.\d+)?)\s*"
        r"(?:sq\.?\s*ft|sqft|square\s*feet)",
        text,
        re.IGNORECASE,
    )
    if match:
        area = (float(match.group(1)) + float(match.group(2))) / 2
        return area, "Planning assumption: midpoint of the stated shop-area range."
    match = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:sq\.?\s*ft|sqft|square\s*feet)",
        text,
        re.IGNORECASE,
    )
    if match:
        return float(match.group(1)), "Area noted in the cost-research basis; confirm by site measurement."
    return 200.0, (
        "Planning assumption: 200 sq ft starter flower shop; confirm the actual "
        "premises size before signing a lease."
    )


def _flower_price_points(state: GraphState) -> list[dict[str, object]]:
    plan = state.get("plan")
    local_terms = [
        value.casefold()
        for value in (
            plan.city if plan is not None else "",
            plan.locality if plan is not None else "",
        )
        if value
    ]
    evidence_by_id = {
        item.id: item
        for item in state.get("evidence", [])
        if item.status == "ok" and item.url
    }
    number = r"(?:\d{1,3}(?:,\d{2,3})+|\d+(?:\.\d+)?)"
    range_pattern = re.compile(
        rf"({number})\s*(?:-|–|—|to)\s*(?:₹|INR|Rs\.?)?\s*({number})",
        re.IGNORECASE,
    )
    amount_pattern = re.compile(rf"(?:₹|INR|Rs\.?)\s*({number})", re.IGNORECASE)
    points: list[dict[str, object]] = []
    for competitor in state.get("competitors", []):
        if competitor.competitor_type != "direct" or not competitor.is_relevant:
            continue
        location = " ".join((competitor.location or "", competitor.region_note or "")).casefold()
        if local_terms and not any(term in location for term in local_terms):
            continue
        text = " ".join(filter(None, (competitor.price_range, competitor.pricing_text)))
        if not text or re.search(r"\b(?:event|wedding|decor|decoration|stage|mandap)\b", text, re.I):
            continue
        ids = [item for item in competitor.evidence_ids if item in evidence_by_id]
        if not ids:
            continue
        url = next((evidence_by_id[item].url for item in ids if evidence_by_id[item].url), None)
        if not url:
            continue
        matches = range_pattern.findall(text)
        values = [
            (float(low.replace(",", "")) + float(high.replace(",", ""))) / 2
            for low, high in matches
        ]
        if not values:
            values = [
                float(value.replace(",", ""))
                for value in amount_pattern.findall(text)
            ]
        for amount in values:
            if 100 <= amount <= 5_000:
                points.append({
                    "competitor": competitor.name,
                    "price": amount,
                    "url": url,
                    "evidence_id": ids[0],
                    "basis": text[:300],
                })
                break
    return points


def _exclude_flower_price_outliers(
    points: list[dict[str, object]],
) -> list[dict[str, object]]:
    ordered = sorted(
        points,
        key=lambda item: float(item["price"]),
    )
    if len(ordered) < 4:
        return ordered
    midpoint = len(ordered) // 2
    lower = ordered[:midpoint]
    upper = ordered[midpoint:] if len(ordered) % 2 == 0 else ordered[midpoint + 1:]
    q1 = median(float(item["price"]) for item in lower)
    q3 = median(float(item["price"]) for item in upper)
    spread = q3 - q1
    low_fence = q1 - 1.5 * spread
    high_fence = q3 + 1.5 * spread
    retained = [
        item for item in ordered
        if low_fence <= float(item["price"]) <= high_fence
    ]
    return retained if retained else ordered


def _planning_benchmark(
    category: str,
    item: str,
    frequency: str,
    unit: str,
    low: float,
    base: float,
    high: float,
    basis: str,
) -> dict[str, object]:
    return {
        "category": category,
        "item": item,
        "frequency": frequency,
        "unit": unit,
        "low": low,
        "base": base,
        "high": high,
        "currency": "INR",
        "label": "estimate",
        "basis": f"Planning assumption: {basis}",
    }


def _flower_planning_inputs(
    state: GraphState,
    benchmarks: list[dict[str, object]],
    price_anchor: float,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    area, area_basis = _flower_area_sqft(benchmarks)
    owner_pay_pattern = re.compile(
        r"\b(?:owner|founder|proprietor)\b.*\b(?:pay|salary|compensation|draw)\b"
        r"|\b(?:pay|salary|compensation|draw)\b.*\b(?:owner|founder|proprietor)\b",
        re.IGNORECASE,
    )

    def is_owner_payroll(item: dict[str, object]) -> bool:
        return bool(owner_pay_pattern.search(" ".join(
            str(item.get(key, "")) for key in ("category", "item")
        )))

    normalized: list[dict[str, object]] = []
    for original in benchmarks:
        item = dict(original)
        unit_text = str(item.get("unit", "")).casefold()
        category_text = " ".join(
            str(item.get(key, "")) for key in ("category", "item")
        ).casefold()
        if item.get("frequency") == "rate" and re.search(
            r"\b(?:payment|merchant|processing|transaction)\b", category_text
        ):
            pct = "%" in unit_text or "percent" in unit_text
            factor = 0.01 if pct and float(item.get("base", 0) or 0) > 1 else 1.0
            item["frequency"] = "per_unit"
            item["unit"] = "INR/order"
            for bound in ("low", "base", "high"):
                value = float(item.get(bound, 0) or 0) * factor * price_anchor
                item[bound] = value
            item["basis"] = (
                f"{item.get('basis', '')} Converted the stated processing rate "
                "to a per-order cost using the shared selling-price assumption."
            ).strip()
        if (
            item.get("frequency") == "monthly"
            and re.search(r"\brent\b", category_text)
            and re.search(r"(?:sqft|sq\.?\s*ft|square\s*feet)", unit_text)
        ):
            original_unit = str(item.get("unit", ""))
            item["frequency"] = "monthly"
            item["item"] = "Monthly premises rent"
            item["unit"] = "INR/shop/month"
            for bound in ("low", "base", "high"):
                item[bound] = float(item.get(bound, 0) or 0) * area
            item["label"] = "estimate"
            item["evidence_id"] = None
            item["url"] = None
            item["basis"] = (
                f"Planning assumption: applied the reported {original_unit} rate "
                f"to {area:g} sq ft. {item.get('basis', '')}"
            ).strip()
        staff_cost_text = " ".join((
            category_text,
            unit_text,
            str(item.get("basis", "")).casefold(),
        ))
        if item.get("frequency") == "monthly" and not is_owner_payroll(item) and re.search(
            r"\b(?:salary|payroll|staff|employee|wage)\b", category_text
        ) and re.search(r"(?:per\s+(?:staff|employee|person|worker)|/\s*(?:staff|employee|person))", staff_cost_text):
            count_match = re.search(
                r"\b(\d+(?:\.\d+)?)\s*(?:paid\s+)?(?:staff|employees?|people|workers?)\b",
                f"{category_text} {item.get('basis', '')}",
                re.IGNORECASE,
            )
            staff_count = float(count_match.group(1)) if count_match else 1.0
            for bound in ("low", "base", "high"):
                item[bound] = float(item.get(bound, 0) or 0) * staff_count
            item["unit"] = "INR/month total"
            if not count_match:
                item["label"] = "estimate"
                item["evidence_id"] = None
                item["url"] = None
            item["unit"] = f"INR/month total for {staff_count:g} staff"
            item["basis"] = (
                f"{item.get('basis', '')} Planning assumption: modeled "
                f"{staff_count:g} staff member(s); owner pay is excluded unless "
                "separately listed."
            ).strip()
        normalized.append(item)

    base_rent = next((
        float(item.get("base", 0) or 0)
        for item in normalized
        if item.get("frequency") == "monthly"
        and re.search(r"\brent\b", str(item.get("category", "")).casefold())
    ), None)
    if base_rent is None:
        normalized.append(_planning_benchmark(
            "rent",
            "Small shop premises rent",
            "monthly",
            "INR/shop/month",
            25_000,
            35_000,
            50_000,
            "starter premises rent range for a 200 sq ft neighbourhood flower shop; obtain Bhawarkua listings and a written quote.",
        ))
        base_rent = 35_000

    payroll_items = [
        item for item in normalized
        if item.get("frequency") == "monthly"
        and not is_owner_payroll(item)
        and re.search(
            r"\b(?:salary|payroll|staff|employee|wage)\b",
            " ".join(str(item.get(key, "")) for key in ("category", "item")),
            re.IGNORECASE,
        )
    ]
    staff_count = 1.0
    salary_total = sum(float(item.get("base", 0) or 0) for item in payroll_items)
    if payroll_items:
        headcount = re.search(
            r"\b(\d+(?:\.\d+)?)\s*(?:paid\s+)?(?:staff|employees?|people|workers?)\b",
            " ".join(str(item.get("basis", "")) for item in payroll_items),
            re.IGNORECASE,
        )
        if headcount:
            staff_count = max(1.0, float(headcount.group(1)))
    else:
        normalized.append(_planning_benchmark(
            "staff",
            "One paid shop assistant",
            "monthly",
            "INR/month total",
            14_000,
            18_000,
            24_000,
            "one paid assistant for a small florist; founder/owner pay is excluded. Confirm duties and local wage quotes.",
        ))
        salary_total = 18_000
    salary_per_staff = salary_total / staff_count if staff_count else 0

    def has_monthly_pattern(pattern: str) -> bool:
        return any(
            item.get("frequency") == "monthly"
            and re.search(pattern, " ".join(str(item.get(key, "")) for key in ("category", "item")), re.I)
            for item in normalized
        )

    if not has_monthly_pattern(r"\b(?:utilities|electricity|water|internet)\b"):
        normalized.append(_planning_benchmark(
            "utilities",
            "Utilities and connectivity",
            "monthly",
            "INR/month",
            3_000,
            5_000,
            8_000,
            "small retail outlet allowance; confirm metered electricity, water, and connectivity bills.",
        ))
    if not has_monthly_pattern(r"\b(?:marketing|advertising|promotion)\b"):
        normalized.append(_planning_benchmark(
            "marketing",
            "Local launch marketing",
            "monthly",
            "INR/month",
            5_000,
            10_000,
            15_000,
            "small neighbourhood launch-test allowance; validate channel costs and customer acquisition.",
        ))

    def has_one_time(pattern: str) -> bool:
        return any(
            item.get("frequency") == "one_time"
            and re.search(pattern, " ".join(str(item.get(key, "")) for key in ("category", "item")), re.I)
            for item in normalized
        )

    if not has_one_time(r"\b(?:deposit|security)\b"):
        normalized.append(_planning_benchmark(
            "deposit",
            "Estimated refundable premises deposit",
            "one_time",
            "INR",
            2 * float(base_rent) * 0.75,
            2 * float(base_rent),
            3 * float(base_rent),
            "two months of base rent, with a 1.5-3 month sensitivity; verify the landlord's written terms.",
        ))
    if not has_one_time(r"\b(?:fit.?out|interior|display|shelving)\b"):
        normalized.append(_planning_benchmark(
            "fit_out",
            "Basic shop fit-out and display",
            "one_time",
            "INR",
            area * 500,
            area * 900,
            area * 1_400,
            f"area-based fit-out allowance for {area:g} sq ft; obtain contractor quotes before commitment.",
        ))
    if not has_one_time(r"\b(?:equipment|refrigerat|cooler|cold storage|tools)\b"):
        normalized.append(_planning_benchmark(
            "equipment",
            "Display and flower-care equipment",
            "one_time",
            "INR",
            60_000,
            100_000,
            160_000,
            "basic display, flower-care, and cooling equipment range; obtain supplier quotes.",
        ))
    if not has_one_time(r"\b(?:opening stock|initial inventory|opening inventory)\b"):
        normalized.append(_planning_benchmark(
            "opening_stock",
            "Opening flower and packaging stock",
            "one_time",
            "INR",
            20_000,
            35_000,
            55_000,
            "initial perishable stock and packaging allowance; validate with local wholesalers and a short replenishment cycle.",
        ))

    component_specs = (
        ("flowers", "Flowers per order", 0.35, 0.40, 0.45, "wholesale flower cost as a share of bouquet selling price; validate with supplier quotes."),
        ("wastage", "Wastage and spoilage per order", 0.05, 0.08, 0.10, "perishable-stock loss allowance; measure actual waste during the pilot."),
        ("packaging", "Packaging per order", 0.04, 0.05, 0.06, "wrap, ribbon, and sleeve allowance; obtain supplier quotes."),
        ("delivery", "Delivery fulfilment per order", 0.06, 0.10, 0.12, "local delivery allowance; compare in-house and courier quotes."),
        ("payment_fees", "Payment processing per order", 0.018, 0.02, 0.025, "planning card/UPI blended transaction-fee allowance; confirm the payment provider's fee schedule."),
    )
    component_patterns = {
        "flowers": r"\b(?:flower|floral|stem|bouquet)\w*\b",
        "wastage": r"\b(?:wastage|spoilage|shrinkage|damaged)\w*\b",
        "packaging": r"\b(?:packaging|wrap|ribbon|box|sleeve)\w*\b",
        "delivery": r"\b(?:delivery|fulfilment|fulfillment|courier)\w*\b",
        "payment_fees": r"\b(?:payment|merchant|processing|transaction)\s*(?:fee|fees|charge|charges)?\b",
    }
    for key, item_name, low_pct, base_pct, high_pct, basis in component_specs:
        if any(
            item.get("frequency") == "per_unit"
            and re.search(component_patterns[key], " ".join(str(item.get(name, "")) for name in ("category", "item", "unit")), re.I)
            for item in normalized
        ):
            continue
        normalized.append(_planning_benchmark(
            key,
            item_name,
            "per_unit",
            "INR/order",
            price_anchor * low_pct,
            price_anchor * base_pct,
            price_anchor * high_pct,
            basis,
        ))

    monthly_volume = (state.get("cost_volume_estimate") or {}).get("base")
    days_claim = getattr(state.get("finance_inputs"), "operating_days_per_month", None)
    operating_days = (
        int(days_claim.value)
        if isinstance(days_claim, NumericClaim) and days_claim.value.is_integer()
        else 30
    )
    daily_sales = (
        float(monthly_volume) / operating_days
        if isinstance(monthly_volume, (int, float)) and monthly_volume > 0
        else 8.0
    )
    assumptions: dict[str, object] = {
        "area_sqft": {
            "value": area,
            "label": "planning_assumption" if "Planning assumption:" in area_basis else "estimate",
            "basis": area_basis,
        },
        "monthly_rent": {
            "value": float(base_rent),
            "label": "estimate",
            "basis": next((
                str(item.get("basis", ""))
                for item in normalized
                if item.get("frequency") == "monthly"
                and re.search(r"\brent\b", str(item.get("category", "")).casefold())
            ), "Planning assumption: rent estimate; confirm with a local quote."),
        },
        "rent_per_sqft_month": float(base_rent) / area if area > 0 else 0,
        "staff_count": {
            "value": staff_count,
            "label": "planning_assumption",
            "basis": "Estimated paid staff count; founder/owner labor is excluded unless separately budgeted.",
        },
        "salary_per_staff_month": salary_per_staff,
        "daily_sales": {
            "value": daily_sales,
            "label": "planning_assumption",
            "basis": (
                str((state.get("cost_volume_estimate") or {}).get("basis", ""))
                or "Planning assumption: 8 sales per operating day; not customer evidence. Validate with a local pilot."
            ),
        },
        "operating_days_per_month": operating_days,
        "other_fixed_monthly": max(
            0.0,
            sum(
                float(item.get("base", 0) or 0)
                for item in normalized
                if item.get("frequency") == "monthly"
                and not re.search(r"\brent\b", str(item.get("category", "")).casefold())
                and not re.search(r"\b(?:salary|payroll|staff|employee|wage)\b",
                                  " ".join(str(item.get(name, "")) for name in ("category", "item")), re.I)
            ),
        ),
        "working_capital_months": 6,
        "contingency_rate": 0.12,
        "owner_pay_included": any(
            owner_pay_pattern.search(
                " ".join(str(item.get(name, "")) for name in ("category", "item"))
            )
            for item in normalized
        ),
        "price_recommendations": [],
        "price_sources": [],
    }
    return normalized, assumptions


def _attach_scenarios_and_decision(
    state: GraphState,
    result: dict[str, object],
) -> dict[str, object]:
    raw_benchmarks = state.get("cost_benchmarks") or []
    plan = state.get("plan")
    product = state.get("product")
    intake = state.get("intake")
    is_flower_shop = _is_flower_shop_state(state)
    currency = plan.currency if plan is not None else "INR"
    revenue_model = plan.revenue_model if plan is not None else "other"
    finance_inputs = state.get("finance_inputs")
    price_claim = (
        getattr(finance_inputs, "price_per_unit", None)
        or getattr(finance_inputs, "price", None)
    )
    price_unit = (
        price_claim.unit.strip()
        if isinstance(price_claim, NumericClaim) and price_claim.unit
        else ""
    )
    planned_unit = (
        plan.revenue_unit.strip()
        if plan is not None and plan.revenue_unit.strip()
        else ""
    )
    if revenue_model == "subscription":
        unit = "active paying account"
    elif revenue_model == "services":
        unit = (
            planned_unit
            if planned_unit and not re.search(r"\b(?:unit|customer|account)\b", planned_unit, re.I)
            else "completed service visit"
        )
    elif revenue_model == "transactional" and re.search(
        r"\b(?:two|2)\s+people\b",
        price_unit,
        re.IGNORECASE,
    ):
        unit = "two-person order"
    elif revenue_model == "transactional" and planned_unit:
        unit = planned_unit
    else:
        unit = planned_unit or "unit"
    benchmark_dicts: list[dict[str, object]] = [
        item.model_dump() if hasattr(item, "model_dump") else dict(item)
        for item in raw_benchmarks
    ]
    price_override: float | None = None
    price_label = "estimate"
    price_basis = ""
    price_evidence_id: str | None = None
    price_url: str | None = None
    if intake is not None and intake.expected_price is not None:
        price_override = intake.expected_price
        price_label = "founder_input"
        price_basis = f"Founder intake expected_price: {currency} {_format_intake_number(intake.expected_price)}"
    elif (
        product is not None
        and product.pricing_hypothesis.amount.value > 0
        and product.pricing_hypothesis.amount.tag
        in {"founder_input", "user_input", "evidence"}
        and not (
            product.pricing_hypothesis.amount.basis
            and product.pricing_hypothesis.amount.basis.startswith("Placeholder only;")
        )
    ):
        price_override = product.pricing_hypothesis.amount.value
        raw_tag = product.pricing_hypothesis.amount.tag
        price_label = (
            "founder_input" if raw_tag in {"founder_input", "user_input"}
            else "sourced" if raw_tag == "evidence"
            else "estimate"
        )
        price_basis = product.pricing_hypothesis.amount.basis or ""
        if raw_tag == "evidence":
            price_evidence_id = product.pricing_hypothesis.amount.evidence_id
            source = next(
                (
                    item
                    for item in state.get("evidence", [])
                    if item.id == price_evidence_id and item.status == "ok"
                ),
                None,
            )
            price_url = source.url if source is not None else None

    flower_price_points = (
        _exclude_flower_price_outliers(_flower_price_points(state))
        if is_flower_shop
        else []
    )
    flower_market_prices = [float(item["price"]) for item in flower_price_points]
    flower_market_price = median(flower_market_prices) if len(flower_market_prices) >= 3 else None
    if is_flower_shop and price_override is None:
        if flower_market_price is not None:
            price_override = float(flower_market_price)
            price_label = "estimate"
            price_basis = (
                f"Calculated median of {len(flower_market_prices)} local direct-competitor "
                "prices for comparable flower products. These are secondary-research "
                "benchmarks, not customer willingness-to-pay validation."
            )
        elif (
            product is not None
            and product.pricing_hypothesis.amount.value > 0
            and not (
                product.pricing_hypothesis.amount.basis
                and product.pricing_hypothesis.amount.basis.startswith("Placeholder only;")
            )
        ):
            price_override = product.pricing_hypothesis.amount.value
            price_label = "estimate"
            price_basis = (
                "Planning assumption: "
                + (product.pricing_hypothesis.amount.basis or "product-plan price hypothesis")
                + " No three comparable local prices were available."
            )
        else:
            price_override = 499.0
            price_label = "estimate"
            price_basis = (
                "Planning assumption: INR 499 for an everyday bouquet where fewer than "
                "three comparable local competitor prices were available. Test against "
                "local bouquets and customer willingness to pay before launch."
            )
    planning_assumptions: dict[str, object] = {}
    if is_flower_shop:
        benchmark_dicts, planning_assumptions = _flower_planning_inputs(
            state,
            benchmark_dicts,
            price_override if price_override is not None and price_override > 0 else 499.0,
        )

    vol_est = dict(state.get("cost_volume_estimate") or {})
    operating_days_for_volume = 26
    if is_flower_shop:
        volume_defaults = {
            "conservative": 5.0,
            "base": 8.0,
            "optimistic": 12.0,
        }
        demand_defaults = {
            "conservative": 6.0,
            "base": 10.0,
            "optimistic": 16.0,
        }
        capacity_defaults = {
            "conservative": 15.0,
            "base": 20.0,
            "optimistic": 25.0,
        }
        for scenario, daily in volume_defaults.items():
            if not isinstance(vol_est.get(scenario), (int, float)) or vol_est[scenario] <= 0:
                vol_est[scenario] = daily * operating_days_for_volume
            demand_key = f"reachable_demand_{scenario}"
            if not isinstance(vol_est.get(demand_key), (int, float)) or vol_est[demand_key] <= 0:
                vol_est[demand_key] = demand_defaults[scenario] * operating_days_for_volume
            capacity_key = f"capacity_{scenario}"
            if not isinstance(vol_est.get(capacity_key), (int, float)) or vol_est[capacity_key] <= 0:
                vol_est[capacity_key] = capacity_defaults[scenario] * operating_days_for_volume
        if not isinstance(vol_est.get("basis"), str) or not vol_est["basis"].strip():
            vol_est["basis"] = (
                "Planning assumption: 5/8/12 bouquet sales per 26 operating days "
                "by scenario; not customer evidence. Validate demand with a paid local pilot."
            )
        if not isinstance(vol_est.get("reachable_demand_basis"), str) or not vol_est["reachable_demand_basis"].strip():
            vol_est["reachable_demand_basis"] = (
                "Planning assumption: reachable daily demand must be validated through local inquiries and paid orders."
            )
        if not isinstance(vol_est.get("capacity_basis"), str) or not vol_est["capacity_basis"].strip():
            vol_est["capacity_basis"] = (
                "Planning assumption: capacity for 15/20/25 daily orders under a small-shop staffing plan; confirm with a timed workflow test."
            )
        cap_notes: list[str] = []
        for scenario in ("conservative", "base", "optimistic"):
            requested = vol_est.get(scenario)
            demand = vol_est.get(f"reachable_demand_{scenario}")
            capacity = vol_est.get(f"capacity_{scenario}")
            if all(
                isinstance(value, (int, float)) and not isinstance(value, bool)
                for value in (requested, demand, capacity)
            ):
                limit = min(float(demand), float(capacity))
                if float(requested) > limit:
                    vol_est[f"requested_volume_{scenario}"] = float(requested)
                    vol_est[scenario] = limit
                    cap_notes.append(
                        f"{scenario.capitalize()} requested volume {float(requested):g} "
                        f"was capped at {limit:g}, the lower reachable-demand or capacity estimate."
                    )
        if cap_notes:
            vol_est["basis"] = (
                str(vol_est.get("basis", "")).strip()
                + " "
                + " ".join(cap_notes)
            ).strip()

    def volume_value(name: str) -> float | None:
        value = vol_est.get(name)
        return (
            float(value)
            if isinstance(value, (int, float)) and not isinstance(value, bool)
            else None
        )

    has_reachable_capacity_research = any(
        vol_est.get(name) is not None
        for name in (
            "reachable_demand_conservative",
            "reachable_demand_base",
            "reachable_demand_optimistic",
            "capacity_conservative",
            "capacity_base",
            "capacity_optimistic",
        )
    )

    operating_days_claim = getattr(
        finance_inputs,
        "operating_days_per_month",
        None,
    )
    if (
        isinstance(operating_days_claim, NumericClaim)
        and operating_days_claim.value >= 1
        and operating_days_claim.value.is_integer()
    ):
        operating_days = int(operating_days_claim.value)
        operating_days_basis = operating_days_claim.basis or "Founder or source input."
    elif is_flower_shop:
        operating_days = 26
        operating_days_basis = (
            "Planning assumption of 26 operating days per month for a neighbourhood "
            "flower shop; confirm the actual schedule."
        )
    elif revenue_model == "subscription":
        operating_days = 30
        operating_days_basis = (
            "Not used for recurring-account break-even; daily break-even is not applicable."
        )
    elif revenue_model == "services" or (
        plan is not None and plan.venture_type == "offline"
    ):
        operating_days = 26
        operating_days_basis = (
            "Planning assumption of 26 operating days per month; confirm the actual schedule."
        )
    else:
        operating_days = 30
        operating_days_basis = (
            "Planning assumption of 30 operating days per month; confirm the actual schedule."
        )
    planning_assumptions["operating_days_per_month"] = operating_days
    try:
        scenario_model = calculate_scenario_model(
            benchmark_dicts,
            revenue_model=revenue_model,
            currency=currency,
            unit=unit,
            price_override=price_override,
            price_label=price_label,
            price_basis=price_basis,
            price_evidence_id=price_evidence_id,
            price_url=price_url,
            monthly_volume_conservative=volume_value("conservative"),
            monthly_volume_base=volume_value("base"),
            monthly_volume_optimistic=volume_value("optimistic"),
            volume_basis=str(vol_est.get("basis", "")),
            reachable_demand_conservative=volume_value(
                "reachable_demand_conservative"
            ),
            reachable_demand_base=volume_value("reachable_demand_base"),
            reachable_demand_optimistic=volume_value(
                "reachable_demand_optimistic"
            ),
            capacity_conservative=volume_value("capacity_conservative"),
            capacity_base=volume_value("capacity_base"),
            capacity_optimistic=volume_value("capacity_optimistic"),
            require_reachable_capacity=(
                not is_flower_shop
                and revenue_model == "transactional"
                and has_reachable_capacity_research
            ),
            require_evidence_based_price=False,
            reachable_demand_basis=str(
                vol_est.get("reachable_demand_basis", "")
            ),
            capacity_basis=str(vol_est.get("capacity_basis", "")),
            required_variable_cost_components=(
                (
                    "flowers",
                    "wastage",
                    "packaging",
                    "delivery",
                    "payment fees",
                )
                if is_flower_shop
                else ()
            ),
            operating_days_per_month=operating_days,
            operating_days_basis=operating_days_basis,
        )
    except (TypeError, ValueError) as exc:
        reason = f"Scenario inputs are invalid: {exc}"
        model = dict(result.get("finance_model") or {})
        model.update({
            "scenario_status": "invalid_inputs",
            "scenario_missing_inputs": [],
            "scenario_validation_issues": [reason],
            "owner_decision": {
                "status": "invalid_inputs",
                "verdict": "VALIDATE FIRST",
                "reasons": [reason],
                "missing_inputs": [],
                "max_commit_now": None,
                "staged_spending": [],
                "funding_options": {},
            },
        })
        issues = list(result.get("issues") or [])
        issues.append(Issue(
            target_node="finance",
            severity="warning",
            message=reason,
        ))
        return {
            **result,
            "finance_model": model,
            "owner_decision": model["owner_decision"],
            "node_status": {"finance": "degraded"},
            "node_reasons": {"finance": reason},
            "issues": issues,
        }
    owner_decision = build_owner_decision(
        scenario_model,
        funds_available=intake.funds_available if intake is not None else None,
        founder_budget=intake.budget if intake is not None else None,
        currency=currency,
    )

    model = dict(result.get("finance_model") or {})
    model["scenarios"] = scenario_model["scenarios"]
    if is_flower_shop:
        for scenario in ("conservative", "base", "optimistic"):
            requested_volume = vol_est.get(f"requested_volume_{scenario}")
            scenario_output = model["scenarios"].get(scenario)
            if (
                isinstance(scenario_output, dict)
                and isinstance(requested_volume, (int, float))
            ):
                scenario_output["requested_monthly_volume"] = round(
                    float(requested_volume),
                    1,
                )
                scenario_output["volume_validation_status"] = (
                    "capped_to_reachable_demand_or_capacity"
                )
    model["scenario_definitions"] = scenario_model["scenario_definitions"]
    model["payback_method"] = scenario_model["payback_method"]
    model["benchmark_summary"] = scenario_model["benchmark_summary"]
    model["industry_benchmarks"] = scenario_model["industry_benchmarks"]
    model["ramp_up_basis"] = scenario_model["ramp_up_basis"]
    model["scenario_status"] = scenario_model["status"]
    model["scenario_missing_inputs"] = scenario_model["missing_inputs"]
    model["scenario_validation_issues"] = scenario_model["validation_issues"]
    model["model_type"] = scenario_model["model_type"]
    model["currency"] = currency
    model["unit"] = unit
    model["owner_decision"] = owner_decision
    base_scenario = scenario_model["scenarios"].get("base", {})
    if isinstance(base_scenario, dict):
        model["owner_pay_status"] = base_scenario.get("owner_pay_status")
        model["owner_pay_basis"] = base_scenario.get("owner_pay_basis")
    if is_flower_shop and isinstance(base_scenario, dict):
        base_price = base_scenario.get("selling_price")
        base_variable_cost = base_scenario.get("variable_cost_per_unit")
        base_margin = base_scenario.get("contribution_per_unit")
        variable_percent = base_scenario.get("variable_cost_percent")
        if isinstance(base_price, (int, float)) and base_price > 0:
            planning_assumptions["price_per_sale"] = {
                "value": float(base_price),
                "label": (
                    "secondary_research_median"
                    if flower_market_price is not None and price_label == "estimate"
                    else "founder_input"
                    if price_label == "founder_input"
                    else "planning_assumption"
                ),
                "basis": price_basis,
            }
        if isinstance(base_scenario.get("monthly_volume"), (int, float)):
            planning_assumptions["daily_sales"] = {
                "value": round(
                    float(base_scenario["monthly_volume"]) / operating_days,
                    2,
                ),
                "label": "planning_assumption",
                "basis": str(base_scenario.get("monthly_volume_basis") or vol_est.get("basis") or ""),
            }
        base_startup = base_scenario.get("startup_investment", {})
        capex_items = (
            base_startup.get("items", [])
            if isinstance(base_startup, dict)
            else []
        )
        deposit_amount = 0.0
        fitout_amount = 0.0
        capex_subtotal = (
            float(base_startup.get("capex_subtotal") or 0)
            if isinstance(base_startup, dict)
            else 0.0
        )
        if isinstance(capex_items, list):
            for capex_item in capex_items:
                if not isinstance(capex_item, dict):
                    continue
                label = " ".join((
                    str(capex_item.get("category", "")),
                    str(capex_item.get("item", "")),
                )).casefold()
                amount = float(capex_item.get("amount") or 0)
                if re.search(r"\b(?:deposit|security)\b", label):
                    deposit_amount += amount
                elif re.search(r"\b(?:fit.?out|interior|display|shelving)\b", label):
                    fitout_amount += amount
        area_assumption = planning_assumptions.get("area_sqft", {})
        area_value = (
            float(area_assumption.get("value") or 0)
            if isinstance(area_assumption, dict)
            else 0.0
        )
        rent_assumption = planning_assumptions.get("monthly_rent", {})
        rent_value = (
            float(rent_assumption.get("value") or 0)
            if isinstance(rent_assumption, dict)
            else 0.0
        )
        planning_assumptions["rental_deposit_months"] = (
            deposit_amount / rent_value if rent_value > 0 else 0.0
        )
        planning_assumptions["fitout_cost_per_sqft"] = (
            fitout_amount / area_value if area_value > 0 else 0.0
        )
        planning_assumptions["other_setup_cost"] = max(
            0.0,
            capex_subtotal - deposit_amount - fitout_amount,
        )

        if (
            isinstance(base_price, (int, float))
            and base_price > 0
            and isinstance(base_variable_cost, (int, float))
            and isinstance(base_margin, (int, float))
        ):
            margin_percent = (
                float(variable_percent)
                if isinstance(variable_percent, (int, float))
                else None
            )
            market_range = (
                [min(flower_market_prices), max(flower_market_prices)]
                if len(flower_market_prices) >= 3
                else None
            )
            source_basis = (
                f"Calculated median from {len(flower_market_prices)} local direct-competitor "
                "prices. Sources are secondary research, not paid customer validation."
                if market_range is not None
                else (
                    "Planning assumption because fewer than three comparable local "
                    "competitor prices were available; test before launch."
                )
            )
            products = (
                ("Everyday bouquet", float(base_price), float(base_variable_cost), source_basis, market_range),
                (
                    "Premium bouquet",
                    round(float(base_price) * 1.8 / 50) * 50,
                    round(float(base_price) * 1.8 * (margin_percent or 65.0) / 100, 2),
                    "Planning assumption: priced at 1.8 times the everyday bouquet; validate with local premium-product quotes and customer tests.",
                    None,
                ),
                (
                    "Event decor",
                    round(float(base_price) * 20 / 500) * 500,
                    round(float(base_price) * 20 * 0.65, 2),
                    "Planning assumption: small event package at 20 times the everyday bouquet price; event labor, delivery, and materials need a separate quote.",
                    None,
                ),
            )
            price_recommendations = []
            for name, suggested, variable_cost, basis, comparable_range in products:
                if suggested <= 0:
                    continue
                contribution = suggested - variable_cost
                contribution_pct = contribution / suggested * 100
                margin_note = (
                    "Below the 40% planning gross-margin target; review supplier costs or test a different product/price."
                    if contribution_pct < 40
                    else "At or above the 40% planning gross-margin target; confirm with actual orders and supplier invoices."
                )
                price_recommendations.append({
                    "product": name,
                    "unit": "per order",
                    "suggested_price": round(suggested, 2),
                    "label": "Suggested price: test before launch",
                    "market_range": comparable_range,
                    "market_range_basis": (
                        "Observed competitor price points; range does not represent customer willingness to pay."
                        if comparable_range is not None
                        else "Not enough comparable local prices to establish a market range."
                    ),
                    "variable_cost_per_order": round(variable_cost, 2),
                    "margin_per_order": round(contribution, 2),
                    "margin_percent": round(contribution_pct, 2),
                    "margin_check": margin_note,
                    "basis": basis,
                    "sources": flower_price_points if name == "Everyday bouquet" else [],
                })
            planning_assumptions["price_recommendations"] = price_recommendations
            planning_assumptions["price_sources"] = flower_price_points
            planning_assumptions["variable_cost_per_sale"] = {
                "value": float(base_variable_cost),
                "label": str(base_scenario.get("variable_cost_label") or "estimate"),
                "basis": str(base_scenario.get("variable_cost_basis") or ""),
            }
            planning_assumptions["monthly_fixed_costs"] = {
                "value": float(base_scenario.get("monthly_fixed_costs") or 0),
                "label": "estimate",
                "basis": "Sum of itemized monthly premises, paid staff, utilities, and marketing costs.",
            }
        planning_assumptions["owner_pay_included"] = bool(
            base_scenario.get("owner_pay_included")
        )
        planning_assumptions["owner_pay_basis"] = str(
            base_scenario.get("owner_pay_basis") or
            "Owner pay is excluded unless a separate owner compensation line is shown."
        )
        model["planning_assumptions"] = planning_assumptions
    if scenario_model["status"] != "ready":
        direct_status = model.get("status")
        if (
            not is_flower_shop
            and direct_status in {"ready", "underfunded"}
        ):
            # Preserve a complete legacy/unit result while exposing scenario
            # detail as incomplete. This supports existing direct-intake models.
            result = {
                **result,
                "node_status": {"finance": "ok" if direct_status == "ready" else "degraded"},
                "node_reasons": (
                    {}
                    if direct_status == "ready"
                    else {"finance": "Available capital is below initial investment."}
                ),
            }
        else:
            model["status"] = scenario_model["status"]
            existing_reasons = result.get("node_reasons", {})
            existing_finance_reason = (
                existing_reasons.get("finance")
                if isinstance(existing_reasons, dict)
                else None
            )
            result = {
                **result,
                "node_status": {"finance": "degraded"},
                "node_reasons": {
                    "finance": (
                        existing_finance_reason
                        if isinstance(existing_finance_reason, str)
                        and "(HTTP 429)" in existing_finance_reason
                        else (
                            "; ".join(scenario_model["validation_issues"])
                            if scenario_model["validation_issues"]
                            else "Scenario model is missing required inputs: "
                            + ", ".join(scenario_model["missing_inputs"])
                        )
                    )
                },
            }
    elif model.get("status") == "insufficient_data" or revenue_model == "other":
        base_inv = (
            scenario_model["scenarios"]["base"]["startup_investment"]["total_investment_required"]
        )
        model["fallback_calculator_used"] = True
        model["model_type"] = scenario_model["model_type"]
        if (
            scenario_model["status"] == "ready"
            and intake is not None
            and intake.funds_available is not None
            and base_inv is not None
            and intake.funds_available < base_inv
        ):
            model["status"] = "underfunded"
        else:
            model["status"] = scenario_model["status"]
        if model["status"] in {"ready", "underfunded"}:
            result = {
                **result,
                "node_status": {"finance": "ok"},
                "node_reasons": {},
            }
        else:
            result = {
                **result,
                "node_status": {"finance": "degraded"},
                "node_reasons": {
                    "finance": "Scenario model is missing required inputs: "
                    + ", ".join(scenario_model["missing_inputs"])
                },
            }
    result = {
        **result,
        "finance_model": model,
        "owner_decision": owner_decision,
    }
    product = state.get("product")
    if product is not None:
        base_scenario = scenario_model["scenarios"].get("base", {})
        fixed_items = base_scenario.get("fixed_cost_items", [])
        marketing_items = [
            item for item in fixed_items
            if isinstance(item, dict)
            and any(
                label in str(item.get("category", "")).casefold()
                for label in ("marketing", "advertising", "ad_cost")
            )
        ]
        amount_values = [
            item.get("amount")
            for item in marketing_items
            if isinstance(item.get("amount"), (int, float))
            and not isinstance(item.get("amount"), bool)
        ]
        if amount_values:
            budget = MarketingBudget(
                amount=round(sum(amount_values), 2),
                currency=currency,
                label="calculated",
                basis=(
                    "Sum of base-scenario monthly marketing and advertising "
                    "fixed-cost items used by finance."
                ),
                formula=(
                    "sum(base-scenario fixed-cost item amounts where category "
                    "is marketing or advertising)"
                ),
                evidence_ids=list(dict.fromkeys(
                    str(item["evidence_id"])
                    for item in marketing_items
                    if item.get("evidence_id")
                )),
                source_urls=list(dict.fromkeys(
                    str(item["url"])
                    for item in marketing_items
                    if item.get("url")
                )),
            )
        else:
            budget = MarketingBudget(
                currency=currency,
                label="not_estimated",
                basis=(
                    "No monthly marketing benchmark was included in the "
                    "finance model, so it is not included in fixed costs."
                ),
            )
        strategy = product.marketing_strategy
        acquisition_claim = strategy.expected_acquisition_cost
        acquisition_value = base_scenario.get(
            "expected_acquisition_cost_per_new_customer",
        )
        acquisition_label = base_scenario.get("acquisition_cost_label")
        acquisition_evidence_id = base_scenario.get("acquisition_cost_evidence_id")
        acquisition_basis = str(
            base_scenario.get("acquisition_cost_basis") or ""
        ).strip()
        if (
            isinstance(acquisition_value, (int, float))
            and not isinstance(acquisition_value, bool)
            and acquisition_basis
            and (
                acquisition_claim is None
                or acquisition_claim.tag == "assumption"
            )
        ):
            claim_tag = (
                "evidence"
                if acquisition_label == "sourced" and acquisition_evidence_id
                else "founder_input"
                if acquisition_label == "founder_input"
                else "assumption"
            )
            acquisition_claim = NumericClaim(
                value=float(acquisition_value),
                tag=claim_tag,
                evidence_id=(
                    str(acquisition_evidence_id)
                    if claim_tag == "evidence"
                    else None
                ),
                basis=acquisition_basis,
                unit="per newly acquired paying customer",
                currency=currency,
            )
        acquisition_note = (
            acquisition_claim.basis
            if acquisition_claim is not None and acquisition_claim.basis
            else "Not estimated: no source-backed benchmark or new-customer acquisition target was supplied."
        )
        open_questions = [
            item for item in strategy.open_questions
            if "expected acquisition cost" not in item.casefold()
        ]
        if acquisition_claim is None:
            open_questions.append(
                "Measure marketing spend per new paying customer during the launch pilot."
            )
        product = product.model_copy(update={
            "marketing_strategy": product.marketing_strategy.model_copy(update={
                "monthly_budget": budget,
                "expected_acquisition_cost": acquisition_claim,
                "expected_acquisition_cost_basis": acquisition_note,
                "open_questions": list(dict.fromkeys(open_questions)),
            }),
        })
        result["product"] = product
    return result


async def finance_node(
    state: GraphState,
    llm_call: LLMCall,
) -> dict[str, object]:
    try:
        result = await _finance_node_impl(state, llm_call)
        return _attach_scenarios_and_decision(state, result)
    except Exception as exc:
        reason = node_failure_reason("finance", exc)
        currency = state.get("plan").currency if state.get("plan") else "INR"
        if _uses_unit_economics_model(state):
            plan = state.get("plan")
            result = _unit_missing_result(
                state,
                currency,
                plan.revenue_model if plan is not None else "other",
                reason=reason,
            )
            result["node_status"] = {"finance": "failed"}
            return _attach_scenarios_and_decision(state, result)
        return _attach_scenarios_and_decision(state, {
            "finance_inputs": None,
            "finance_model": {},
            "finance_placeholders": _placeholder_values(
                product=state.get("product"),
            ),
            "finance_placeholder_fields": list(_FINANCE_FIELDS),
            "node_status": {"finance": "failed"},
            "node_reasons": {"finance": reason},
            "issues": [Issue(
                target_node="finance",
                severity="warning",
                message=f"Finance node failed safely ({reason}).",
            )],
        })
