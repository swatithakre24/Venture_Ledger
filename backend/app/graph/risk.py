import logging
import re

from app.core_logic.checks import evidence_supports_text
from app.core_logic.state import Evidence, Issue
from app.graph.common import LLMCall, call_model, node_failure_reason
from app.graph.market import _verify_cost_benchmarks
from app.graph.schemas import Risk, RiskExposure, RiskRegister
from app.graph.state import GraphState
from app.llm_budget import prompt_user_text

logger = logging.getLogger(__name__)

SYSTEM = (
    "Return 8 to 10 concise material risks covering location, demand, competition, "
    "regulation, operations, cash, and risks customers may experience. Include a "
    "separate local_reason, early_warning_sign, mitigation, and mitigation_cost "
    "for every risk. Use only the fixed risk categories: location, market, competition, "
    "regulatory, technical, financial, operational, or customer. Classify demand risks "
    "as market, not demand. Likelihood and impact are "
    "screening estimates from 1 to 5, not observed probabilities; state rating_basis. "
    "Cite exact successful evidence ids or mark the risk as an assumption. A numeric "
    "mitigation cost must be a low/base/high range with currency and basis, or a "
    "sourced range with evidence_id and URL. If no defensible cost is available, leave "
    "mitigation_cost null and state that it is not estimated. Search results about "
    "licences or rules are not legal advice; label unsourced local requirements "
    "'verify with a local adviser'. Do not calculate risk exposure."
)
_AUTHORITY_OR_LAW = re.compile(
    r"\b[A-Z]{2,}\b|\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,5}\s+"
    r"(?:Act|Regulation|Authority|Commission|Corporation|Bank))\b"
)
_EXPLICIT_ASSUMPTION = re.compile(
    r"\b(?:assumption|assumed|hypothetical|not verified)\b",
    re.IGNORECASE,
)

_RISK_COVERAGE: tuple[Risk, ...] = (
    Risk(
        description="The selected site may be unaffordable, inaccessible, or unsuitable.",
        category="location",
        likelihood=3,
        impact=4,
        local_reason="Local lease terms, access, and premises suitability are not confirmed.",
        early_warning_sign="Site checks fail or quoted lease costs exceed the budget.",
        mitigation="Compare premises and verify lease, access, and fit-out terms before commitment.",
        mitigation_cost_note="Not estimated; obtain local rent, legal, and fit-out quotes.",
        rating_basis="Initial screening estimate; validate against local site evidence.",
        assumption=True,
    ),
    Risk(
        description="Insufficient demand may prevent the venture reaching sustainable sales.",
        category="market",
        likelihood=3,
        impact=5,
        local_reason="Demand from the stated target segment in the launch geography is unproven.",
        early_warning_sign="Few qualified prospects accept a paid pilot or stated price.",
        mitigation="Run interviews and a paid pilot with pre-set proceed/stop thresholds.",
        mitigation_cost_note="Not estimated; use the finance-linked pilot budget when available.",
        rating_basis="Initial screening estimate; no primary demand test was supplied.",
        assumption=True,
    ),
    Risk(
        description="Alternatives may win customers on price, convenience, or trust.",
        category="competition",
        likelihood=3,
        impact=4,
        local_reason="Local competitors and substitutes need direct comparison with the offer.",
        early_warning_sign="Prospects choose an alternative after seeing the offer.",
        mitigation="Interview switchers and test one differentiator against named alternatives.",
        mitigation_cost_note="Not estimated; test within the finance-linked marketing budget.",
        rating_basis="Initial screening estimate; validate competitor overlap and buyer choice.",
        assumption=True,
    ),
    Risk(
        description="Unconfirmed permits or operating rules may delay launch or cause penalties.",
        category="regulatory",
        likelihood=3,
        impact=5,
        local_reason="Requirements depend on the exact activity, premises, and jurisdiction.",
        early_warning_sign="A required permit, inspection, or written approval is unresolved.",
        mitigation="Confirm applicable rules with the authority or a qualified local adviser before launch.",
        mitigation_cost_note="Not estimated; verify with a local adviser.",
        rating_basis="Initial screening estimate; legal applicability is not established.",
        assumption=True,
    ),
    Risk(
        description="Supplier, staffing, or delivery failures may disrupt customer service.",
        category="operational",
        likelihood=3,
        impact=4,
        local_reason="Local supplier capacity and operating readiness are not yet evidenced.",
        early_warning_sign="Missed service targets, stockouts, or repeated cancellations.",
        mitigation="Pilot the delivery workflow and qualify backup suppliers before scaling.",
        mitigation_cost_note="Not estimated; request local supplier and staffing quotes.",
        rating_basis="Initial screening estimate; operating capacity is unverified.",
        assumption=True,
    ),
    Risk(
        description="Setup costs and cash burn may exceed available capital.",
        category="financial",
        likelihood=3,
        impact=5,
        local_reason="Local costs and available funds must be reconciled before commitment.",
        early_warning_sign="Quotes exceed the scenario budget or cash falls below the next-stage need.",
        mitigation="Stage commitments and refresh the cash plan with verified quotes.",
        mitigation_cost_note="Not estimated; use finance scenarios and obtain actual quotes.",
        rating_basis="Initial screening estimate; cost and funding inputs may be incomplete.",
        assumption=True,
    ),
    Risk(
        description="Customers may face unclear terms, inconsistent quality, or unresolved complaints.",
        category="customer",
        likelihood=3,
        impact=4,
        local_reason="Customer-facing terms and service protections are not yet validated.",
        early_warning_sign="Repeat complaints, refund requests, or negative pilot feedback.",
        mitigation="Publish clear terms and complaint handling; test service quality before launch.",
        mitigation_cost_note="Not estimated; include only costs supported by the operating plan.",
        rating_basis="Initial screening estimate; no customer-protection audit was supplied.",
        assumption=True,
    ),
    Risk(
        description="Demand growth may exceed the venture's ability to maintain service quality.",
        category="operational",
        likelihood=2,
        impact=4,
        local_reason="Capacity and quality controls have not been tested at pilot volume.",
        early_warning_sign="Wait times, defects, or service complaints rise as volume grows.",
        mitigation="Set capacity limits and expand only after service-quality measures hold.",
        mitigation_cost_note="Not estimated; validate with a small operating pilot.",
        rating_basis="Initial screening estimate; capacity assumptions are untested.",
        assumption=True,
    ),
)


def _named_authorities(text: str) -> set[str]:
    return {
        match.group(0).casefold()
        for match in _AUTHORITY_OR_LAW.finditer(text)
    }


def _risk_place(state: GraphState) -> str:
    plan = state.get("plan")
    if plan is None:
        return "the launch geography"
    location = ", ".join(
        value for value in (plan.locality, plan.city, plan.country)
        if value
    )
    return location or plan.geography or "the launch geography"


def _calibrate_regulatory_flag(
    register: RiskRegister,
    successful_evidence: list[Evidence],
) -> tuple[RiskRegister, bool]:
    if not register.regulatory_flag:
        return register.model_copy(update={
            "regulatory_notes": "not assessed from evidence",
        }), False

    regulatory_risks = [
        risk for risk in register.risks
        if risk.category == "regulatory"
    ]
    names = _named_authorities(register.regulatory_notes)
    cited_ids = {
        evidence_id
        for risk in regulatory_risks
        for evidence_id in risk.evidence_ids
    }
    successful_by_id = {
        item.id: item for item in successful_evidence
    }
    evidence_supported = any(
        name in successful_by_id[evidence_id].snippet.casefold()
        for name in names
        for evidence_id in cited_ids
        if evidence_id in successful_by_id
    )
    explicitly_assumed = (
        bool(regulatory_risks)
        and any(risk.assumption for risk in regulatory_risks)
        and bool(_EXPLICIT_ASSUMPTION.search(register.regulatory_notes))
        and bool(names)
    )
    if evidence_supported or explicitly_assumed:
        return register, False
    return register.model_copy(update={
        "regulatory_flag": False,
        "regulatory_notes": "not assessed from evidence",
    }), True


def _ensure_risk_coverage(
    register: RiskRegister,
    state: GraphState,
) -> tuple[RiskRegister, int]:
    risks = list(register.risks[:10])
    fallback_count = 0
    place = _risk_place(state)
    for template in _RISK_COVERAGE:
        has_category = any(
            item.category == template.category for item in risks
        )
        needs_second_operational = (
            template.description.startswith("Demand growth")
            and sum(item.category == "operational" for item in risks) < 2
        )
        if has_category and not needs_second_operational:
            continue
        if len(risks) >= 10:
            counts = {
                category: sum(item.category == category for item in risks)
                for category in {item.category for item in risks}
            }
            removable = next(
                (
                    index for index in range(len(risks) - 1, -1, -1)
                    if counts[risks[index].category] > 1
                ),
                None,
            )
            if removable is None:
                continue
            risks.pop(removable)
        risks.append(template.model_copy(update={
            "local_reason": f"{template.local_reason} Launch area: {place}.",
        }))
        fallback_count += 1

    if len(risks) < 8:
        missing = [
            template for template in _RISK_COVERAGE
            if template.description not in {
                risk.description for risk in risks
            }
        ]
        remaining = max(0, 10 - len(risks))
        risks.extend(missing[:remaining])
        fallback_count += min(len(missing), remaining)
        risks = risks[:10]
    updated = register.model_copy(update={"risks": risks[:10]})
    return updated, fallback_count


async def risk_node(
    state: GraphState,
    llm_call: LLMCall,
) -> dict[str, object]:
    try:
        plan = state.get("plan")
        market = state.get("market")
        product = state.get("product")
        register = await call_model(
            llm_call,
            RiskRegister,
            SYSTEM,
            prompt_user_text(
                "Assess market, product, competition, financial and operational risks concisely.",
                # Risk needs the category/geography, short market summary, competitor
                # names, and product positioning/features; omit full upstream objects.
                upstream={
                    "plan": ({
                        "category": plan.category,
                        "geography": plan.geography,
                        "target_customer": plan.target_customer,
                    } if plan else None),
                    "market_summary": market.summary if market else None,
                    "competitor_names": [
                        item.name for item in state.get("competitors", [])
                    ],
                    "product": ({
                        "positioning": product.positioning,
                        "ideal_customer": product.ideal_customer,
                        "must_have": product.mvp_features.must_have,
                    } if product else None),
                    "founder_capital": (
                        {
                            "budget": state["intake"].budget,
                            "funds_available": state["intake"].funds_available,
                        }
                        if state.get("intake") is not None
                        else None
                    ),
                    "local_costs": [
                        {
                            "category": item.category,
                            "item": item.item,
                            "low": item.low,
                            "base": item.base,
                            "high": item.high,
                            "currency": item.currency,
                            "label": item.label,
                            "basis": item.basis,
                            "evidence_id": item.evidence_id,
                        }
                        for item in state.get("cost_benchmarks", [])[:10]
                    ],
                },
                evidence=[
                    item for item in state.get("evidence", [])
                    if item.status == "ok"
                ],
                keywords=[
                    plan.category if plan else "",
                    market.summary if market else "",
                    product.positioning if product else "",
                ],
            ),
        )
        register, fallback_count = _ensure_risk_coverage(register, state)
        successful_evidence = [
            item for item in state.get("evidence", [])
            if item.status == "ok"
        ]
        successful_ids = {item.id for item in successful_evidence}
        plan = state.get("plan")
        place = _risk_place(state)
        currency = plan.currency if plan is not None else "INR"
        issues: list[Issue] = []
        if fallback_count:
            logger.warning(
                "Risk coverage gaps filled with explicit assumptions count=%s",
                fallback_count,
            )
            issues.append(Issue(
                target_node="risk",
                severity="warning",
                message=(
                    f"{fallback_count} risk coverage gaps were filled with "
                    "screening assumptions; validate them locally."
                ),
            ))
        risks = []
        exposures = []
        for risk in register.risks:
            valid_ids = [item for item in risk.evidence_ids if item in successful_ids]
            sources = [
                item for item in successful_evidence if item.id in valid_ids
            ]
            if valid_ids and not evidence_supports_text(
                f"{risk.description} {risk.local_reason}",
                sources,
                valid_ids,
            ):
                valid_ids = []
            assumption = risk.assumption or not valid_ids
            local_reason = risk.local_reason.strip() or (
                f"No local cause was established; verify conditions in {place}."
            )
            if place.casefold() not in local_reason.casefold():
                local_reason = f"{local_reason} Launch area: {place}."
            early_warning_sign = risk.early_warning_sign.strip() or (
                "No warning measure was supplied; define one before the next spending stage."
            )
            rating_basis = risk.rating_basis.strip() or (
                "Likelihood and impact are screening assessments, not observed probabilities."
            )
            mitigation_cost = risk.mitigation_cost
            mitigation_cost_note = risk.mitigation_cost_note.strip()
            if mitigation_cost is not None:
                mitigation_cost = _verify_cost_benchmarks(
                    [mitigation_cost],
                    successful_evidence,
                    currency,
                )[0]
                mitigation_cost_note = (
                    f"{mitigation_cost.label} range; {mitigation_cost.basis}"
                )
            elif not mitigation_cost_note:
                mitigation_cost_note = (
                    "Not estimated; verify with a local adviser or obtain a quote."
                )
            if (
                len(valid_ids) != len(risk.evidence_ids)
                or assumption != risk.assumption
                or not risk.local_reason.strip()
                or not risk.early_warning_sign.strip()
                or not risk.rating_basis.strip()
            ):
                issues.append(Issue(
                    target_node="risk",
                    severity="warning",
                    message=(
                        f"Risk details for {risk.description!r} were completed "
                        "or evidence was filtered."
                    ),
                ))
            risk = risk.model_copy(update={
                "evidence_ids": valid_ids,
                "assumption": assumption,
                "local_reason": local_reason,
                "early_warning_sign": early_warning_sign,
                "rating_basis": rating_basis,
                "mitigation_cost": mitigation_cost,
                "mitigation_cost_note": mitigation_cost_note,
            })
            risks.append(risk)
            exposures.append(RiskExposure(
                description=risk.description,
                category=risk.category,
                likelihood=risk.likelihood,
                impact=risk.impact,
                exposure=risk.likelihood * risk.impact,
            ))
        register = register.model_copy(update={"risks": risks[:10]})
        exposures = exposures[:10]
        register, regulatory_flag_downgraded = _calibrate_regulatory_flag(
            register,
            successful_evidence,
        )
        if any(
            risk.category == "regulatory"
            and (risk.assumption or not risk.evidence_ids)
            for risk in register.risks
        ):
            register = register.model_copy(update={
                "regulatory_notes": (
                    "Unsourced local licences and rules: verify with a local adviser."
                ),
            })
        if regulatory_flag_downgraded:
            issues.append(Issue(
                target_node="risk",
                severity="warning",
                message=(
                    "Regulatory flag was cleared because no specifically named "
                    "law or regulator had successful cited evidence or an explicit "
                    "assumption."
                ),
            ))
        return {
            "risk_register": register,
            "risk_exposure": exposures,
            "node_status": {"risk": "ok"},
            "node_reasons": {},
            "issues": issues,
        }
    except Exception as exc:
        reason = node_failure_reason("risk", exc)
        register, _fallback_count = _ensure_risk_coverage(
            RiskRegister(regulatory_flag=False),
            state,
        )
        exposures = [
            RiskExposure(
                description=risk.description,
                category=risk.category,
                likelihood=risk.likelihood,
                impact=risk.impact,
                exposure=risk.likelihood * risk.impact,
            )
            for risk in register.risks
        ]
        logger.warning(
            "Risk model failed; returning an assumption-based screening register "
            "for the launch geography reason=%s",
            reason,
        )
        return {
            "risk_register": register,
            "risk_exposure": exposures,
            "node_status": {"risk": "degraded"},
            "node_reasons": {"risk": reason},
            "issues": [Issue(
                target_node="risk",
                severity="warning",
                message=(
                    "Risk model output was unavailable; a location-tagged screening "
                    f"register of assumptions is shown instead ({reason})."
                ),
            )],
        }
