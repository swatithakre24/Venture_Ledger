import re
from decimal import Decimal

from app.core_logic.checks import (
    currency_for_geography,
    currency_mismatch,
    downgrade_unsupported_claim,
    evidence_supports_text,
)
from app.core_logic.scoring import SCORING_CONFIG
from app.core_logic.state import Evidence, Issue, NumericClaim
from app.graph.common import LLMCall, call_model, node_failure_reason
from app.graph.schemas import (
    Competitor,
    CompetitorGap,
    MarketingBudget,
    MarketingChannel,
    MarketingLaunchPhase,
    MarketingStrategy,
    ProductCoreOutput,
    ProductRoadmapOutput,
    ProductPlan,
    ProductPrice,
    ProductTechStackOutput,
    MVPFeatures,
)
from app.graph.state import GraphState
from app.llm_budget import prompt_user_text


CORE_SYSTEM = (
    "Return concise positioning, customer, tagged price with currency/unit/basis. "
    "For price.period use 'monthly' for subscriptions, 'per_unit' for one order, "
    "bouquet, visit, or other sold unit, and 'one_time' for a one-time fee; put "
    "the human-readable charging unit in price.unit. Every evidence-tagged numeric "
    "claim must include an evidence_id; otherwise mark it as an assumption with a "
    "clear basis. "
    "build months, at most six must-have and six later features, and a practical "
    "marketing strategy. Include target segments, positioning, channel activities, "
    "all three 30-day phases for the first 90 days, retention actions, and measurable "
    "KPIs. Provide expected acquisition cost only when supported by cited evidence, "
    "a clear benchmark estimate, or an explicit calculation basis; otherwise leave it "
    "null and explain what is missing. Keep every numeric marketing cost sourced or clearly "
    "estimated with a basis. "
    "Every numeric estimate is an evidence or assumption claim. Use plan currency. "
    "If converting annual evidence to a monthly price, state the conversion in its "
    "basis. Never use a one-time fee as a monthly subscription price. For lending or "
    "credit products, price means fee or interest, not amount lent."
)
ROADMAP_SYSTEM = (
    "Return at most four roadmap phases. Give each phase one short outcome, under "
    "15 words. Give every duration a numeric value, tag='assumption', unit='months', "
    "and a brief basis unless a cited evidence ID directly supports it. Do not repeat "
    "positioning, pricing, or MVP features."
)
TECH_STACK_SYSTEM = (
    "Return at most six technology stack items. Keep each name and reason under "
    "15 words. Choose only technologies relevant to this product."
)
_ANNUAL_PRICE = re.compile(
    r"\b(?:annual(?:ly)?|yearly|per year|a year)\b|/\s*year",
    re.IGNORECASE,
)
_MONTHLY_PRICE = re.compile(
    r"\b(?:monthly|per month|a month)\b|/\s*(?:mo|month)\b",
    re.IGNORECASE,
)
_ONE_TIME_PRICE = re.compile(
    r"\b(?:one[- ]time|one[- ]off|priced once|lifetime (?:fee|license|licence|purchase))\b",
    re.IGNORECASE,
)
_MONTHLY_CONVERSION = re.compile(
    r"\b(?:convert(?:ed|sion)?|monthly equivalent|divided by 12|per month)\b"
    r"|/\s*12\b",
    re.IGNORECASE,
)
_PRICE_AMOUNT = re.compile(
    r"(?:₹|INR\s*|Rs\.?\s*)([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)
_LENDING_PRINCIPAL = re.compile(
    r"\b(?:credit line|credit limit|loan principal|principal|amount lent|loan amount)\b",
    re.IGNORECASE,
)
_LENDING_PRICE = re.compile(
    r"\b(?:fee|interest|apr|rate|commission|processing charge)\b",
    re.IGNORECASE,
)


def _referenced_price_amounts(snippet: str) -> list[Decimal]:
    return [
        Decimal(match.group(1).replace(",", ""))
        for match in _PRICE_AMOUNT.finditer(snippet)
    ]


def _merge_product_outputs(
    core: ProductCoreOutput,
    roadmap: ProductRoadmapOutput,
    tech_stack: ProductTechStackOutput,
    competitors: list[Competitor],
) -> ProductPlan:
    return ProductPlan(
        positioning=core.positioning,
        ideal_customer=core.ideal_customer,
        pricing_hypothesis=core.pricing_hypothesis,
        mvp_features=core.mvp_features,
        roadmap=roadmap.roadmap[:4],
        build_months=core.build_months,
        tech_stack=tech_stack.tech_stack[:6],
        marketing_strategy=core.marketing_strategy,
        competitor_gaps=[
            CompetitorGap(
                competitor_name=item.name,
                gap=item.gap,
                evidence_ids=item.evidence_ids,
            )
            for item in competitors
            if item.gap.strip() and item.evidence_ids
        ],
    )


def _placeholder_core(currency: str) -> ProductCoreOutput:
    return ProductCoreOutput(
        positioning="Product positioning unavailable",
        ideal_customer="Ideal customer not yet established",
        pricing_hypothesis=ProductPrice(
            amount=NumericClaim(
                value=0,
                tag="assumption",
                basis="Placeholder only; product core did not validate.",
                currency=currency,
            ),
            currency=currency,
            unit="unspecified",
        ),
        mvp_features=MVPFeatures(),
        build_months=NumericClaim(
            value=0,
            tag="assumption",
            basis="Placeholder only; product core did not validate.",
            unit="months",
        ),
    )


def _source_price_period(
    evidence_id: str | None,
    evidence: list[Evidence],
) -> str:
    source = next(
        (
            item for item in evidence
            if item.id == evidence_id and item.status == "ok"
        ),
        None,
    )
    if source is None:
        return "unknown"
    if _ONE_TIME_PRICE.search(source.snippet):
        return "one_time"
    if _ANNUAL_PRICE.search(source.snippet):
        return "annual"
    if _MONTHLY_PRICE.search(source.snippet):
        return "monthly"
    return "unknown"


def _clean_product(
    product: ProductPlan,
    evidence: list[Evidence],
    geography: str,
    plan_currency: str | None = None,
) -> tuple[ProductPlan, list[Issue]]:
    issues: list[Issue] = []
    target_currency = plan_currency or currency_for_geography(geography)
    evidence_ids = {
        item.id for item in evidence if item.status == "ok"
    }
    price = product.pricing_hypothesis
    if not price.unit or price.unit.casefold() == "unspecified":
        issues.append(Issue(
            target_node="product",
            severity="warning",
            message=(
                "Product price unit is unspecified; state the charging unit, "
                "such as per customer per month or per transaction."
            ),
        ))
    source_evidence_id = price.amount.evidence_id
    cited_evidence = next(
        (
            item for item in evidence
            if item.id == source_evidence_id and item.status == "ok"
        ),
        None,
    )
    amount = price.amount
    principal_mismatch = False
    if (
        cited_evidence is not None
        and amount.tag == "evidence"
        and _LENDING_PRINCIPAL.search(cited_evidence.snippet)
        and not _LENDING_PRICE.search(cited_evidence.snippet)
        and any(
            reference == Decimal(str(amount.value))
            for reference in _referenced_price_amounts(cited_evidence.snippet)
        )
    ):
        principal_mismatch = True
        amount = amount.model_copy(update={
            "tag": "assumption",
            "evidence_id": None,
            "basis": (
                "The cited value is loan principal, not a product fee or interest."
            ),
        })
        issues.append(Issue(
            target_node="product",
            severity="warning",
            message=(
                "Cited lending principal was not accepted as product pricing; "
                "price must be a fee or interest assumption."
            ),
        ))

    reference_amounts = (
        _referenced_price_amounts(cited_evidence.snippet)
        if cited_evidence is not None
        else []
    )
    reference_price = next(
        (
            reference for reference in reference_amounts
            if reference > 0
        ),
        None,
    )
    ratio_limit = SCORING_CONFIG["price_reference_ratio_limit"]
    if (
        not principal_mismatch
        and price.amount.tag == "evidence"
        and reference_price is not None
        and price.amount.value > 0
        and max(
            Decimal(str(price.amount.value)) / reference_price,
            reference_price / Decimal(str(price.amount.value)),
        ) > Decimal(str(ratio_limit))
        and not _MONTHLY_CONVERSION.search(price.amount.basis or "")
    ):
        amount = price.amount.model_copy(update={
            "tag": "assumption",
            "evidence_id": None,
            "basis": (
                f"Price differs from cited reference price {reference_price:g} "
                f"by more than {ratio_limit:g}x; treat as an unverified assumption."
            ),
        })
        issues.append(Issue(
            target_node="product",
            severity="warning",
            message=(
                f"Product price differs from the cited reference by more than "
                f"{ratio_limit:g}x without a stated conversion; downgraded to an assumption."
            ),
        ))
    elif not principal_mismatch:
        amount, changed = downgrade_unsupported_claim(amount, evidence)
        if changed:
            issues.append(Issue(
                target_node="product",
                severity="warning",
                message="Product-price number was not found in its cited evidence; downgraded to an assumption.",
            ))
    price = price.model_copy(update={"amount": amount})
    mismatched_currency = (
        price.currency != target_currency
        or (
            amount.currency is not None
            and amount.currency != target_currency
        )
        or currency_mismatch(price.currency, geography, cited_evidence)
    )
    if mismatched_currency:
        foreign_reference = (
            (
                f"Foreign-currency source reference only [{cited_evidence.id}] "
                f"{cited_evidence.url or ''}: {cited_evidence.snippet[:200]}"
            )
            if cited_evidence is not None
            else f"Model proposed {price.currency}; not used as evidence for {target_currency}."
        )
        amount = amount.model_copy(update={
            "tag": "assumption",
            "evidence_id": None,
            "currency": target_currency,
            "basis": amount.basis or (
                f"Unverified {target_currency} assumption; foreign price is reference only."
            ),
        })
        price = price.model_copy(update={
            "amount": amount,
            "currency": target_currency,
            "reference_note": foreign_reference,
        })
        issues.append(Issue(
            target_node="product",
            severity="warning",
            message=(
                f"Currency mismatch: foreign pricing evidence was retained only as "
                f"a reference note; the product price is an assumption in {target_currency}."
            ),
        ))
    elif price.currency == target_currency and amount.tag == "assumption":
        amount = amount.model_copy(update={
            "currency": target_currency,
            "basis": amount.basis or "Reasoned product pricing assumption.",
        })
        price = price.model_copy(update={"amount": amount})

    source_period = _source_price_period(source_evidence_id, evidence)
    one_time_reference = bool(_ONE_TIME_PRICE.search(
        f"{amount.basis or ''} {price.reference_note or ''}"
    ))
    if source_period == "unknown" and one_time_reference:
        source_period = "one_time"
    if (
        source_period == "one_time"
        and amount.tag not in {"user_input", "founder_input"}
    ):
        amount = amount.model_copy(update={
            "value": 0,
            "tag": "assumption",
            "evidence_id": None,
            "basis": (
                "Placeholder only; a one-time competitor price is not a monthly "
                "subscription price, and no recurring price was supplied."
            ),
        })
        price = price.model_copy(update={"amount": amount})
        issues.append(Issue(
            target_node="product",
            severity="warning",
            message=(
                "One-time pricing evidence was not used as a monthly subscription "
                "price; a recurring price remains unverified."
            ),
        ))
    price = price.model_copy(update={
        "amount": amount,
        "source_period": source_period,
    })
    if (
        source_period == "annual"
        and price.period == "monthly"
        and not _MONTHLY_CONVERSION.search(amount.basis or "")
    ):
        if amount.tag not in {"user_input", "founder_input"}:
            amount = amount.model_copy(update={
                "value": 0,
                "tag": "assumption",
                "evidence_id": None,
                "basis": (
                    "Placeholder only; annual source pricing was not converted "
                    "to a monthly recurring price."
                ),
            })
            price = price.model_copy(update={"amount": amount})
        issues.append(Issue(
            target_node="product",
            severity="warning",
            message=(
                "Product price uses annual evidence for a monthly claim without "
                "a stated conversion in its basis."
            ),
        ))

    build_months, changed = downgrade_unsupported_claim(
        product.build_months,
        evidence,
    )
    if changed:
        issues.append(Issue(
            target_node="product",
            severity="warning",
            message="Build-duration number was not found in its cited evidence; downgraded to an assumption.",
        ))

    roadmap = []
    for phase in product.roadmap:
        months, changed = downgrade_unsupported_claim(phase.months, evidence)
        if changed:
            issues.append(Issue(
                target_node="product",
                severity="warning",
                message=f"Roadmap duration for {phase.name!r} was not found in its cited evidence; downgraded to an assumption.",
            ))
        roadmap.append(phase.model_copy(update={"months": months}))

    gaps = []
    for gap in product.competitor_gaps:
        valid_ids = [item for item in gap.evidence_ids if item in evidence_ids]
        cited_sources = [
            item for item in evidence
            if item.status == "ok" and item.id in valid_ids
        ]
        if not valid_ids or not evidence_supports_text(
            gap.gap,
            cited_sources,
            valid_ids,
        ):
            issues.append(Issue(
                target_node="product",
                severity="warning",
                message=(
                    f"Competitor gap for {gap.competitor_name!r} omitted because "
                    "the cited source did not support the attribute."
                ),
            ))
            continue
        gaps.append(gap.model_copy(update={"evidence_ids": valid_ids}))

    cleaned = product.model_copy(update={
        "pricing_hypothesis": price,
        "build_months": build_months,
        "roadmap": roadmap[:4],
        "tech_stack": product.tech_stack[:6],
        "mvp_features": product.mvp_features.model_copy(update={
            "must_have": product.mvp_features.must_have[:6],
            "later": product.mvp_features.later[:6],
        }),
        "competitor_gaps": gaps,
        "marketing_strategy": _clean_marketing_strategy(
            product.marketing_strategy,
            product.ideal_customer,
            product.positioning,
            evidence,
            issues,
        ),
    })
    return cleaned, issues


def _clean_marketing_strategy(
    strategy: MarketingStrategy,
    ideal_customer: str,
    positioning: str,
    evidence: list[Evidence],
    issues: list[Issue],
) -> MarketingStrategy:
    successful_ids = {
        item.id for item in evidence if item.status == "ok"
    }
    expected_acquisition_cost = strategy.expected_acquisition_cost
    expected_acquisition_cost_basis = (
        strategy.expected_acquisition_cost_basis.strip()
    )

    def has_specific_basis(basis: str) -> bool:
        words = set(re.findall(r"[a-z0-9]+", basis.casefold()))
        method_terms = {
            "benchmark", "campaign", "channel", "conversion", "cpc",
            "customer", "lead", "outbound", "paid", "pilot", "referral",
            "search", "spend",
        }
        return (
            len(words - {
                "assumption", "based", "cac", "estimate", "estimated",
                "generated", "model", "the", "from", "on",
            }) >= 6
            or len(words & method_terms) >= 2
        )

    if expected_acquisition_cost is not None:
        expected_acquisition_cost_basis = (
            expected_acquisition_cost.basis or expected_acquisition_cost_basis
        )
        if expected_acquisition_cost.tag == "evidence":
            verified_claim, changed = downgrade_unsupported_claim(
                expected_acquisition_cost,
                evidence,
            )
            if changed or expected_acquisition_cost.evidence_id not in successful_ids:
                if has_specific_basis(expected_acquisition_cost_basis):
                    expected_acquisition_cost = expected_acquisition_cost.model_copy(
                        update={
                            "tag": "assumption",
                            "evidence_id": None,
                            "basis": expected_acquisition_cost_basis,
                        },
                    )
                else:
                    expected_acquisition_cost = None
                    issues.append(Issue(
                        target_node="product",
                        severity="warning",
                        message=(
                            "Expected customer acquisition cost was omitted because "
                            "its cited value was unsupported and its estimate basis was missing or too general."
                        ),
                    ))
            else:
                expected_acquisition_cost = verified_claim
        elif expected_acquisition_cost.tag in {"user_input", "founder_input"}:
            if not expected_acquisition_cost_basis:
                expected_acquisition_cost = None
        elif expected_acquisition_cost.tag in {"assumption", "estimate"}:
            if not has_specific_basis(expected_acquisition_cost_basis):
                expected_acquisition_cost = None
                issues.append(Issue(
                    target_node="product",
                    severity="warning",
                    message=(
                        "Expected customer acquisition cost was omitted because "
                        "its estimate basis was missing or too general."
                    ),
                ))
        elif not expected_acquisition_cost_basis:
            expected_acquisition_cost = None
        if expected_acquisition_cost is not None:
            expected_acquisition_cost_basis = (
                expected_acquisition_cost.basis
                or expected_acquisition_cost_basis
            )

    phases_by_period = {
        phase.period: phase
        for phase in strategy.launch_plan_90_days
    }
    defaults = (
        MarketingLaunchPhase(
            period="days_1_30",
            objective="Choose a target segment and validate its needs.",
            activities=[
                "Interview prospective buyers and test a clear offer.",
                "Select one low-cost channel to test.",
            ],
        ),
        MarketingLaunchPhase(
            period="days_31_60",
            objective="Run a small acquisition pilot.",
            activities=[
                "Track qualified leads, paid conversion, and spend.",
                "Stop channels that miss the pre-set test threshold.",
            ],
        ),
        MarketingLaunchPhase(
            period="days_61_90",
            objective="Repeat what works before increasing spend.",
            activities=[
                "Measure repeat purchase or renewal by customer cohort.",
                "Increase spend only after retention and unit economics are reviewed.",
            ],
        ),
    )
    launch_plan = [
        phases_by_period.get(phase.period, phase)
        for phase in defaults
    ]
    channels = strategy.channels[:6] or [
        MarketingChannel(
            name="Direct customer outreach",
            target_segment=ideal_customer,
            activity="Test the offer with prospective buyers before paid promotion.",
            success_measure="Qualified conversations and paid commitments.",
        ),
        MarketingChannel(
            name="Segment-relevant search or social",
            target_segment=ideal_customer,
            activity="Test the discovery channel customers already use.",
            success_measure="Cost per qualified lead and paid conversion.",
        ),
        MarketingChannel(
            name="Relevant partner referrals",
            target_segment=ideal_customer,
            activity="Pilot a referral with an organization that reaches the segment.",
            success_measure="Qualified referrals and repeat customers.",
        ),
    ]
    retention_plan = strategy.retention_plan[:6] or [
        "Collect feedback after purchase and record repeat use by cohort.",
        "Use consent-based follow-up that fits the product and customer segment.",
    ]
    kpis = strategy.kpis[:8] or [
        "Qualified leads",
        "Lead-to-paid conversion rate",
        "Acquisition cost: campaign spend divided by new paying customers",
        "Repeat purchase or renewal rate",
        "Customer complaints and resolution time",
    ]
    open_questions = list(strategy.open_questions[:6])
    if expected_acquisition_cost is None:
        open_questions.append(
            "Expected acquisition cost is not estimated; obtain a source-backed benchmark or measure campaign spend per new paying customer during the pilot."
        )

    return strategy.model_copy(update={
        "target_segments": strategy.target_segments[:4] or [ideal_customer],
        "positioning": strategy.positioning or positioning,
        "channels": channels,
        "launch_plan_90_days": launch_plan,
        "monthly_budget": MarketingBudget(
            label="not_estimated",
            basis="The finance node will attach the matching base-scenario budget.",
        ),
        "expected_acquisition_cost": expected_acquisition_cost,
        "expected_acquisition_cost_basis": (
            expected_acquisition_cost_basis
            or "Not estimated: no source-backed benchmark or customer-acquisition target was supplied."
        ),
        "retention_plan": retention_plan,
        "kpis": kpis,
        "open_questions": list(dict.fromkeys(open_questions)),
    })


async def product_node(
    state: GraphState,
    llm_call: LLMCall,
) -> dict[str, object]:
    evidence = state.get("evidence", [])
    try:
        plan = state.get("plan")
        market = state.get("market")
        competitors = state.get("competitors", [])
        intake = state.get("intake")
        upstream = {
            "idea": state.get("idea", ""),
            "founder_intake": (
                intake.model_dump(exclude_none=True)
                if intake is not None
                else None
            ),
            "plan": ({
                "normalized_idea": plan.normalized_idea,
                "category": plan.category,
                "geography": plan.geography,
                "currency": plan.currency,
                "target_customer": plan.target_customer,
            } if plan else None),
            "market": ({
                "summary": market.summary,
                "demand_signals": [
                    insight.text for insight in market.demand_signals[:3]
                ],
                "pain_points": [
                    insight.text for insight in market.pain_points[:3]
                ],
            } if market else None),
            "competitors": [
                {
                    "name": item.name,
                    "pricing_text": item.pricing_text,
                    "gap": item.gap,
                }
                for item in competitors[:5]
            ],
            "marketing_cost_benchmarks": [
                item.model_dump(exclude_none=True)
                for item in state.get("cost_benchmarks", [])
                if "marketing" in item.category.casefold()
                or "advertising" in item.category.casefold()
            ],
        }
        successful_evidence = [
            item for item in evidence if item.status == "ok"
        ]
        failures: list[str] = []
        currency = plan.currency if plan else "INR"
        try:
            core = await call_model(
                llm_call,
                ProductCoreOutput,
                CORE_SYSTEM,
                prompt_user_text(
                    "Produce only core positioning, customer, price, MVP and build time.",
                    upstream=upstream,
                    evidence=successful_evidence,
                    keywords=[
                        state.get("idea", ""),
                        plan.category if plan else "",
                    ],
                ),
            )
        except Exception as exc:
            failures.append(
                f"core: {node_failure_reason('product', exc)}"
            )
            core = _placeholder_core(currency)

        roadmap = ProductRoadmapOutput()
        try:
            roadmap = await call_model(
                llm_call,
                ProductRoadmapOutput,
                ROADMAP_SYSTEM,
                prompt_user_text(
                    "Return roadmap only: at most four short phases and outcomes.",
                    upstream={
                        "idea": state.get("idea", ""),
                        "category": plan.category if plan else None,
                        "positioning": core.positioning,
                    },
                    evidence=successful_evidence,
                    keywords=[state.get("idea", "")],
                ),
            )
        except Exception as exc:
            failures.append(
                f"roadmap: {node_failure_reason('product', exc)}"
            )

        tech_stack = ProductTechStackOutput()
        try:
            tech_stack = await call_model(
                llm_call,
                ProductTechStackOutput,
                TECH_STACK_SYSTEM,
                prompt_user_text(
                    "Return a concise tech stack only: at most six items and short reasons.",
                    upstream={
                        "idea": state.get("idea", ""),
                        "category": plan.category if plan else None,
                        "positioning": core.positioning,
                        "ideal_customer": core.ideal_customer,
                    },
                    keywords=[state.get("idea", "")],
                ),
            )
        except Exception as exc:
            failures.append(
                f"tech stack: {node_failure_reason('product', exc)}"
            )

        product = _merge_product_outputs(
            core,
            roadmap,
            tech_stack,
            competitors,
        )
        product, issues = _clean_product(
            product,
            evidence,
            plan.geography if plan else "",
            plan.currency if plan else None,
        )
        node_reasons = (
            {"product": "; ".join(failures)}
            if failures
            else {}
        )
        if failures:
            issues.append(Issue(
                target_node="product",
                severity="warning",
                message=node_reasons["product"],
            ))
        return {
            "product": product,
            "node_status": {"product": "degraded" if failures else "ok"},
            "node_reasons": node_reasons,
            "issues": issues,
        }
    except Exception as exc:
        reason = node_failure_reason("product", exc)
        return {
            "product": None,
            "node_status": {"product": "degraded"},
            "node_reasons": {"product": reason},
            "issues": [Issue(
                target_node="product",
                severity="warning",
                message=f"Product plan unavailable ({reason}).",
            )],
        }
