import re
from collections.abc import Awaitable, Callable

from app.core_logic.checks import evidence_supports_claim, evidence_supports_text
from app.core_logic.state import (
    Evidence,
    FinanceInputs,
    Issue,
    NumericClaim,
    RestaurantFinanceInputs,
    UnitEconomicsFinanceInputs,
)
from app.graph.common import (
    LLMCall,
    ToolSet,
    call_model,
    node_failure_reason,
    shortened_keyword,
    tool_failure_issues,
    trends_geo,
)
from app.graph.schemas import (
    CitedInsight,
    CostBenchmark,
    CostResearchOutput,
    CustomerProfile,
    MarketFindings,
    PlanOutput,
)
from app.graph.state import GraphState
from app.llm_budget import prompt_user_text
from app.core.config import settings
from app.tools import gather_evidence


SYSTEM = (
    "Return a short market summary and at most four demand signals and four pain points. "
    "Keep every text field under 15 words. Use only supplied evidence. Cite evidence ids "
    "cite summary_evidence_ids for the summary and evidence_ids for every demand "
    "signal and pain point, and ensure the cited snippet supports "
    "the actual claim rather than merely mentioning the topic. Provide a market-size "
    "estimate only when a successful cited source explicitly reports the number; never "
    "invent or extrapolate a TAM. Include a currency, unit (per year), evidence_id, "
    "one-line basis, and market_size_methodology explaining the source's stated scope. "
    "Use the plan currency. "
    "Do not provide trend direction; it is derived from the trend tool."
)


async def _keyword_call(
    tool: Callable[..., Awaitable[list[Evidence]]],
    keyword: str,
    *args: object,
    **kwargs: object,
) -> list[Evidence]:
    results = await tool(keyword, *args, **kwargs)
    if results and not all(item.status == "empty" for item in results):
        return results
    shorter = shortened_keyword(keyword)
    if shorter is None:
        return results
    return [*results, *await tool(shorter, *args, **kwargs)]


def _filter_findings(
    findings: MarketFindings,
    evidence: list[Evidence],
    *,
    currency: str = "INR",
    limitations: list[str] | None = None,
) -> MarketFindings:
    evidence_ids = {item.id for item in evidence if item.status == "ok"}
    def filter_insights(
        items: list[CitedInsight],
        label: str,
    ) -> list[CitedInsight]:
        filtered = []
        for item in items[:4]:
            ids = [ref for ref in item.evidence_ids if ref in evidence_ids]
            if not ids or not evidence_supports_text(item.text, evidence, ids):
                if limitations is not None:
                    limitations.append(
                        f"A {label} claim was withheld because its cited snippet did not support the wording."
                    )
                continue
            filtered.append(item.model_copy(update={
                "evidence_ids": ids,
                "text": " ".join(item.text.split()[:15]),
            }))
        return filtered

    signals = filter_insights(findings.demand_signals, "demand")
    pain_points = filter_insights(findings.pain_points, "customer pain")
    estimate = findings.market_size_estimate
    if estimate is not None:
        estimate_supported = (
            estimate.tag == "evidence"
            and evidence_supports_claim(estimate, evidence)
            and estimate.evidence_id in evidence_ids
        )
        annual_unit = (
            estimate.unit is not None
            and any(word in estimate.unit.casefold() for word in ("year", "annual"))
        )
        methodology_supported = (
            bool(estimate.evidence_id)
            and bool(findings.market_size_methodology)
            and evidence_supports_text(
                findings.market_size_methodology or "",
                evidence,
                [estimate.evidence_id] if estimate.evidence_id else [],
            )
        )
        if (
            not estimate_supported
            or not estimate.basis
            or estimate.currency != currency
            or not annual_unit
            or not methodology_supported
        ):
            if limitations is not None:
                limitations.append(
                    "Market-size estimate dropped because a successful source, exact "
                    "numeric citation, plan currency, annual unit, and methodology are required."
                )
            estimate = None
    direction = None
    relative_index = None
    for item in evidence:
        if item.status != "ok" or item.source != "google_trends":
            continue
        match = re.search(
            r"direction=(rising|flat|falling);\s*relative_index=(\d+)",
            item.snippet,
        )
        if match:
            direction = match.group(1)
            relative_index = int(match.group(2))
            break
    summary_ids = [
        evidence_id
        for evidence_id in findings.summary_evidence_ids
        if evidence_id in evidence_ids
    ]
    summary = findings.summary
    if not summary_ids or not evidence_supports_text(summary, evidence, summary_ids):
        if summary and limitations is not None:
            limitations.append(
                "Market summary was withheld because it lacked claim-level source support."
            )
        summary = ""
    return findings.model_copy(update={
        "summary": " ".join(summary.split()[:20]),
        "summary_evidence_ids": summary_ids if summary else [],
        "demand_signals": signals,
        "pain_points": pain_points,
        "market_size_estimate": estimate,
        "market_size_methodology": (
            findings.market_size_methodology if estimate is not None else None
        ),
        "trend_direction": direction,
        "relative_index": relative_index,
    })


def _check_market_size(
    estimate: NumericClaim,
    finance: FinanceInputs | RestaurantFinanceInputs | UnitEconomicsFinanceInputs,
    *,
    ceiling_inr_per_year: float | None = None,
) -> tuple[NumericClaim, str | None]:
    # These deliberately broad thresholds are sanity heuristics, not market facts.
    if isinstance(finance, RestaurantFinanceInputs):
        if finance.monthly_orders is None or finance.price is None:
            return estimate, None
        bottom_up_annual = (
            finance.monthly_orders.value * finance.price.value * 12
        )
    elif isinstance(finance, UnitEconomicsFinanceInputs):
        if finance.monthly_units is None or finance.price_per_unit is None:
            return estimate, None
        bottom_up_annual = (
            finance.monthly_units.value * finance.price_per_unit.value * 12
        )
    else:
        if finance.expected_customers is None or finance.price is None:
            return estimate, None
        bottom_up_annual = (
            finance.expected_customers.value * finance.price.value * 12
        )
    reasons: list[str] = []
    if bottom_up_annual > 0 and estimate.value > bottom_up_annual * 1000:
        reasons.append("more than 1,000x the bottom-up annual figure")
    ceiling = (
        settings.MARKET_SIZE_CEILING_INR_PER_YEAR
        if ceiling_inr_per_year is None
        else ceiling_inr_per_year
    )
    if estimate.currency == "INR" and estimate.value > ceiling:
        reasons.append("above the configured INR annual ceiling")
    if not reasons:
        return estimate, None
    reason = "Implausible market-size estimate: " + " and ".join(reasons) + "."
    return estimate.model_copy(update={
        "tag": "assumption",
        "evidence_id": None,
        "basis": reason,
    }), reason


COST_RESEARCH_SYSTEM = (
    "Extract local cost benchmarks and customer profile criteria from the supplied "
    "successful evidence for this city/locality and venture type. Cover ALL relevant "
    "categories: rent (monthly; if only a per-area quote is available, use frequency "
    "'rate' and state its area unit, never 'per_unit'), deposit (one_time), fit_out (one_time), "
    "equipment (one_time), salaries (monthly total for the required headcount; if only a "
    "per-person amount is available, mark it as a rate and state that headcount is missing), "
    "licences (one_time), utilities (monthly), "
    "marketing/ad_costs (monthly), inventory (one_time or per_unit), "
    "and other variable costs per primary revenue unit. 'per_unit' means the amount "
    "consumed for one order, service visit, or active account as defined by the plan; "
    "do not classify rent per sq ft, fit-out per sq ft, monthly salaries, or other area, "
    "time, or asset rates as per_unit. "
    "For flower shops, itemize flowers, wastage/spoilage, packaging, delivery, and "
    "payment processing as separate per-unit costs; do not omit a component or assume "
    "it is zero. Include owner/founder compensation as a separate monthly fixed cost "
    "when supplied by evidence or an estimate; never assume the owner's labor is free. "
    "customer_acquisition_cost (rate per newly acquired paying customer; do not treat "
    "it as startup capex or a per-order operating cost), and selling_price. "
    "For every estimate provide a clear basis; for sourced values include the source URL. "
    "Each cost benchmark MUST have low <= base <= high in the plan "
    "currency. Mark label='sourced' ONLY when a successful cited evidence snippet "
    "contains a supporting number, and include the exact evidence_id and url. When no "
    "source is found, provide a realistic local order-of-magnitude range with "
    "label='estimate', empty evidence_id/url, and a clear basis explaining how it was "
    "estimated. If you cannot state a clear basis, omit that benchmark instead of "
    "returning a numeric range without justification. Also fill customer_profile "
    "(segment, age_range, income_band, "
    "location_radius, buying_frequency, willingness_to_pay, reachable_customers, "
    "reachable_method showing the estimation formula) as a JSON object, not a string. "
    "For each conservative/base/optimistic scenario, separately estimate reachable "
    "monthly demand, feasible monthly operating capacity, and expected monthly volume "
    "in the plan's primary unit. Expected volume must not exceed either reachable demand "
    "or capacity. Derive reachable demand from reachable buyers, purchase frequency, "
    "and a stated conversion assumption; derive capacity from staffing, operating "
    "hours/days, and perishable-inventory constraints where relevant. Leave unsupported "
    "values null, never substitute a generic volume. Do not call transaction volume "
    "unique customers. State the formulas and evidence/estimate basis for each. "
    "Return industry margin and payback benchmarks only when supplied evidence directly "
    "supports the range; include exact source IDs and URLs in industry_benchmarks. "
    "Use percent for margin and months for payback. Leave the list empty when no "
    "source-backed comparable range is available; never invent an industry range. "
    "For licences and operating rules, prefer official sources for the specific city, "
    "locality, and jurisdiction. Do not state an unsourced rule as fact; identify it "
    "as unverified and say to verify with a local adviser. "
    "Do NOT calculate total investment, profit, break-even, or payback."
)


def _cost_research_queries(plan: PlanOutput) -> list[str]:
    city = (plan.city or "").strip()
    locality = (plan.locality or "").strip()
    country = (plan.country or "").strip()
    broad_place = city or country or plan.geography.split("(", 1)[0].split(",", 1)[0].strip()
    place = f"{locality} {city}".strip() if locality and city else broad_place
    category = re.sub(r"\([^)]*\)", "", plan.category).split("/", 1)[0].strip() or plan.normalized_idea
    if plan.venture_type == "offline":
        return [
            f"commercial shop rent per sq ft {place} security deposit",
            f"{category} setup cost fit out equipment {broad_place}",
            f"{category} staff salaries monthly {broad_place}",
            f"{category} local business licences permits and operating rules {place} {country}".strip(),
            f"electricity internet utilities digital ad cost {broad_place}",
            f"{category} typical price average ticket {place}",
        ]
    if plan.revenue_model == "services" and plan.venture_type != "online":
        return [
            f"small office coworking rent monthly {place}",
            f"{category} staff salaries monthly {broad_place}",
            f"{category} local business licences permits and operating rules {place} {country}".strip(),
            f"digital marketing ad cost lead generation {broad_place}",
            f"{category} typical fee pricing {place}",
        ]
    return [
        f"startup developer designer salaries monthly {country or broad_place}",
        f"cloud hosting software tools monthly cost startup {country or broad_place}",
        f"{category} local business licences permits and operating rules {city} {country}".strip(),
        f"digital marketing CAC ad cost {country or broad_place}",
        f"{category} pricing plans monthly {country or broad_place}",
    ]


def _verify_cost_benchmarks(
    benchmarks: list[CostBenchmark],
    evidence: list[Evidence],
    currency: str,
) -> list[CostBenchmark]:
    successful_by_id = {item.id: item for item in evidence if item.status == "ok"}
    verified: list[CostBenchmark] = []
    for item in benchmarks[:16]:
        vals = sorted([float(item.low), float(item.base), float(item.high)])
        low, base, high = vals[0], vals[1], vals[2]
        label = item.label
        evidence_id = item.evidence_id
        url = item.url
        basis = item.basis.strip()
        if label == "sourced":
            source = successful_by_id.get(evidence_id or "")
            if source is not None:
                supported_amounts = [
                    amount
                    for amount in (low, base, high)
                    if evidence_supports_claim(
                        NumericClaim(
                            value=amount,
                            tag="evidence",
                            evidence_id=source.id,
                        ),
                        [source],
                    )
                ]
            else:
                supported_amounts = []
            if len(supported_amounts) == 3 and source is not None and source.url:
                url = source.url
                if not basis:
                    basis = f"Sourced from {source.source} ({source.id})."
            elif supported_amounts and source is not None:
                label = "estimate"
                url = source.url
                supported_values = ", ".join(
                    f"{amount:g}" for amount in supported_amounts
                )
                basis = (
                    f"{basis} " if basis else ""
                ) + (
                    f"Partial source support: {source.id} supports "
                    f"{supported_values}; other range bounds are estimates."
                )
                if not url:
                    basis += " No source URL was returned; verify with a local quote."
            else:
                label = "estimate"
                evidence_id = None
                url = None
                suffix = "Downgraded from sourced: cited snippet did not verify exact amount."
                basis = f"{basis} {suffix}".strip() if basis else suffix
        else:
            label = "estimate" if label != "founder_input" else "founder_input"
            evidence_id = None
            url = None
            if not basis:
                basis = "Order-of-magnitude local estimate; verify with vendor quotes."
        verified.append(item.model_copy(update={
            "low": round(low, 2),
            "base": round(base, 2),
            "high": round(high, 2),
            "currency": currency,
            "label": label,
            "evidence_id": evidence_id,
            "url": url,
            "basis": basis,
        }))
    return verified


async def market_node(
    state: GraphState,
    llm_call: LLMCall,
    tools: ToolSet,
) -> dict[str, object]:
    plan: PlanOutput = state["plan"]
    retry_count = state.get("retry_count", 0)
    id_prefix = f"mkt_r{retry_count}_"
    evidence: list[Evidence] = []
    issues: list[Issue] = []
    try:
        calls: list[Awaitable[list[Evidence]]] = [
            tools["web_search"](query)
            for query in plan.web_queries[:5]
        ]
        geo = trends_geo(plan.geography)
        for keyword in plan.keyword_queries[:5]:
            calls.extend([
                _keyword_call(tools["hacker_news"], keyword),
                _keyword_call(tools["google_trends"], keyword, geo=geo),
            ])
        evidence = await gather_evidence(calls, id_prefix=id_prefix)
        limitations: list[str] = []
        issues.extend(tool_failure_issues("market", evidence))
        if not evidence:
            limitations.append("Market search returned no evidence records.")
        draft = await call_model(
            llm_call,
            MarketFindings,
            SYSTEM,
            prompt_user_text(
                "Analyze the planned market and supplied evidence.",
                # Market needs the core plan context, not search-query lists.
                upstream={
                    "normalized_idea": plan.normalized_idea,
                    "category": plan.category,
                    "geography": plan.geography,
                    "currency": plan.currency,
                    "target_customer": plan.target_customer,
                },
                evidence=evidence,
                keywords=[*plan.keyword_queries, *plan.web_queries],
            ),
        )
        findings = _filter_findings(
            draft,
            evidence,
            currency=plan.currency,
            limitations=limitations,
        )
        successful_count = sum(item.status == "ok" for item in evidence)
        degraded = successful_count < 1
        node_reasons: dict[str, str] = {}
        if degraded:
            reason = (
                f"Market search has {successful_count} successful evidence items; "
                "at least one is required."
            )
            node_reasons["market"] = reason
            limitations.append(reason)
        issues.extend(
            Issue(target_node="market", severity="warning", message=item)
            for item in limitations
        )
        if (
            draft.market_size_estimate is not None
            and findings.market_size_estimate is not None
            and draft.market_size_estimate.tag == "evidence"
            and findings.market_size_estimate.tag == "assumption"
        ):
            issues.append(Issue(
                target_node="market",
                severity="warning",
                message="Market-size number was not found in its cited evidence; downgraded to an assumption.",
            ))

        # Location cost research & customer profile (inside market_node).
        cost_benchmarks: list[CostBenchmark] = []
        customer_profile: CustomerProfile | None = None
        cost_volume_estimate: dict[str, object] = {}
        try:
            cost_queries = _cost_research_queries(plan)
            cost_evidence = await gather_evidence(
                [tools["web_search"](query) for query in cost_queries],
                id_prefix=f"cost_r{retry_count}_",
            )
            evidence.extend(cost_evidence)
            issues.extend(tool_failure_issues("market", cost_evidence))
            cost_output = await call_model(
                llm_call,
                CostResearchOutput,
                COST_RESEARCH_SYSTEM,
                prompt_user_text(
                    "Research local cost benchmarks, customer acquisition cost per new paying "
                    "customer, customer profile, and monthly volume for this venture and location. "
                    "Mark every unsourced value label='estimate' with a clear basis. Return "
                    "customer_profile as an object. Use conservative/base/optimistic volume "
                    "scenarios in the venture's actual primary unit.",
                    upstream={
                        "normalized_idea": plan.normalized_idea,
                        "category": plan.category,
                        "venture_type": plan.venture_type,
                        "city": plan.city,
                        "locality": plan.locality,
                        "country": plan.country,
                        "geography": plan.geography,
                        "currency": plan.currency,
                        "revenue_model": plan.revenue_model,
                        "revenue_unit": plan.revenue_unit,
                        "target_customer": plan.target_customer,
                        "cost_categories_to_research": plan.cost_categories_to_research,
                        "required_flower_variable_costs": (
                            [
                                "flowers",
                                "wastage/spoilage",
                                "packaging",
                                "delivery",
                                "payment processing",
                            ]
                            if re.search(
                                r"\b(?:flower|florist)\w*\b",
                                f"{plan.category} {plan.normalized_idea}",
                                re.IGNORECASE,
                            )
                            else []
                        ),
                    },
                    evidence=[item for item in cost_evidence if item.status == "ok"],
                    keywords=[*cost_queries, plan.city or plan.geography, plan.category],
                ),
            )
            if "had no basis" in cost_output.notes:
                issues.append(Issue(
                    target_node="market",
                    severity="warning",
                    message=(
                        "Some cost figures lacked a model-supplied basis and "
                        "were labelled unverified; confirm with local quotes."
                    ),
                ))
            cost_benchmarks = _verify_cost_benchmarks(
                cost_output.benchmarks,
                evidence,
                plan.currency,
            )
            cost_benchmarks.extend(_verify_cost_benchmarks(
                cost_output.industry_benchmarks,
                evidence,
                plan.currency,
            ))
            valid_eids = {item.id for item in evidence if item.status == "ok"}
            profile = cost_output.customer_profile
            customer_profile = profile.model_copy(update={
                "evidence_ids": [eid for eid in profile.evidence_ids if eid in valid_eids],
            })
            if any(
                getattr(cost_output, name) is not None
                for name in (
                    "estimated_monthly_volume_conservative",
                    "estimated_monthly_volume_base",
                    "estimated_monthly_volume_optimistic",
                    "reachable_monthly_demand_conservative",
                    "reachable_monthly_demand_base",
                    "reachable_monthly_demand_optimistic",
                    "monthly_capacity_conservative",
                    "monthly_capacity_base",
                    "monthly_capacity_optimistic",
                )
            ):
                cost_volume_estimate = {
                    "conservative": cost_output.estimated_monthly_volume_conservative,
                    "base": cost_output.estimated_monthly_volume_base,
                    "optimistic": cost_output.estimated_monthly_volume_optimistic,
                    "reachable_demand_conservative": (
                        cost_output.reachable_monthly_demand_conservative
                    ),
                    "reachable_demand_base": cost_output.reachable_monthly_demand_base,
                    "reachable_demand_optimistic": (
                        cost_output.reachable_monthly_demand_optimistic
                    ),
                    "capacity_conservative": cost_output.monthly_capacity_conservative,
                    "capacity_base": cost_output.monthly_capacity_base,
                    "capacity_optimistic": cost_output.monthly_capacity_optimistic,
                    "basis": (
                        cost_output.estimated_monthly_volume_basis.strip()
                        or (
                            "Unvalidated planning estimate; the research model "
                            "supplied no volume basis. Not customer evidence or a forecast."
                        )
                    ),
                    "reachable_demand_basis": (
                        cost_output.reachable_monthly_demand_basis.strip()
                    ),
                    "capacity_basis": cost_output.monthly_capacity_basis.strip(),
                }
        except Exception as cost_exc:
            cost_reason = node_failure_reason("market_cost_research", cost_exc)
            issues.append(Issue(
                target_node="market",
                severity="warning",
                message=f"Location cost research unavailable ({cost_reason}).",
            ))

        return {
            "evidence": evidence,
            "market": findings,
            "cost_benchmarks": cost_benchmarks,
            "customer_profile": customer_profile,
            "cost_volume_estimate": cost_volume_estimate,
            "node_status": {"market": "degraded" if degraded else "ok"},
            "node_reasons": node_reasons,
            "issues": issues,
        }
    except Exception as exc:
        reason = node_failure_reason("market", exc)
        return {
            "evidence": evidence,
            "market": MarketFindings(summary="Market analysis unavailable."),
            "node_status": {"market": "degraded"},
            "node_reasons": {"market": reason},
            "issues": [Issue(
                target_node="market",
                severity="warning",
                message=f"Market analysis degraded ({reason}).",
            )],
        }
