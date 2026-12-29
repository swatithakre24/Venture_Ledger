from collections.abc import Mapping, Sequence
from math import isfinite
from typing import TypedDict

from app.core_logic.finance_math import ltv_to_cac, three_year_projection
from app.core_logic.state import (
    Evidence,
    FinanceInputs,
    NumericClaim,
    RestaurantFinanceInputs,
    Scorecard,
    UnitEconomicsFinanceInputs,
)


class ScoringConfig(TypedDict):
    weights: dict[str, float]
    verdict_thresholds: dict[str, float]
    demand_ok_evidence_counts: list[int]
    headroom_capture_percent: list[int]
    competitor_count_bands: list[int]
    competition_confidence_cap: float
    minimum_competitors_for_uncapped: int
    minimum_competitor_evidence: int
    ltv_cac_thresholds: list[int]
    feasibility_months_beyond_build: list[int]
    risk_exposure_thresholds: list[int]
    regulatory_feasibility_penalty: float
    insufficient_data_confidence_cap: float
    assumption_confidence_cap: float
    claim_support_confidence_threshold: float
    non_official_competitor_weight: float
    price_reference_ratio_limit: float


CORE_NODES = ("planner", "market", "competitors", "product", "finance", "risk")


# Starting heuristics for transparent review; tune against observed evaluations.
SCORING_CONFIG: ScoringConfig = {
    "weights": {
        "demand_signal": 0.18,
        "market_headroom": 0.18,
        "competition": 0.14,
        "unit_economics": 0.23,
        "feasibility": 0.17,
        "risk_exposure": 0.10,
    },
    "verdict_thresholds": {"pivot_below": 2.0, "go_at_or_above": 3.5},
    "demand_ok_evidence_counts": [1, 2, 4, 6, 10],
    "headroom_capture_percent": [2, 5, 10, 25, 50],
    "competitor_count_bands": [0, 2, 5, 10, 20],
    "competition_confidence_cap": 2.0,
    "minimum_competitors_for_uncapped": 3,
    "minimum_competitor_evidence": 3,
    "ltv_cac_thresholds": [1, 2, 3, 4, 5],
    "feasibility_months_beyond_build": [2, 4, 6, 12],
    "risk_exposure_thresholds": [1, 4, 9, 16, 25],
    "regulatory_feasibility_penalty": 1.0,
    "insufficient_data_confidence_cap": 0.5,
    # These are starting heuristics; calibrate against reviewed evaluation runs.
    "assumption_confidence_cap": 0.5,
    "claim_support_confidence_threshold": 0.5,
    "non_official_competitor_weight": 0.5,
    "price_reference_ratio_limit": 10.0,
}


def _score_demand(count: int) -> tuple[float, str]:
    thresholds = SCORING_CONFIG["demand_ok_evidence_counts"]
    value = sum(count >= threshold for threshold in thresholds)
    return float(value), f"1 point per threshold of successful evidence met: {thresholds}."


def _score_headroom(capture_percent: float | None) -> tuple[float, str]:
    thresholds = SCORING_CONFIG["headroom_capture_percent"]
    if capture_percent is None:
        return 0.0, "No positive TAM and annualized modeled revenue available; score 0."
    value = sum(capture_percent <= threshold for threshold in thresholds)
    return float(value), (
        f"1 point for each annualized scenario run-rate capture ceiling met: "
        f"{thresholds}%; this is not a growth forecast."
    )


def _score_competition(
    weighted_count: float,
    evidence_count: int,
) -> tuple[float, str]:
    bands = SCORING_CONFIG["competitor_count_bands"]
    if weighted_count == 0:
        value = 2.0
        rule = "No competitors were found; absence is not evidence of absence."
    elif weighted_count <= bands[1]:
        value = 5.0
        rule = f"Weighted competitor count up to {bands[1]}: 5."
    elif weighted_count <= bands[2]:
        value = 4.0
        rule = f"Weighted competitor count up to {bands[2]}: 4."
    elif weighted_count <= bands[3]:
        value = 3.0
        rule = f"Weighted competitor count up to {bands[3]}: 3."
    elif weighted_count <= bands[4]:
        value = 2.0
        rule = f"Weighted competitor count up to {bands[4]}: 2."
    else:
        value = 1.0
        rule = f"Weighted competitor count above {bands[4]}: 1."

    minimum_competitors = SCORING_CONFIG["minimum_competitors_for_uncapped"]
    minimum_evidence = SCORING_CONFIG["minimum_competitor_evidence"]
    if weighted_count < minimum_competitors or evidence_count < minimum_evidence:
        cap = SCORING_CONFIG["competition_confidence_cap"]
        value = min(value, cap)
        rule += (
            f" Fewer than {minimum_competitors} competitors or fewer than "
            f"{minimum_evidence} supporting evidence items; score capped at {cap:g} "
            "because absence or thin evidence is not proof of low competition."
        )
    return value, rule


def _score_unit_economics(ratio: float | None) -> tuple[float, str]:
    thresholds = SCORING_CONFIG["ltv_cac_thresholds"]
    if ratio is None or not isfinite(ratio):
        return 0.0, "LTV:CAC is unavailable; score 0."
    value = sum(ratio >= threshold for threshold in thresholds)
    return float(value), f"Thresholds are LTV:CAC >= {thresholds}."


def _score_model_unit_economics(
    model: Mapping[str, object] | None,
    subscription_ratio: float | None,
) -> tuple[float, str, float | None]:
    model_type = model.get("model_type") if model is not None else None
    if model_type == "subscription":
        value, rule = _score_unit_economics(subscription_ratio)
        return value, rule, subscription_ratio
    if model_type not in {"transactional", "services", "restaurant"}:
        return 0.0, "A supported financial model is unavailable; score 0.", None
    if model is None or model.get("status") != "ready":
        return 0.0, "Unit-economics inputs are incomplete or underfunded; score 0.", None
    contribution = model.get(
        "contribution_margin_per_unit",
        model.get("contribution_margin_per_order"),
    )
    operating_profit = model.get("operating_profit_loss")
    if (
        not isinstance(contribution, (int, float))
        or isinstance(contribution, bool)
        or not isinstance(operating_profit, (int, float))
        or isinstance(operating_profit, bool)
    ):
        return 0.0, "Contribution and operating result are unavailable; score 0.", None
    if contribution <= 0:
        return (
            0.0,
            "Modeled contribution per unit is not positive; the unit economics do not cover variable cost.",
            None,
        )
    if operating_profit > 0:
        return (
            4.0,
            "Scenario has positive contribution and operating profit; this is not evidence of customer demand.",
            None,
        )
    if operating_profit == 0:
        return (
            3.0,
            "Scenario reaches operating break-even with positive contribution; this is not evidence of customer demand.",
            None,
        )
    return (
        2.0,
        "Scenario has positive contribution but does not yet cover monthly fixed costs.",
        None,
    )


def _score_feasibility(
    runway: float | None,
    build_months: float,
    regulatory_flag: bool | None,
) -> tuple[float, str]:
    if runway is None:
        return 0.0, "Runway is unavailable; score 0."
    if runway < build_months:
        return 0.0, "Runway shorter than build period: 0."
    buffer = runway - build_months
    thresholds = SCORING_CONFIG["feasibility_months_beyond_build"]
    value = 1 + sum(buffer >= threshold for threshold in thresholds)
    rule = (
        f"Score increases at {thresholds} months beyond build; "
        "runway shorter than build scores 0."
    )
    if regulatory_flag is True:
        penalty = SCORING_CONFIG["regulatory_feasibility_penalty"]
        value = max(0.0, value - penalty)
        rule += f" Regulatory flag applies a {penalty}-point penalty."
    elif regulatory_flag is None:
        rule += " Regulatory status is missing."
    return float(value), rule


def _score_risk_exposure(
    exposures: Sequence[dict[str, object]] | None,
) -> tuple[float, str, list[object] | None]:
    if exposures is None:
        return 0.0, "Risk assessment is missing; score 0.", None
    values = [
        value
        for item in exposures
        if isinstance((value := item.get("exposure")), (int, float))
        and not isinstance(value, bool)
    ]
    if not values:
        return 3.0, "No risk exposures were supplied; assign neutral 3.", []
    thresholds = SCORING_CONFIG["risk_exposure_thresholds"]
    maximum = max(values)
    score = max(0, 5 - sum(maximum >= threshold for threshold in thresholds))
    return float(score), (
        f"Score starts at 5 and loses 1 per maximum-exposure threshold met: {thresholds}."
    ), values


def _confidence_inputs(
    evidence: Sequence[Evidence],
    node_status: Mapping[str, str],
    *,
    finance: FinanceInputs | UnitEconomicsFinanceInputs | RestaurantFinanceInputs | None = None,
    finance_model: Mapping[str, object] | None = None,
    market_findings: Mapping[str, object] | None = None,
    named_competitors: Sequence[str] = (),
    finance_placeholders: Sequence[str] = (),
    market_size: NumericClaim | None = None,
    product_price: NumericClaim | None = None,
    product_build_months: NumericClaim | None = None,
    finance_placeholder_values: Mapping[str, NumericClaim] | None = None,
    marketing_strategy: Mapping[str, object] | None = None,
    risk_items: Sequence[Mapping[str, object]] = (),
    founder_funding_ask: float | None = None,
) -> dict[str, object]:
    successful_evidence = sum(item.status == "ok" for item in evidence)
    evidence_coverage = successful_evidence / len(evidence) if evidence else 0.0
    successful_ids = {item.id for item in evidence if item.status == "ok"}
    market_citations = _cited_market_evidence(market_findings, successful_ids)
    finance_model_computed = (
        finance_model is not None
        and finance_model.get("status") in {"ready", "underfunded"}
        and all(
            name in finance_model
            for name in (
                "monthly_revenue",
                "operating_profit_loss",
                "initial_investment",
                "funds_available",
            )
        )
        and not finance_placeholders
    )
    finance_inputs_valid = finance is not None and finance_model_computed
    meaningful_outputs = {
        "market": bool(market_citations),
        "competitors": bool(named_competitors),
        "finance": finance_model_computed and finance_inputs_valid,
    }
    healthy_by_node = {
        node: node_status.get(node) == "ok"
        and meaningful_outputs.get(node, True)
        for node in CORE_NODES
    }
    healthy_nodes = sum(healthy_by_node.values())
    node_health_share = healthy_nodes / len(CORE_NODES)
    successful_ids = {item.id for item in evidence if item.status == "ok"}
    placeholders = finance_placeholder_values or {}
    claims: dict[str, NumericClaim] = {}
    if product_price is not None:
        claims["price"] = product_price
    elif isinstance(finance, FinanceInputs) and finance.price is not None:
        claims["price"] = finance.price
    elif isinstance(finance, UnitEconomicsFinanceInputs) and finance.price_per_unit is not None:
        claims["price_per_unit"] = finance.price_per_unit
    elif isinstance(finance, RestaurantFinanceInputs) and finance.price is not None:
        claims["price"] = finance.price
    elif "price" in placeholders:
        claims["price"] = placeholders["price"]
    if market_size is not None:
        claims["market_size"] = market_size
    if product_build_months is not None:
        claims["build_months"] = product_build_months
    elif isinstance(finance, FinanceInputs) and finance.build_months is not None:
        claims["build_months"] = finance.build_months
    elif "build_months" in placeholders:
        claims["build_months"] = placeholders["build_months"]
    if finance is not None:
        for name, value in finance.model_dump().items():
            if isinstance(value, dict) and "value" in value and "tag" in value:
                claims[name] = NumericClaim.model_validate(value)
    claims.update({
        name: value
        for name, value in placeholders.items()
        if name not in claims
    })
    evidence_backed_claims = sum(
        claim.tag == "evidence"
        and claim.evidence_id in successful_ids
        for claim in claims.values()
    )
    claim_support_ratio = (
        evidence_backed_claims / len(claims) if claims else 0.0
    )
    data_confidence = evidence_coverage * node_health_share
    scenario_assumptions = [
        name for name, claim in claims.items() if claim.tag == "assumption"
    ]
    channels = (
        marketing_strategy.get("channels", [])
        if marketing_strategy is not None
        else []
    )
    launch_phases = (
        marketing_strategy.get("launch_plan_90_days", [])
        if marketing_strategy is not None
        else []
    )
    target_segments = (
        marketing_strategy.get("target_segments", [])
        if marketing_strategy is not None
        else []
    )
    marketing_budget = (
        marketing_strategy.get("monthly_budget", {})
        if marketing_strategy is not None
        else {}
    )
    marketing_budget_known = (
        isinstance(marketing_budget, Mapping)
        and isinstance(marketing_budget.get("amount"), (int, float))
        and not isinstance(marketing_budget.get("amount"), bool)
        and marketing_budget.get("label") != "not_estimated"
    )
    risk_details_complete = sum(
        all(
            isinstance(item.get(field), str) and bool(item.get(field, "").strip())
            for field in (
                "local_reason",
                "early_warning_sign",
                "mitigation",
                "mitigation_cost_note",
                "rating_basis",
            )
        )
        for item in risk_items
    )
    return {
        "formula": (
            "evidence_coverage * node_health_share; claim_support_ratio does not "
            "multiply confidence and caps it when below the configured threshold. Market "
            "requires a successful cited insight, competitors require at least "
            "one named competitor, and finance requires valid inputs plus a "
            "computed model; all also require node status ok. Final confidence "
            "is capped for insufficient data or when all numeric claims are assumptions."
        ),
        "successful_evidence": successful_evidence,
        "total_evidence": len(evidence),
        "evidence_coverage": evidence_coverage,
        "evidence_backed_numeric_claims": evidence_backed_claims,
        "numeric_claim_count": len(claims),
        "claim_support_ratio": claim_support_ratio,
        "claim_support_confidence_threshold": (
            SCORING_CONFIG["claim_support_confidence_threshold"]
        ),
        "scenario_assumptions": scenario_assumptions,
        "healthy_core_nodes": healthy_nodes,
        "core_node_count": len(CORE_NODES),
        "healthy_nodes": healthy_by_node,
        "market_cited_insight_count": len(market_citations),
        "competitor_count": len(named_competitors),
        "finance_inputs_valid": finance_inputs_valid,
        "finance_model_computed": finance_model_computed,
        "finance_placeholders": list(finance_placeholders),
        "marketing_strategy_complete": bool(
            target_segments and channels and launch_phases and marketing_budget_known
        ),
        "marketing_budget_known": marketing_budget_known,
        "risk_detail_coverage": (
            risk_details_complete / len(risk_items) if risk_items else 0.0
        ),
        "risk_detail_count": len(risk_items),
        "founder_funding_ask_supplied": founder_funding_ask is not None,
        "node_health_share": node_health_share,
        "raw_data_confidence": data_confidence,
        "data_confidence": data_confidence,
    }


def evidence_confidence(
    evidence: Sequence[Evidence],
    node_status: Mapping[str, str] | None = None,
) -> float:
    """Evidence coverage multiplied by the share of healthy core nodes."""
    return float(_confidence_inputs(evidence, node_status or {})["data_confidence"])


def _cited_market_evidence(
    findings: Mapping[str, object] | None,
    successful_ids: set[str],
) -> set[str]:
    if findings is None:
        return set()
    cited: set[str] = set()
    for key in ("demand_signals", "pain_points"):
        insights = findings.get(key, [])
        if not isinstance(insights, list):
            continue
        for insight in insights:
            if not isinstance(insight, Mapping):
                continue
            ids = insight.get("evidence_ids", [])
            if isinstance(ids, list):
                cited.update(
                    item for item in ids
                    if isinstance(item, str) and item in successful_ids
                )
    return cited


def score_startup(
    finance: FinanceInputs | UnitEconomicsFinanceInputs | RestaurantFinanceInputs | None,
    evidence: Sequence[Evidence],
    tam: NumericClaim | None = None,
    named_competitors: Sequence[str] = (),
    *,
    competitor_evidence_ids: Sequence[str] = (),
    competitor_support_classes: Sequence[str] = (),
    product_price: NumericClaim | None = None,
    product_build_months: NumericClaim | None = None,
    regulatory_flag: bool | None = None,
    risk_exposure: Sequence[dict[str, object]] | None = None,
    node_status: Mapping[str, str] | None = None,
    finance_model: Mapping[str, object] | None = None,
    market_findings: Mapping[str, object] | None = None,
    finance_placeholders: Sequence[str] = (),
    finance_placeholder_values: Mapping[str, NumericClaim] | None = None,
    cost_benchmarks: Sequence[Mapping[str, object]] = (),
    marketing_strategy: Mapping[str, object] | None = None,
    risk_items: Sequence[Mapping[str, object]] = (),
    founder_funding_ask: float | None = None,
) -> Scorecard:
    """Return a reproducible rubric score using supplied values only."""
    successful_evidence = [item for item in evidence if item.status == "ok"]
    monthly_revenue_value = (
        finance_model.get("monthly_revenue")
        if finance_model is not None
        else None
    )
    if (
        not isinstance(monthly_revenue_value, (int, float))
        or isinstance(monthly_revenue_value, bool)
    ):
        projection = (
            three_year_projection(finance)
            if isinstance(finance, FinanceInputs)
            else []
        )
        monthly_revenue_value = (
            float(projection[0]["revenue"]) / 12
            if projection
            else None
        )
    annualized_revenue = (
        float(monthly_revenue_value) * 12
        if monthly_revenue_value is not None
        else None
    )
    capture = (
        annualized_revenue / tam.value * 100
        if annualized_revenue is not None and tam is not None and tam.value > 0
        else None
    )

    successful_ids = {item.id for item in successful_evidence}
    cited_market_ids = _cited_market_evidence(market_findings, successful_ids)
    market_status = (node_status or {}).get("market", "missing")
    demand, demand_rule = _score_demand(len(cited_market_ids))
    if market_status != "ok":
        demand = min(demand, 1.0)
        demand_rule = (
            f"Market node is {market_status}; score is capped at 1 and uses "
            "only unique successful evidence cited by demand signals or pain points."
        )
    elif not cited_market_ids:
        demand = 0.0
        demand_rule = (
            "No successful evidence is cited by market demand signals or pain points; score 0."
        )
    else:
        demand_rule = (
            f"{demand_rule} Counts {len(cited_market_ids)} unique successful evidence "
            "items cited by market demand signals or pain points."
        )
    headroom, headroom_rule = _score_headroom(capture)
    cited_competitor_ids = sorted(
        set(competitor_evidence_ids) & successful_ids
    )
    non_official_weight = SCORING_CONFIG["non_official_competitor_weight"]
    support_classes = list(competitor_support_classes)
    if not support_classes:
        support_classes = ["official_or_product_page"] * len(named_competitors)
    support_classes = support_classes[:len(named_competitors)]
    support_classes.extend(
        ["other"] * max(0, len(named_competitors) - len(support_classes))
    )
    weighted_competitor_count = sum(
        1.0 if support_class == "official_or_product_page"
        else non_official_weight if support_class == "third_party_list"
        else 0.0
        for support_class in support_classes
    )
    competition, competition_rule = _score_competition(
        weighted_competitor_count,
        len(cited_competitor_ids),
    )
    unit_ratio = (
        ltv_to_cac(finance)
        if isinstance(finance, FinanceInputs) and "price" not in finance_placeholders
        else None
    )
    unit_economics, unit_rule, unit_ratio = _score_model_unit_economics(
        finance_model,
        unit_ratio,
    )
    if "price" in finance_placeholders:
        unit_rule =         "Price is a placeholder; subscription LTV:CAC is withheld."
    build_months = max(
        0.0,
        product_build_months.value
        if product_build_months is not None
        else (
            finance.build_months.value
            if isinstance(finance, FinanceInputs) and finance.build_months is not None
            else 0.0
        ),
    )
    runway = (
        finance_model.get("runway_months")
        if finance_model is not None
        and isinstance(finance_model.get("runway_months"), (int, float))
        and not isinstance(finance_model.get("runway_months"), bool)
        and "build_months" not in finance_placeholders
        else None
    )
    feasibility, feasibility_rule = _score_feasibility(
        runway, build_months, regulatory_flag
    )
    if "build_months" in finance_placeholders:
        feasibility_rule = "Build duration is a placeholder; runway is withheld."
    risk_score, risk_rule, exposures = _score_risk_exposure(
        risk_exposure
    )

    confidence = _confidence_inputs(
        evidence,
        node_status or {},
        finance=finance,
        finance_model=finance_model,
        market_findings=market_findings,
        named_competitors=named_competitors,
        finance_placeholders=finance_placeholders,
        market_size=tam,
        product_price=product_price,
        product_build_months=product_build_months,
        finance_placeholder_values=finance_placeholder_values,
        marketing_strategy=marketing_strategy,
        risk_items=risk_items,
        founder_funding_ask=founder_funding_ask,
    )
    core_unhealthy = len(CORE_NODES) - int(confidence["healthy_core_nodes"])
    invalid_finance = (
        finance_model is None or finance_model.get("status") != "ready"
    )
    insufficient_data = (
        core_unhealthy >= 2
        or bool(finance_placeholders)
        or invalid_finance
    )
    confidence_inputs = confidence
    confidence_labels: list[str] = []
    if isinstance(finance, FinanceInputs):
        critical_names = (
            "price",
            "expected_customers",
            "gross_margin",
            "fixed_monthly_costs",
            "initial_investment",
            "funds_available",
        )
    elif isinstance(finance, UnitEconomicsFinanceInputs):
        critical_names = (
            "price_per_unit",
            "monthly_units",
            "variable_cost_per_unit",
            "fixed_monthly_costs",
            "initial_investment",
            "funds_available",
        )
    else:
        critical_names = (
            "price",
            "monthly_orders",
            "variable_cost_per_order",
            "fixed_monthly_costs",
            "initial_investment",
            "funds_available",
        )
    critical_claims = {
        name: (
            getattr(finance, name)
            if finance is not None and hasattr(finance, name)
            else (finance_placeholder_values or {}).get(name)
        )
        for name in critical_names
    }
    critical_assumptions = all(
        claim is None
        or claim.tag != "evidence"
        or claim.evidence_id not in successful_ids
        for claim in critical_claims.values()
    )
    below_claim_support_threshold = (
        float(confidence["claim_support_ratio"])
        < SCORING_CONFIG["claim_support_confidence_threshold"]
    )
    raw_confidence = float(confidence["data_confidence"])
    confidence_cap = 1.0
    if below_claim_support_threshold:
        confidence_cap = min(
            confidence_cap,
            SCORING_CONFIG["assumption_confidence_cap"],
        )
        confidence_labels.append("capped: assumption-based")
    if insufficient_data:
        confidence_cap = min(
            confidence_cap,
            SCORING_CONFIG["insufficient_data_confidence_cap"],
        )
        confidence_labels.append("capped: insufficient data")
    if confidence_labels:
        confidence_inputs = {
            **confidence,
            "raw_data_confidence": raw_confidence,
            "data_confidence": min(raw_confidence, confidence_cap),
            "confidence_cap": confidence_cap,
            "confidence_label": confidence_labels[-1],
            "confidence_labels": confidence_labels,
        }
    if cost_benchmarks:
        bench_total = len(cost_benchmarks)
        bench_sourced = sum(item.get("label") == "sourced" for item in cost_benchmarks)
        bench_estimate = sum(item.get("label") == "estimate" for item in cost_benchmarks)
        bench_ratio = bench_sourced / bench_total
        confidence_inputs["cost_benchmark_total"] = bench_total
        confidence_inputs["cost_benchmark_sourced"] = bench_sourced
        confidence_inputs["cost_benchmark_estimate"] = bench_estimate
        confidence_inputs["cost_benchmark_sourced_ratio"] = round(bench_ratio, 3)
        if bench_estimate > 0 and bench_ratio < 0.5:
            penalty_factor = 0.7 + (0.3 * bench_ratio)
            current_conf = float(confidence_inputs["data_confidence"])
            confidence_inputs["data_confidence"] = round(current_conf * penalty_factor, 4)
            confidence_labels.append("lowered: unsourced cost estimates")
            confidence_inputs["confidence_label"] = confidence_labels[-1]
            confidence_inputs["confidence_labels"] = confidence_labels

    values = {
        "demand_signal": (
            demand,
            demand_rule,
            {
                "market_node_status": market_status,
                "cited_successful_market_evidence": len(cited_market_ids),
                "evidence_ids": sorted(cited_market_ids),
            },
        ),
        "market_headroom": (
            headroom,
            headroom_rule,
            {
                "tam": tam.value if tam is not None else None,
                "annualized_revenue_run_rate": annualized_revenue,
                "capture_percent": capture,
            },
        ),
        "competition": (
            competition,
            competition_rule,
            {
                "named_competitors": list(named_competitors),
                "support_classes": support_classes,
                "weighted_competitor_count": weighted_competitor_count,
                "non_official_competitor_weight": non_official_weight,
                "supporting_evidence_count": len(cited_competitor_ids),
                "supporting_evidence_ids": cited_competitor_ids,
            },
        ),
        "unit_economics": (
            unit_economics,
            unit_rule,
            {"ltv_cac": unit_ratio},
        ),
        "feasibility": (
            feasibility,
            feasibility_rule,
            {
                "runway_months": runway,
                "build_months": build_months,
                "regulatory_flag": regulatory_flag,
            },
        ),
        "risk_exposure": (
            risk_score,
            risk_rule,
            {"exposures": exposures},
        ),
    }
    weights = SCORING_CONFIG["weights"]
    total = round(
        sum(values[name][0] * weights[name] for name in values),
        2,
    )
    verdict_thresholds = SCORING_CONFIG["verdict_thresholds"]
    if total < verdict_thresholds["pivot_below"]:
        verdict = "PIVOT"
    elif total >= verdict_thresholds["go_at_or_above"]:
        verdict = "GO"
    else:
        verdict = "NEEDS WORK"
    if insufficient_data:
        verdict = "INSUFFICIENT DATA"
    elif critical_assumptions and verdict == "GO":
        verdict = "NEEDS WORK"
        confidence_inputs["verdict_label"] = "assumption-based"
    elif critical_assumptions:
        confidence_inputs["verdict_label"] = "assumption-based"

    return Scorecard(
        criteria={
            name: {
                "value": value,
                "weight": weights[name],
                "rule": rule,
                "inputs": inputs,
            }
            for name, (value, rule, inputs) in values.items()
        },
        total=total,
        verdict=verdict,
        data_confidence=float(confidence_inputs["data_confidence"]),
        confidence_inputs=confidence_inputs,
        insufficient_data=insufficient_data,
    )
