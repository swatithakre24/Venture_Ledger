"""Compact, non-duplicated context for report and pitch synthesis prompts."""

from typing import Any

from app.graph.state import GraphState


def _value(value: object, key: str) -> object:
    return getattr(value, key, None)


def _dump(value: object) -> dict[str, Any] | None:
    dump = getattr(value, "model_dump", None)
    if not callable(dump):
        return None
    result = dump(exclude_none=True)
    return result if isinstance(result, dict) else None


def _financial_summary(state: GraphState) -> dict[str, Any]:
    model = state.get("finance_model", {})
    scenario_names = (
        "monthly_revenue",
        "monthly_variable_costs",
        "variable_cost_percent",
        "monthly_gross_profit",
        "monthly_fixed_costs",
        "gross_margin_percent",
        "monthly_profit",
        "break_even_monthly_units",
        "break_even_units_per_day",
        "payback_months_ramped",
        "payback_reason",
        "payback_status",
        "variable_cost_per_unit",
        "variable_cost_basis",
        "expected_acquisition_cost_per_new_customer",
        "acquisition_cost_basis",
        "peak_funding_deficit",
        "industry_margin_comparison",
        "industry_payback_comparison",
        "owner_pay_status",
        "owner_pay_basis",
        "volume_validation_status",
        "reachable_monthly_demand",
        "monthly_capacity",
        "monthly_volume_basis",
        "reachable_demand_basis",
        "capacity_basis",
        "ramp_up_basis",
    )
    scenarios = model.get("scenarios", {})
    compact_scenarios: dict[str, dict[str, object]] = {}
    if isinstance(scenarios, dict):
        for name in ("conservative", "base", "optimistic"):
            legacy_name = {
                "conservative": "low",
                "optimistic": "high",
            }.get(name, name)
            scenario = scenarios.get(name, scenarios.get(legacy_name))
            if not isinstance(scenario, dict):
                continue
            investment = scenario.get("startup_investment")
            investment = investment if isinstance(investment, dict) else {}
            compact_scenarios[name] = {
                "status": scenario.get("status"),
                "missing_inputs": scenario.get("missing_inputs", []),
                "currency": scenario.get("currency"),
                "unit": scenario.get("unit"),
                "selling_price": scenario.get("selling_price"),
                "selling_price_label": scenario.get("selling_price_label"),
                "selling_price_basis": scenario.get("selling_price_basis"),
                "monthly_volume": scenario.get("monthly_volume"),
                **{
                    key: scenario.get(key)
                    for key in scenario_names
                },
                "startup_investment": {
                    key: investment.get(key)
                    for key in (
                        "capex_subtotal",
                        "working_capital_6m",
                        "contingency_rate",
                        "contingency",
                        "total_investment_required",
                        "label",
                    )
                },
                "cost_items": [
                    {
                        key: item.get(key)
                        for key in (
                            "category",
                            "item",
                            "unit",
                            "amount",
                            "percent_of_price",
                            "label",
                            "basis",
                            "included_in_total",
                            "requires_input",
                            "evidence_id",
                            "url",
                        )
                    }
                    for item in [
                        *(
                            investment.get("items", [])
                            if isinstance(investment.get("items"), list)
                            else []
                        ),
                        *(
                            scenario.get("fixed_cost_items", [])
                            if isinstance(scenario.get("fixed_cost_items"), list)
                            else []
                        ),
                        *(
                            scenario.get("variable_cost_items", [])
                            if isinstance(scenario.get("variable_cost_items"), list)
                            else []
                        ),
                    ]
                    if isinstance(item, dict)
                ] if name == "base" else [],
            }
    owner_decision = model.get("owner_decision") or state.get("owner_decision", {})
    if not isinstance(owner_decision, dict):
        owner_decision = {}
    return {
        "status": model.get("status"),
        "scenario_status": model.get("scenario_status"),
        "model_type": model.get("model_type"),
        "currency": model.get("currency"),
        "unit": model.get("unit"),
        "owner_pay_status": model.get("owner_pay_status"),
        "owner_pay_basis": model.get("owner_pay_basis"),
        "industry_benchmarks": model.get("industry_benchmarks"),
        "ramp_up_basis": model.get("ramp_up_basis"),
        "missing_inputs": model.get("scenario_missing_inputs")
        or model.get("missing_inputs", []),
        "scenarios": compact_scenarios,
        "owner_decision": {
            key: owner_decision.get(key)
            for key in ("status", "verdict", "reasons", "missing_inputs", "max_commit_now")
        },
        "finance_inputs": _dump(state.get("finance_inputs")),
    }


def _top_risks(state: GraphState, limit: int = 4) -> list[dict[str, object]]:
    risks = state.get("risk_register")
    if risks is None:
        return []
    exposures = {
        exposure.description: exposure.exposure
        for exposure in state.get("risk_exposure") or []
    }
    ordered = sorted(
        risks.risks,
        key=lambda risk: (
            -exposures.get(risk.description, risk.likelihood * risk.impact),
            risk.description.casefold(),
        ),
    )
    return [
        {
            "description": risk.description,
            "category": risk.category,
            "likelihood": risk.likelihood,
            "impact": risk.impact,
            "local_reason": risk.local_reason,
            "early_warning_sign": risk.early_warning_sign,
            "mitigation": risk.mitigation,
            "mitigation_cost": _dump(risk.mitigation_cost),
            "mitigation_cost_note": risk.mitigation_cost_note,
            "rating_basis": risk.rating_basis,
            "evidence_ids": risk.evidence_ids,
            "assumption": risk.assumption,
        }
        for risk in ordered[:limit]
    ]


def build_prompt_context(state: GraphState) -> dict[str, object]:
    """Summarize shared state while leaving source text in one evidence appendix."""
    plan = state.get("plan")
    market = state.get("market")
    product = state.get("product")
    competitors = state.get("competitors", [])
    scorecard = state.get("scorecard")
    finance = _financial_summary(state)
    top_risks = _top_risks(state)
    owner_decision = finance.get("owner_decision", {})

    market_summary: dict[str, object] | None = None
    if market is not None:
        market_summary = {
            "summary": market.summary,
            "summary_evidence_ids": market.summary_evidence_ids,
            "demand_signals": [
                {
                    "finding": item.text,
                    "evidence_ids": item.evidence_ids,
                }
                for item in market.demand_signals[:5]
            ],
            "pain_points": [
                {
                    "finding": item.text,
                    "evidence_ids": item.evidence_ids,
                }
                for item in market.pain_points[:5]
            ],
            "market_size_estimate": _dump(market.market_size_estimate),
            "market_size_methodology": market.market_size_methodology,
            "trend_direction": market.trend_direction,
        }

    marketing_benchmarks = [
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
        for item in state.get("cost_benchmarks", [])
        if "marketing" in item.category.casefold()
        or "advertising" in item.category.casefold()
    ]

    customer_profile = _dump(state.get("customer_profile"))
    scorecard_summary = None
    if scorecard is not None and not scorecard.insufficient_data:
        scorecard_summary = {
            "verdict": scorecard.verdict,
            "total": scorecard.total,
            "data_confidence": scorecard.data_confidence,
            "insufficient_data": scorecard.insufficient_data,
            "dimensions": {
                name: {
                    "value": criterion.value,
                    "weight": criterion.weight,
                    "rule": criterion.rule,
                }
                for name, criterion in scorecard.criteria.items()
            },
        }

    decision_critical = {
        "business_verdict": (
            scorecard.verdict
            if scorecard is not None and not scorecard.insufficient_data
            else "Validate first"
            if scorecard is not None
            else owner_decision.get("verdict")
            if isinstance(owner_decision, dict)
            else None
        ),
        "finance_summary": finance,
        "top_risks": top_risks,
    }

    return {
        "idea": state.get("idea", ""),
        "plan": {
            key: _value(plan, key)
            for key in (
                "normalized_idea",
                "category",
                "geography",
                "city",
                "locality",
                "country",
                "venture_type",
                "target_customer",
                "revenue_model",
                "revenue_unit",
                "currency",
            )
        }
        if plan is not None
        else None,
        "market_summary": market_summary,
        "competitor_summary": {
            "competitors": [
                {
                    "name": item.name,
                    "type": item.competitor_type,
                    "location": item.location,
                    "price_range": item.price_range,
                    "positioning": item.positioning,
                    "strengths": item.strengths[:3],
                    "weaknesses": item.weaknesses[:3],
                    "evidence_ids": item.evidence_ids,
                }
                for item in competitors[:12]
            ],
            "comparison": state.get("competitor_comparison", ""),
            "where_to_win": state.get("competitor_where_to_win", [])[:5],
            "search_summary": state.get("competitor_search_summary", ""),
        },
        "product_summary": {
            "positioning": product.positioning,
            "ideal_customer": product.ideal_customer,
            "pricing_hypothesis": _dump(product.pricing_hypothesis),
            "mvp_features": _dump(product.mvp_features),
            "roadmap": [
                {
                    "name": phase.name,
                    "outcome": phase.outcome,
                    "months": _dump(phase.months),
                }
                for phase in product.roadmap[:6]
            ],
            "build_months": _dump(product.build_months),
            "competitor_gaps": [
                {
                    "competitor_name": gap.competitor_name,
                    "gap": gap.gap,
                    "evidence_ids": gap.evidence_ids,
                }
                for gap in product.competitor_gaps[:8]
            ],
        }
        if product is not None
        else None,
        "customer_profile": customer_profile,
        "marketing_summary": {
            "strategy": (
                _dump(product.marketing_strategy)
                if product is not None
                else None
            ),
            "cost_benchmarks": marketing_benchmarks,
        },
        "scorecard_summary": scorecard_summary,
        "agent_status": state.get("node_status", {}),
        "decision_critical": decision_critical,
    }
