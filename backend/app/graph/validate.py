from math import isclose

from app.core_logic.checks import validate_analysis
from app.core_logic.retry import nodes_to_retry
from app.core_logic.scoring import score_startup
from app.core_logic.state import (
    FinanceInputs,
    Issue,
    RestaurantFinanceInputs,
    UnitEconomicsFinanceInputs,
)
from app.graph.common import node_failure_reason
from app.graph.market import _check_market_size
from app.graph.state import GraphState


async def validate_node(state: GraphState) -> dict[str, object]:
    try:
        finance_inputs = state.get("finance_inputs")
        evidence = state.get("evidence", [])
        market = state.get("market")
        tam = market.market_size_estimate if market is not None else None
        competitors = state.get("competitors", [])
        product = state.get("product")
        plan = state.get("plan")
        risk_register = state.get("risk_register")
        node_status = state.get("node_status") or {}
        risk_degraded = node_status.get("risk") == "degraded"
        product_price = (
            product.pricing_hypothesis.amount
            if product is not None
            else None
        )
        preliminary_issues: list[Issue] = []
        finance_model = state.get("finance_model", {})
        if product is not None:
            budget = product.marketing_strategy.monthly_budget
            scenarios = (
                finance_model.get("scenarios", {})
                if isinstance(finance_model, dict)
                else {}
            )
            base_scenario = (
                scenarios.get("base", {})
                if isinstance(scenarios, dict)
                else {}
            )
            fixed_cost_items = (
                base_scenario.get("fixed_cost_items", [])
                if isinstance(base_scenario, dict)
                else []
            )
            marketing_amounts = [
                item.get("amount")
                for item in fixed_cost_items
                if isinstance(item, dict)
                and any(
                    label in str(item.get("category", "")).casefold()
                    for label in ("marketing", "advertising", "ad_cost")
                )
                and isinstance(item.get("amount"), (int, float))
                and not isinstance(item.get("amount"), bool)
            ]
            if budget.amount is not None and marketing_amounts and not isclose(
                budget.amount,
                sum(marketing_amounts),
                abs_tol=0.01,
            ):
                preliminary_issues.append(Issue(
                    target_node="finance",
                    severity="blocker",
                    message=(
                        "Marketing budget does not match the base finance scenario."
                    ),
                ))
        if risk_register is not None and any(
            not risk.local_reason
            or not risk.early_warning_sign
            or not risk.mitigation
            or not risk.mitigation_cost_note
            or not risk.rating_basis
            for risk in risk_register.risks
        ):
            preliminary_issues.append(Issue(
                target_node="risk",
                severity="warning",
                message="One or more risks are missing local screening or mitigation details.",
            ))
        if plan is not None:
            if finance_inputs is not None and finance_inputs.currency != plan.currency:
                preliminary_issues.append(Issue(
                    target_node="finance",
                    severity="blocker",
                    message=(
                        f"Currency mismatch: finance uses {finance_inputs.currency}, "
                        f"but the plan requires {plan.currency}."
                    ),
                ))
            if product is not None and (
                product.pricing_hypothesis.currency != plan.currency
                or (
                    product.pricing_hypothesis.amount.currency is not None
                    and product.pricing_hypothesis.amount.currency != plan.currency
                )
            ):
                preliminary_issues.append(Issue(
                    target_node="product",
                    severity="blocker",
                    message=(
                        f"Currency mismatch: report pricing must use plan currency "
                        f"{plan.currency}."
                    ),
                ))
            if tam is not None and tam.currency is not None and tam.currency != plan.currency:
                preliminary_issues.append(Issue(
                    target_node="market",
                    severity="blocker",
                    message=(
                        f"Currency mismatch: market size uses {tam.currency}, "
                        f"but the plan requires {plan.currency}."
                    ),
                ))
            finance_price = (
                finance_inputs.price_per_unit
                if isinstance(finance_inputs, UnitEconomicsFinanceInputs)
                else finance_inputs.price
                if isinstance(finance_inputs, (FinanceInputs, RestaurantFinanceInputs))
                else None
            )
            if finance_price is not None and (
                finance_price.currency is not None
                and finance_price.currency != plan.currency
            ):
                preliminary_issues.append(Issue(
                    target_node="finance",
                    severity="blocker",
                    message="Finance price does not use the plan currency.",
                ))
            if finance_inputs is not None:
                financial_names = (
                    (
                        "cac",
                        "fixed_monthly_costs",
                        "initial_investment",
                        "funds_available",
                    )
                    if isinstance(finance_inputs, FinanceInputs)
                    else (
                        "variable_cost_per_unit",
                        "fixed_monthly_costs",
                        "initial_investment",
                        "funds_available",
                    )
                    if isinstance(finance_inputs, UnitEconomicsFinanceInputs)
                    else (
                        "variable_cost_per_order",
                        "fixed_monthly_costs",
                        "initial_investment",
                        "funds_available",
                    )
                )
                for name in financial_names:
                    claim = getattr(finance_inputs, name)
                    if (
                        claim is not None
                        and claim.currency is not None
                        and claim.currency != plan.currency
                    ):
                        preliminary_issues.append(Issue(
                            target_node="finance",
                            severity="blocker",
                            message=(
                                f"Currency mismatch: finance {name} uses "
                                f"{claim.currency}, not {plan.currency}."
                            ),
                        ))
            else:
                for name, claim in state.get("finance_placeholders", {}).items():
                    if claim.currency is not None and claim.currency != plan.currency:
                        preliminary_issues.append(Issue(
                            target_node="finance",
                            severity="blocker",
                            message=(
                                f"Currency mismatch: finance placeholder {name} uses "
                                f"{claim.currency}, not {plan.currency}."
                            ),
                        ))

        if market is not None and tam is not None and finance_inputs is not None:
            tam, reason = _check_market_size(tam, finance_inputs)
            if reason:
                market = market.model_copy(update={"market_size_estimate": tam})
                preliminary_issues.append(Issue(
                    target_node="market",
                    severity="warning",
                    message=reason,
                ))
        numeric_claims = (
            [
                {"label": name, **claim}
                for name, claim in finance_inputs.model_dump().items()
                if isinstance(claim, dict)
            ]
            if finance_inputs is not None
            else [
                {"label": f"finance_{name}", **claim.model_dump()}
                for name, claim in state.get("finance_placeholders", {}).items()
            ]
        )
        if tam is not None:
            numeric_claims.append({"label": "market_size", **tam.model_dump()})
        intake = state.get("intake")
        if intake is not None and intake.funding_ask is not None:
            numeric_claims.append({
                "label": "funding_ask",
                "value": intake.funding_ask,
                "tag": "user_input",
                "basis": f"Founder intake funding_ask: {intake.funding_ask:g}",
            })
        if product is not None:
            numeric_claims.extend([
                {
                    "label": "product_price",
                    **product.pricing_hypothesis.amount.model_dump(),
                },
                {"label": "product_build_months", **product.build_months.model_dump()},
            ])
            numeric_claims.extend(
                {"label": f"roadmap_{phase.name}_months", **phase.months.model_dump()}
                for phase in product.roadmap
            )
        issues = validate_analysis(
            finance_inputs if isinstance(finance_inputs, FinanceInputs) else None,
            evidence,
            tam=tam,
            product_price=product_price,
            named_competitors=[item.name for item in competitors],
            numeric_claims=numeric_claims,
        )
        issues.extend(preliminary_issues)
        if plan is not None and (
            (
                finance_inputs is not None
                and finance_inputs.currency != plan.currency
            )
            or (
                product is not None
                and product.pricing_hypothesis.currency != plan.currency
            )
        ):
            issues.append(Issue(
                target_node="validate",
                severity="blocker",
                message="Currency mismatch across finance, product, and plan outputs.",
            ))
        scorecard = score_startup(
            finance_inputs,
            evidence,
            tam=tam,
            named_competitors=[item.name for item in competitors],
            competitor_evidence_ids=[
                evidence_id
                for competitor in competitors
                for evidence_id in competitor.evidence_ids
            ],
            competitor_support_classes=[
                item.support_class for item in competitors
            ],
            product_price=product_price,
            product_build_months=(
                product.build_months if product is not None else None
            ),
            regulatory_flag=(
                risk_register.regulatory_flag
                if risk_register is not None and not risk_degraded
                else None
            ),
            node_status=node_status,
            finance_model=state.get("finance_model", {}),
            market_findings=(
                market.model_dump() if market is not None else None
            ),
            risk_exposure=(
                [item.model_dump() for item in state.get("risk_exposure", [])]
                if state.get("risk_exposure") is not None and not risk_degraded
                else None
            ),
            finance_placeholders=state.get("finance_placeholder_fields", []),
            finance_placeholder_values=state.get("finance_placeholders", {}),
            marketing_strategy=(
                product.marketing_strategy.model_dump()
                if product is not None
                else None
            ),
            risk_items=(
                [risk.model_dump() for risk in risk_register.risks]
                if risk_register is not None and not risk_degraded
                else []
            ),
            founder_funding_ask=(
                intake.funding_ask if intake is not None else None
            ),
            cost_benchmarks=[
                item.model_dump() if hasattr(item, "model_dump") else dict(item)
                for item in (state.get("cost_benchmarks") or [])
            ],
        )
        available_nodes = {
            name for name, available in (
                ("planner", state.get("plan") is not None),
                ("market", market is not None),
                ("competitors", state.get("competitors") is not None),
                ("product", product is not None),
                ("finance", finance_inputs is not None),
                (
                    "risk",
                    risk_register is not None
                    and state.get("risk_exposure") is not None,
                ),
            )
            if available
        }
        retry_nodes = nodes_to_retry(
            issues,
            state.get("retry_count", 0),
            state.get("node_status", {}),
            available_nodes,
        )
        degraded = (
            product is None
            or risk_register is None
            or state.get("risk_exposure") is None
        )
        node_reasons: dict[str, str] = {}
        if degraded:
            missing = []
            if product is None:
                missing.append("product plan")
            if risk_register is None or state.get("risk_exposure") is None:
                missing.append("risk assessment")
            node_reasons["validate"] = (
                f"Validation is missing {' and '.join(missing)}."
            )
        result = {
            "scorecard": scorecard,
            "issues": issues,
            "current_issues": issues,
            "retry_nodes": retry_nodes,
            "node_status": {"validate": "degraded" if degraded else "ok"},
            "node_reasons": node_reasons,
        }
        if market is not None:
            result["market"] = market
        return result
    except Exception as exc:
        reason = node_failure_reason("validate", exc)
        issue = Issue(
            target_node="validate",
            severity="warning",
            message=f"Deterministic validation failed ({reason}).",
        )
        return {
            "issues": [issue],
            "current_issues": [issue],
            "retry_nodes": [],
            "node_status": {"validate": "failed"},
            "node_reasons": {"validate": reason},
        }
