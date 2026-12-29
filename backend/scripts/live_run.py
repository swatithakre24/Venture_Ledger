"""Run one explicitly approved live graph analysis and save its full report."""

import asyncio
from collections.abc import Mapping
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import settings
from app.core_logic.state import FounderIntake
from app.api.v2.persistence import (
    create_run,
    finish_run,
    initialize_runs_database,
)
from app.graph.graph import GRAPH_NODE_AGENTS, build_graph
from app.graph.schemas import Report
from app.llm import (
    get_llm_chain,
    reset_llm_runtime,
    set_llm_runtime,
    structured_call,
)
from app.tools import google_trends, hacker_news, read_url, web_search


IDEA = "AI SaaS for Indian restaurants"
SCHEMA_TO_NODE = {
    "PlanOutput": "planner",
    "MarketFindings": "market",
    "CostResearchOutput": "market",
    "CompetitorsOutput": "competitors",
    "ProductPlan": "product",
    "ProductCoreOutput": "product",
    "ProductRoadmapOutput": "product",
    "ProductTechStackOutput": "product",
    "FinanceInputs": "finance",
    "RestaurantFinanceInputs": "finance",
    "UnitEconomicsFinanceInputs": "finance",
    "RiskRegister": "risk",
    "PitchSummary": "pitch",
    "InvestorPitch": "pitch",
    "InvestorPitchDraft": "pitch",
    "FeasibilityReportDraft": "report",
}


def _aggregate_metrics(
    histories: dict[str, list[dict[str, object]]],
) -> dict[str, dict[str, object]]:
    aggregated: dict[str, dict[str, object]] = {}
    for node, history in histories.items():
        latest = history[-1]
        recorded_calls = latest.get("calls")
        calls = (
            [call for call in recorded_calls if isinstance(call, dict)]
            if isinstance(recorded_calls, list)
            else history
        )
        output_counts = [
            call["output_tokens_used"]
            for call in calls
            if isinstance(call.get("output_tokens_used"), int)
        ]
        headers: dict[str, str] = {}
        provider_errors: list[dict[str, object]] = []
        for call in calls:
            call_headers = call.get("rate_limit_headers")
            if isinstance(call_headers, Mapping):
                headers.update({
                    str(key): str(value) for key, value in call_headers.items()
                })
            errors = call.get("provider_errors")
            if isinstance(errors, list):
                provider_errors.extend(
                    item for item in errors if isinstance(item, dict)
                )
        aggregated[node] = {
            "estimated_input_tokens": sum(
                int(call.get("estimated_input_tokens", 0))
                for call in calls
                if isinstance(call.get("estimated_input_tokens"), int)
            ),
            "output_tokens_used": (
                sum(output_counts) if output_counts else None
            ),
            "max_output_tokens": latest.get("max_output_tokens"),
            "limiter_wait_seconds": round(sum(
                float(call.get("limiter_wait_seconds", 0))
                for call in calls
                if isinstance(call.get("limiter_wait_seconds"), (int, float))
            ), 3),
            "retries": sum(
                int(call.get("retries", 0))
                for call in calls
                if isinstance(call.get("retries"), int)
            ),
            "prompt_trimmed": any(
                call.get("prompt_trimmed") is True for call in calls
            ),
            "truncated": any(
                call.get("truncated") is True for call in calls
            ),
            "recovery_used": any(
                call.get("recovery_used") is True for call in calls
            ),
            "repair_retry_used": any(
                call.get("repair_retry_used") is True for call in calls
            ),
            "http_400_errors": sum(
                int(call.get("http_400_errors", 0))
                for call in calls
                if isinstance(call.get("http_400_errors"), int)
            ),
            "http_429_errors": sum(
                int(call.get("http_429_errors", 0))
                for call in calls
                if isinstance(call.get("http_429_errors"), int)
            ),
            "provider_errors": provider_errors,
            "rate_limit_headers": headers,
            "configured_tpm_limit": latest.get("configured_tpm_limit"),
            "observed_tpm_limit": latest.get("observed_tpm_limit"),
            "observed_remaining_tokens": latest.get("observed_remaining_tokens"),
            "call_count": len(calls),
            "calls": calls,
        }
    return aggregated


async def _run(
    idea: str = IDEA,
    intake: FounderIntake | None = None,
) -> dict[str, object]:
    llms = get_llm_chain()
    metrics: dict[str, dict[str, object]] = {}
    histories: dict[str, list[dict[str, object]]] = {}
    runtime_tokens = set_llm_runtime(metrics)

    async def call_model(schema, system: str, user: str):
        node = SCHEMA_TO_NODE.get(schema.__name__, schema.__name__.casefold())
        try:
            return await structured_call(
                llms[0],
                schema,
                system,
                user,
                fallback_llms=llms[1:],
            )
        finally:
            call_metrics = metrics.get(node)
            if call_metrics is not None:
                histories.setdefault(node, []).append(dict(call_metrics))

    graph = build_graph(call_model, {
        "web_search": web_search,
        "read_url": read_url,
        "hacker_news": hacker_news,
        "google_trends": google_trends,
    })
    initial_state = {
        "idea": idea,
        "intake": intake,
        "evidence": [],
        "issues": [],
        "node_status": {},
        "retry_count": 0,
    }
    graph_node_to_agent = GRAPH_NODE_AGENTS
    node_started: dict[str, float] = {}
    node_durations: dict[str, float] = {}
    final_state: Mapping[str, object] | None = None
    started_at = time.monotonic()
    try:
        async for event in graph.astream_events(initial_state, version="v2"):
            graph_node = event.get("name")
            agent = (
                graph_node_to_agent.get(graph_node)
                if isinstance(graph_node, str)
                else None
            )
            metadata = event.get("metadata")
            if (
                agent is not None
                and isinstance(metadata, Mapping)
                and metadata.get("langgraph_node") == graph_node
            ):
                event_type = event.get("event")
                run_id = event.get("run_id")
                if event_type == "on_chain_start" and isinstance(run_id, str):
                    node_started[run_id] = time.monotonic()
                elif (
                    event_type in {"on_chain_end", "on_chain_error"}
                    and isinstance(run_id, str)
                    and run_id in node_started
                ):
                    elapsed = max(0.0, time.monotonic() - node_started.pop(run_id))
                    node_durations[agent] = node_durations.get(agent, 0.0) + elapsed
            if (
                event.get("event") == "on_chain_end"
                and event.get("name") == "LangGraph"
            ):
                data = event.get("data")
                output = data.get("output") if isinstance(data, Mapping) else None
                if isinstance(output, Mapping):
                    final_state = output
        elapsed = round(time.monotonic() - started_at, 3)
    finally:
        reset_llm_runtime(runtime_tokens)

    if final_state is None:
        raise RuntimeError("LangGraph completed without a final state.")
    report = final_state.get("report")
    if not isinstance(report, Report):
        raise RuntimeError("LangGraph completed without a valid report.")

    aggregate = _aggregate_metrics(histories)
    report = report.model_copy(update={
        "llm_metrics": aggregate,
        "node_durations_seconds": {
            node: round(duration, 3)
            for node, duration in node_durations.items()
        },
        "total_duration_seconds": elapsed,
    })
    return {
        "idea": idea,
        "intake": (
            intake.model_dump(exclude_none=True)
            if intake is not None
            else None
        ),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "node_status": report.node_status,
        "node_reasons": report.node_reasons,
        "node_durations_seconds": report.node_durations_seconds,
        "total_duration_seconds": report.total_duration_seconds,
        "llm_metrics": aggregate,
        "report": report.model_dump(mode="json"),
    }


def _print_summary(result: dict[str, object]) -> None:
    try:
        report = Report.model_validate(result["report"])
    except ValidationError as exc:
        print(
            "Summary unavailable; saved report could not be revalidated "
            f"({type(exc).__name__})."
        )
        print("Run ID:", result.get("run_id"))
        print("Report URL:", f"http://localhost:3000/runs/{result.get('run_id')}")
        print("Total run time:", result.get("total_duration_seconds"), "seconds")
        return
    metrics = result["llm_metrics"]
    print("Node metrics:")
    print(
        "node       status     input_tokens output_tokens trimmed truncated "
        "limiter_wait retries recovery repair duration_s reason"
    )
    nodes = (
        "planner", "market", "competitors", "product", "finance",
        "risk", "validate", "pitch", "report",
    )
    for node in nodes:
        node_metrics = metrics.get(node, {})
        print(
            f"{node:<10} "
            f"{report.node_status.get(node, 'n/a'):<10} "
            f"{str(node_metrics.get('estimated_input_tokens', 'n/a')):<12} "
            f"{str(node_metrics.get('output_tokens_used', 'n/a')):<13} "
            f"{str(node_metrics.get('prompt_trimmed', False)):<8} "
            f"{str(node_metrics.get('truncated', False)):<10} "
            f"{str(node_metrics.get('limiter_wait_seconds', 'n/a')):<12} "
            f"{str(node_metrics.get('retries', 0)):<7} "
            f"{str(node_metrics.get('recovery_used', False)):<8} "
            f"{str(node_metrics.get('repair_retry_used', False)):<6} "
            f"{str(report.node_durations_seconds.get(node, 'n/a')):<10} "
            f"{report.node_reasons.get(node, '')}"
        )

    print("\nProvider HTTP 400/429 events:")
    provider_errors = [
        {"node": node, **error}
        for node, node_metrics in metrics.items()
        for error in node_metrics.get("provider_errors", [])
    ]
    print(json.dumps(provider_errors, ensure_ascii=False, indent=2))

    successful_evidence = [
        item for item in report.evidence if item.status == "ok"
    ]
    print(f"\nCompetitor count: {len(report.competitors)}")
    print("\nCompetitors:")
    for competitor in report.competitors:
        supported = any(
            competitor.name.casefold()
            in f"{item.snippet} {item.url or ''}".casefold()
            for item in successful_evidence
        )
        print(json.dumps({
            "name": competitor.name,
            "region_note": competitor.region_note,
            "appears_in_successful_evidence": supported,
        }, ensure_ascii=False))

    product = report.product
    print("\nProduct price:")
    if product:
        print(json.dumps({
            "amount": product.pricing_hypothesis.amount.model_dump(mode="json"),
            "currency": product.pricing_hypothesis.currency,
            "period": product.pricing_hypothesis.period,
        }, ensure_ascii=False))
    else:
        print("Not available")
    print("\nNumeric downgrade warnings:")
    print(json.dumps([
        issue.model_dump(mode="json")
        for issue in report.issue_history
        if "downgraded to an assumption" in issue.message.casefold()
        or "price downgraded to an assumption" in issue.message.casefold()
    ], ensure_ascii=False, indent=2))

    print("\nFinance inputs:")
    print(json.dumps(
        report.finance_inputs.model_dump(mode="json")
        if report.finance_inputs else None,
        ensure_ascii=False,
        indent=2,
    ))
    finance_model = report.finance_model
    print("Finance model:", json.dumps({
        key: finance_model.get(key)
        for key in ("ltv_cac", "runway_months", "break_even_customers")
    }, ensure_ascii=False))
    scenario_model = finance_model.get("scenarios", {})
    if isinstance(scenario_model, Mapping):
        scenario_summaries: dict[str, object] = {}
        for name in ("conservative", "base", "optimistic"):
            scenario = scenario_model.get(name)
            if not isinstance(scenario, Mapping):
                continue
            investment = scenario.get("startup_investment")
            investment = investment if isinstance(investment, Mapping) else {}
            cash_flow = scenario.get("cash_flow_24m")
            first_month = (
                cash_flow[0]
                if isinstance(cash_flow, list)
                and cash_flow
                and isinstance(cash_flow[0], Mapping)
                else {}
            )
            scenario_summaries[name] = {
                "unit": scenario.get("unit"),
                "selling_price_per_unit": scenario.get("selling_price"),
                "monthly_volume_units": scenario.get("monthly_volume"),
                "monthly_revenue": scenario.get("monthly_revenue"),
                "variable_cost_per_unit": scenario.get("variable_cost_per_unit"),
                "variable_cost_basis": scenario.get("variable_cost_basis"),
                "variable_cost_items": scenario.get("variable_cost_items"),
                "monthly_variable_costs": scenario.get("monthly_variable_costs"),
                "fixed_cost_items": scenario.get("fixed_cost_items"),
                "monthly_fixed_costs": scenario.get("monthly_fixed_costs"),
                "monthly_operating_profit_loss": scenario.get("monthly_profit"),
                "break_even_units_per_month": scenario.get("break_even_monthly_units"),
                "break_even_units_per_operating_day": scenario.get("break_even_units_per_day"),
                "month_one_ramp_factor": first_month.get("ramp_factor"),
                "month_one_volume": first_month.get("units"),
                "startup_cost_items": investment.get("items"),
                "startup_investment": investment.get("total_investment_required"),
                "payback_months_ramped": scenario.get("payback_months_ramped"),
                "payback_status": scenario.get("payback_status"),
                "payback_reason": scenario.get("payback_reason"),
                "expected_acquisition_cost_per_new_customer": (
                    scenario.get("expected_acquisition_cost_per_new_customer")
                ),
                "acquisition_cost_basis": scenario.get("acquisition_cost_basis"),
                "acquisition_cost_url": scenario.get("acquisition_cost_url"),
            }
        print(
            "Worked finance scenarios:",
            json.dumps(
                scenario_summaries,
                ensure_ascii=False,
                indent=2,
            ),
        )

    exposures = sorted(
        report.risk_exposure or [],
        key=lambda item: item.exposure,
        reverse=True,
    )
    print(f"\nRisk count: {len(report.risk_register.risks) if report.risk_register else 0}")
    print("Risk register:", json.dumps([
        {
            "description": item.description,
            "category": item.category,
            "local_reason": item.local_reason,
            "assumption": item.assumption,
            "rating_basis": item.rating_basis,
        }
        for item in report.risk_register.risks
    ] if report.risk_register else [], ensure_ascii=False, indent=2))
    print("Top risks:", json.dumps([
        item.model_dump(mode="json") for item in exposures[:3]
    ], ensure_ascii=False, indent=2))

    scorecard = report.scorecard
    print("\nScorecard:", json.dumps(
        scorecard.model_dump(mode="json") if scorecard else None,
        ensure_ascii=False,
        indent=2,
    ))
    print("Pitch status:", report.node_status.get("pitch", "n/a"))
    print("Pitch flagged numbers:", json.dumps([
        issue.message
        for issue in report.issue_history
        if issue.target_node == "pitch"
    ], ensure_ascii=False))
    print("Known limitations:", json.dumps(
        report.known_limitations, ensure_ascii=False, indent=2
    ))
    print("Token accounting:", json.dumps({
        "estimated_input_tokens": sum(
            int(item.get("estimated_input_tokens", 0))
            for item in metrics.values()
            if isinstance(item.get("estimated_input_tokens"), int)
        ),
        "output_tokens_used": sum(
            int(item.get("output_tokens_used", 0))
            for item in metrics.values()
            if isinstance(item.get("output_tokens_used"), int)
        ),
        "gateway_spend": (
            "Unavailable: the gateway response does not expose billing cost."
        ),
    }, ensure_ascii=False))
    print("Total run time:", result["total_duration_seconds"], "seconds")


async def run_and_save(
    idea: str = IDEA,
    intake: FounderIntake | None = None,
) -> dict[str, object]:
    await initialize_runs_database()
    run_id = await create_run(idea)
    try:
        result = await _run(idea, intake)
        result["run_id"] = run_id
        await finish_run(run_id, "completed", report=result["report"])
    except Exception as exc:
        await finish_run(
            run_id,
            "failed",
            error=f"Live analysis failed ({type(exc).__name__}).",
        )
        raise
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "-", idea.casefold()).strip("-")
    output_dir = Path(__file__).resolve().parents[1] / "runs_eval"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{timestamp}_{slug}.json"
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    result["saved_report_path"] = str(output_path)
    return result


async def main() -> None:
    result = await run_and_save(IDEA)
    print(f"Run ID: {result['run_id']}")
    print(f"Report URL: http://localhost:3000/runs/{result['run_id']}")
    print(f"Saved live report: {result['saved_report_path']}")
    _print_summary(result)


if __name__ == "__main__":
    if not settings.llm_configured:
        raise SystemExit(
            "No Anthropic or Gemini API credential is configured; "
            "no live calls were made."
        )
    asyncio.run(main())
