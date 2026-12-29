from typing import Literal
import asyncio

from langgraph.graph import END, START, StateGraph

from app.core_logic.state import Issue
from app.graph.common import LLMCall, ToolSet
from app.graph.competitors import competitors_node
from app.graph.finance import finance_node
from app.graph.market import market_node
from app.graph.pitch import pitch_node
from app.graph.planner import planner_node
from app.graph.product import product_node
from app.graph.report import report_node
from app.graph.risk import risk_node
from app.graph.state import GraphState
from app.graph.validate import validate_node


GRAPH_RECURSION_LIMIT = 50
TOTAL_AGENTS = 9
AGENT_DISPLAY_NAMES = {
    "planner": "Planner",
    "market": "Market research",
    "competitors": "Competitors",
    "product": "Product, MVP and marketing",
    "finance": "Finance",
    "risk": "Risk",
    "validate": "Validate and score",
    "pitch": "Pitch",
    "report": "Report",
}
GRAPH_NODE_AGENTS = {
    "planner": "planner",
    "market_branch": "market",
    "competitors_branch": "competitors",
    "product_plan": "product",
    "finance_calc": "finance",
    "risk_analysis": "risk",
    "validate_analysis": "validate",
    "pitch_summary": "pitch",
    "report_output": "report",
    "retry_market_branch": "market",
    "retry_competitors_branch": "competitors",
    "retry_product_plan": "product",
    "retry_finance_calc": "finance",
    "retry_risk_analysis": "risk",
}
DEFERRED_RATE_LIMIT_RETRY_NODES = ("finance", "risk")

RETRY_NODE_MAP = {
    "market": "retry_market_branch",
    "competitors": "retry_competitors_branch",
    "finance": "retry_finance_calc",
    "risk": "retry_risk_analysis",
    "validate": "retry_validate",
}
RETRY_DIRECT_NODE_MAP = {
    target: node
    for target, node in RETRY_NODE_MAP.items()
    if target != "validate"
}


def _after_validation(state: GraphState) -> Literal["retry", "report"]:
    if state.get("retry_count", 0) >= 1:
        return "report"
    retry_nodes = set(state.get("retry_nodes", []))
    if "product" in retry_nodes or retry_nodes.intersection(RETRY_NODE_MAP):
        return "retry"
    return "report"


def _retry_entry(state: GraphState) -> Literal["retry_product_plan", "retry_direct_dispatch"]:
    if "product" in state.get("retry_nodes", []):
        return "retry_product_plan"
    return "retry_direct_dispatch"


def _retry_direct_destinations(state: GraphState) -> list[str]:
    targets = set(state.get("retry_nodes", []))
    destinations = [
        target
        for target in RETRY_NODE_MAP
        if target != "validate" and target in targets
    ]
    return destinations or ["validation_gate"]


def _after_product_retry(_state: GraphState) -> list[str]:
    return ["retry_finance_calc", "retry_risk_analysis"]


def build_graph(
    llm_call: LLMCall,
    tools: ToolSet,
):
    async def planner_entry(state: GraphState) -> dict[str, object]:
        return await planner_node(state, llm_call)

    async def market_entry(state: GraphState) -> dict[str, object]:
        return await market_node(state, llm_call, tools)

    async def competitors_entry(state: GraphState) -> dict[str, object]:
        return await competitors_node(state, llm_call, tools)

    async def product_entry(state: GraphState) -> dict[str, object]:
        return await product_node(state, llm_call)

    async def finance_entry(state: GraphState) -> dict[str, object]:
        return await finance_node(state, llm_call)

    async def risk_entry(state: GraphState) -> dict[str, object]:
        return await risk_node(state, llm_call)

    async def pitch_entry(state: GraphState) -> dict[str, object]:
        return await pitch_node(state, llm_call)

    async def report_entry(state: GraphState) -> dict[str, object]:
        return await report_node(state, llm_call)

    async def retry_market_entry(state: GraphState) -> dict[str, object]:
        return await market_node(state, llm_call, tools)

    async def retry_competitors_entry(state: GraphState) -> dict[str, object]:
        return await competitors_node(state, llm_call, tools)

    async def retry_product_entry(state: GraphState) -> dict[str, object]:
        return await product_node(state, llm_call)

    async def retry_finance_entry(state: GraphState) -> dict[str, object]:
        return await finance_node(state, llm_call)

    async def retry_risk_entry(state: GraphState) -> dict[str, object]:
        return await risk_node(state, llm_call)

    async def domain_join(state: GraphState) -> dict[str, object]:
        if state.get("retry_count", 0) >= 1:
            return {}
        reasons = state.get("node_reasons", {})
        statuses = state.get("node_status", {})
        calls = {"finance": finance_node, "risk": risk_node}
        rerun: list[str] = []
        for node in DEFERRED_RATE_LIMIT_RETRY_NODES:
            reason = reasons.get(node, "")
            if (
                statuses.get(node) in {"degraded", "failed"}
                and "(HTTP 429)" in reason
            ):
                rerun.append(node)
        if not rerun:
            return {}

        results = await asyncio.gather(
            *(
                calls[node](state, llm_call)
                for node in rerun
            )
        )
        combined: dict[str, object] = {"retry_count": 1}
        combined_status: dict[str, str] = {}
        combined_reasons: dict[str, str] = {}
        combined_issues: list[Issue] = []
        for node, update in zip(rerun, results):
            for key, value in update.items():
                if key == "node_status" and isinstance(value, dict):
                    combined_status.update(value)
                elif key == "node_reasons" and isinstance(value, dict):
                    combined_reasons.update(value)
                elif key == "issues" and isinstance(value, list):
                    combined_issues.extend(value)
                else:
                    combined[key] = value
            if combined_status.get(node) == "ok":
                combined_reasons[node] = ""
        combined["node_status"] = combined_status
        combined["node_reasons"] = combined_reasons
        combined["issues"] = combined_issues
        return combined

    builder = StateGraph(GraphState)
    builder.add_node("planner", planner_entry)
    builder.add_node("market_branch", market_entry)
    builder.add_node("competitors_branch", competitors_entry)
    builder.add_node("research_join", _research_join)
    builder.add_node("product_plan", product_entry)
    builder.add_node("finance_calc", finance_entry)
    builder.add_node("risk_analysis", risk_entry)
    builder.add_node("domain_join", domain_join)
    builder.add_node("validate_analysis", validate_node)
    builder.add_node("pitch_summary", pitch_entry)
    builder.add_node("report_output", report_entry)

    builder.add_node("retry_dispatch", _retry_dispatch)
    builder.add_node("retry_direct_dispatch", _retry_direct_dispatch)
    builder.add_node("validation_gate", _validation_gate)
    builder.add_node("retry_market_branch", retry_market_entry)
    builder.add_node("retry_competitors_branch", retry_competitors_entry)
    builder.add_node("retry_product_plan", retry_product_entry)
    builder.add_node("retry_after_product", _retry_after_product)
    builder.add_node("retry_finance_calc", retry_finance_entry)
    builder.add_node("retry_risk_analysis", retry_risk_entry)
    builder.add_node("retry_validate", _retry_validate)

    builder.add_edge(START, "planner")
    builder.add_conditional_edges(
        "planner",
        _initial_branches,
        path_map=["market_branch", "competitors_branch"],
    )
    builder.add_edge(["market_branch", "competitors_branch"], "research_join")
    builder.add_edge("research_join", "product_plan")
    builder.add_conditional_edges(
        "product_plan",
        _parallel_product_outputs,
        path_map=["finance_calc", "risk_analysis"],
    )
    builder.add_edge(["finance_calc", "risk_analysis"], "domain_join")
    builder.add_edge("domain_join", "validate_analysis")
    builder.add_conditional_edges(
        "validate_analysis",
        _after_validation,
        {"retry": "retry_dispatch", "report": "pitch_summary"},
    )
    builder.add_conditional_edges(
        "retry_dispatch",
        _retry_entry,
        {
            "retry_product_plan": "retry_product_plan",
            "retry_direct_dispatch": "retry_direct_dispatch",
        },
    )
    builder.add_conditional_edges(
        "retry_direct_dispatch",
        _retry_direct_destinations,
        path_map={
            **RETRY_DIRECT_NODE_MAP,
            "validation_gate": "validation_gate",
        },
        then="retry_validate",
    )
    builder.add_edge("retry_product_plan", "retry_after_product")
    builder.add_conditional_edges(
        "retry_after_product",
        _after_product_retry,
        path_map=["retry_finance_calc", "retry_risk_analysis"],
        then="retry_validate",
    )
    builder.add_edge("retry_validate", "validate_analysis")
    builder.add_edge("pitch_summary", "report_output")
    builder.add_edge("report_output", END)
    return builder.compile().with_config({
        "recursion_limit": GRAPH_RECURSION_LIMIT,
    })


async def _research_join(_state: GraphState) -> dict[str, object]:
    return {}


async def _retry_dispatch(state: GraphState) -> dict[str, int]:
    retry_count = max(0, state.get("retry_count", 0))
    return {"retry_count": min(1, retry_count + 1)}


async def _retry_direct_dispatch(_state: GraphState) -> dict[str, object]:
    return {}


async def _validation_gate(_state: GraphState) -> dict[str, object]:
    return {}


async def _retry_after_product(_state: GraphState) -> dict[str, object]:
    return {}


async def _retry_validate(_state: GraphState) -> dict[str, object]:
    return {}


def _initial_branches(_state: GraphState) -> list[str]:
    return ["market_branch", "competitors_branch"]


def _parallel_product_outputs(_state: GraphState) -> list[str]:
    return ["finance_calc", "risk_analysis"]
