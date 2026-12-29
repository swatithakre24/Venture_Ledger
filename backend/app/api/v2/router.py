import asyncio
import json
import re
import threading
import time
from collections.abc import AsyncIterator, Mapping

from fastapi import APIRouter, Depends, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.api.v2.dependencies import (
    GraphFactory,
    get_graph_factory,
    get_run_limit,
    get_runs_db_path,
)
from app.api.v2.persistence import create_run, finish_run, get_run, list_runs
from app.core.config import settings
from app.core_logic.state import FounderIntake, VentureType
from app.graph.graph import AGENT_DISPLAY_NAMES, GRAPH_NODE_AGENTS, TOTAL_AGENTS
from app.graph.schemas import Report
from app.llm import reset_llm_runtime, set_llm_runtime


router = APIRouter()
RETRY_TARGET_TO_AGENT = {
    "market": "market",
    "competitors": "competitors",
    "product": "product",
    "finance": "finance",
    "risk": "risk",
    "validate": "validate",
}

_active_runs = 0
_active_runs_lock = threading.Lock()


class AnalyzeRequest(BaseModel):
    idea: str = Field(min_length=10, max_length=500)
    city: str | None = Field(default=None, max_length=120)
    area: str | None = Field(default=None, max_length=120)
    budget: float | None = Field(default=None, ge=0)
    funds_available: float | None = Field(default=None, ge=0)
    funding_ask: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    venture_type: VentureType | None = None
    target_customer: str | None = Field(default=None, max_length=300)
    expected_price: float | None = Field(default=None, gt=0)
    founder_background: str | None = Field(default=None, max_length=500)
    traction: str | None = Field(default=None, max_length=500)

    def to_intake(self) -> FounderIntake | None:
        data = self.model_dump(exclude={"idea"}, exclude_none=True)
        if not data:
            return None
        return FounderIntake(**data)


def _reserve_slot(limit: int) -> bool:
    global _active_runs
    with _active_runs_lock:
        if _active_runs >= limit:
            return False
        _active_runs += 1
        return True


def _release_slot() -> None:
    global _active_runs
    with _active_runs_lock:
        _active_runs = max(0, _active_runs - 1)


def _event(event_type: str, **payload: object) -> str:
    data = _sanitize_user_content(
        jsonable_encoder({"type": event_type, **payload})
    )
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def _sanitize_user_content(value: object, path: tuple[str, ...] = ()) -> object:
    if isinstance(value, Mapping):
        if path and path[-1] == "scorecard" and (
            value.get("insufficient_data") is True
            or str(value.get("verdict", "")).casefold() == "insufficient data"
        ):
            return None
        sanitized: dict[str, object] = {}
        for key, item in value.items():
            name = str(key)
            if (
                name in {
                    "price",
                    "expected_price",
                    "price_per_unit",
                    "selling_price",
                    "selling_price_base",
                    "recommended_price",
                }
                and isinstance(item, (int, float))
                and not isinstance(item, bool)
                and item <= 0
            ):
                sanitized[name] = None
                continue
            if (
                name == "value"
                and isinstance(item, (int, float))
                and not isinstance(item, bool)
                and item <= 0
                and any("price" in part.casefold() or "pricing" in part.casefold()
                        for part in path)
            ):
                sanitized[name] = None
                continue
            sanitized[name] = _sanitize_user_content(item, (*path, name))
        return sanitized
    if isinstance(value, list):
        return [_sanitize_user_content(item, path) for item in value]
    if isinstance(value, str):
        if re.search(
            r"\bprice\b[^.!?]*(?:(?:\b(?:INR|Rs\.?)\s*|₹\s*)?0(?:\.0+)?)(?=\s|[.,;]|$)",
            value,
            flags=re.I,
        ):
            return "Price unavailable; confirm a nonzero product price before launch."
        safe = re.sub(r"insufficient data", "Validate first", value, flags=re.I)
        return re.sub(r"\brubric\b", "assessment", safe, flags=re.I)
    return value


def _summary(agent: str, update: Mapping[str, object]) -> str:
    if agent == "planner":
        plan = update.get("plan")
        return getattr(plan, "normalized_idea", "Plan completed.")
    if agent == "market":
        market = update.get("market")
        return getattr(market, "summary", "Market research completed.")
    if agent == "competitors":
        return f"{len(update.get('competitors', []))} evidenced competitors found."
    if agent == "product":
        product = update.get("product")
        return getattr(product, "positioning", "Product plan completed.")
    if agent == "finance":
        model = update.get("finance_model", {})
        if isinstance(model, Mapping):
            revenue = model.get("monthly_revenue")
            if isinstance(revenue, (int, float)) and not isinstance(revenue, bool):
                return (
                    "Finance scenario calculated; estimated monthly revenue: "
                    f"{revenue:,.0f}."
                )
            return "Finance needs validation; a monthly revenue estimate is not available."
        return "Finance model calculated."
    if agent == "risk":
        register = update.get("risk_register")
        risks = getattr(register, "risks", [])
        return f"{len(risks)} risks assessed."
    if agent == "validate":
        scorecard = update.get("scorecard")
        if scorecard is not None:
            if getattr(scorecard, "verdict", None) == "INSUFFICIENT DATA":
                return (
                    "Validate first; confirm the key inputs before relying on "
                    "the assessment."
                )
            return f"{scorecard.verdict}: {scorecard.total}/5."
        return "Validation completed."
    if agent == "pitch":
        pitch = update.get("pitch")
        if pitch is not None and hasattr(pitch, "venture_overview"):
            section = pitch.venture_overview
            for category in (
                "user_inputs",
                "verified_evidence",
                "assumptions",
                "recommendations",
            ):
                statements = getattr(section, category, [])
                if statements:
                    return statements[0].text
        return getattr(pitch, "one_liner", "Pitch completed.")
    return "Report assembled."


def _status(agent: str, update: Mapping[str, object]) -> str:
    statuses = update.get("node_status", {})
    if isinstance(statuses, Mapping):
        value = statuses.get(agent, "ok")
        if value in {"ok", "degraded", "failed"}:
            return value
    return "ok"


def _retry_agents(retry_nodes: object) -> set[str]:
    if not isinstance(retry_nodes, list):
        return set()
    return {
        RETRY_TARGET_TO_AGENT[target]
        for target in retry_nodes
        if target in RETRY_TARGET_TO_AGENT
    }


async def _stream_run(
    run_id: str,
    idea: str,
    graph_factory: GraphFactory,
    db_path: str,
    intake: FounderIntake | None = None,
) -> AsyncIterator[str]:
    completed_research: set[str] = set()
    completed_domain: set[str] = set()
    pending_retries: set[str] = set()
    retry_count = 0
    llm_metrics: dict[str, dict[str, object]] = {}
    node_started_at: dict[str, float] = {}
    node_durations: dict[str, float] = {}
    run_started_at = time.monotonic()
    events: asyncio.Queue[tuple[str, object]] = asyncio.Queue()
    runtime_tokens = set_llm_runtime(
        llm_metrics,
        lambda agent, message: events.put_nowait(("progress", (agent, message))),
    )
    graph_task: asyncio.Task[None] | None = None

    def start(agent: str) -> str:
        node_started_at[agent] = time.monotonic()
        return _event(
            "agent_start",
            agent=agent,
            display_name=AGENT_DISPLAY_NAMES.get(agent, agent),
        )

    def complete(agent: str, update: Mapping[str, object]) -> str:
        completed_at = time.monotonic()
        started_at = node_started_at.pop(agent, completed_at)
        elapsed = max(0.0, completed_at - started_at)
        node_durations[agent] = round(
            node_durations.get(agent, 0.0) + elapsed,
            3,
        )
        return _event(
            "agent_complete",
            agent=agent,
            display_name=AGENT_DISPLAY_NAMES.get(agent, agent),
            status=_status(agent, update),
            summary=_summary(agent, update),
            structured_data=update,
            elapsed_seconds=round(elapsed, 3),
        )

    try:
        yield _event(
            "workflow_start",
            run_id=run_id,
            idea=idea,
            total_nodes=TOTAL_AGENTS,
        )
        yield start("planner")
        graph = graph_factory()
        initial_state = {
            "idea": idea,
            "evidence": [],
            "issues": [],
            "node_status": {},
            "retry_count": 0,
        }
        if intake is not None:
            initial_state["intake"] = intake
        async def pump_graph() -> None:
            try:
                async for update in graph.astream(initial_state, stream_mode="updates"):
                    await events.put(("step", update))
            except Exception as exc:
                await events.put(("error", exc))
            finally:
                await events.put(("done", None))

        graph_task = asyncio.create_task(pump_graph())
        while True:
            event_kind, payload = await events.get()
            if event_kind == "progress":
                agent, message = payload
                yield _event(
                    "agent_progress",
                    agent=agent,
                    message=message,
                )
                continue
            if event_kind == "error":
                raise payload
            if event_kind == "done":
                break
            step = payload
            if not isinstance(step, Mapping):
                continue
            for graph_node, value in step.items():
                if graph_node in {"retry_dispatch"}:
                    if isinstance(value, Mapping):
                        retry_count = int(value.get("retry_count", retry_count))
                    continue
                if graph_node in {
                    "research_join",
                    "domain_join",
                    "retry_direct_dispatch",
                    "retry_after_product",
                    "retry_validate",
                    "validation_gate",
                }:
                    continue
                agent = GRAPH_NODE_AGENTS.get(graph_node)
                if agent is None:
                    continue
                update = value if isinstance(value, Mapping) else {}
                metrics = llm_metrics.get(agent, {})
                if metrics.get("prompt_trimmed"):
                    reasons = update.get("node_reasons", {})
                    reasons = dict(reasons) if isinstance(reasons, Mapping) else {}
                    note = "Prompt trimmed to fit the configured LLM budget."
                    if note not in str(reasons.get(agent, "")):
                        reasons[agent] = (
                            f"{reasons[agent]} {note}"
                            if reasons.get(agent)
                            else note
                        )
                    update = {**update, "node_reasons": reasons}
                if graph_node == "report_output":
                    final_report = update.get("report")
                    if isinstance(final_report, Report):
                        reasons = dict(final_report.node_reasons)
                        limitations = list(final_report.known_limitations)
                        pipeline_warnings = list(final_report.pipeline_warnings)
                        for node, metrics in llm_metrics.items():
                            if not metrics.get("prompt_trimmed"):
                                continue
                            note = "Prompt trimmed to fit the configured LLM budget."
                            if note not in reasons.get(node, ""):
                                reasons[node] = (
                                    f"{reasons[node]} {note}"
                                    if node in reasons
                                    else note
                                )
                            limitation = f"{node}: {note}"
                            if limitation not in limitations:
                                limitations.append(limitation)
                            if limitation not in pipeline_warnings:
                                pipeline_warnings.append(limitation)
                        projected_durations = dict(node_durations)
                        report_elapsed = max(
                            0.0,
                            time.monotonic()
                            - node_started_at.get("report", time.monotonic()),
                        )
                        projected_durations["report"] = round(
                            projected_durations.get("report", 0.0)
                            + report_elapsed,
                            3,
                        )
                        update = {
                            **update,
                            "report": final_report.model_copy(
                                update={
                                    "intake": (
                                        final_report.intake
                                        if final_report.intake is not None
                                        else intake
                                    ),
                                    "llm_metrics": dict(llm_metrics),
                                    "node_reasons": reasons,
                                    "known_limitations": list(dict.fromkeys(limitations)),
                                    "pipeline_warnings": list(dict.fromkeys(
                                        pipeline_warnings
                                    )),
                                    "node_durations_seconds": projected_durations,
                                    "total_duration_seconds": round(
                                        time.monotonic() - run_started_at,
                                        3,
                                    ),
                                }
                            ),
                        }
                yield complete(agent, update)

                if graph_node == "planner":
                    yield start("market")
                    yield start("competitors")
                elif graph_node in {"market_branch", "competitors_branch"}:
                    completed_research.add(agent)
                    if completed_research == {"market", "competitors"}:
                        yield start("product")
                elif graph_node == "product_plan":
                    yield start("finance")
                    yield start("risk")
                elif graph_node in {"finance_calc", "risk_analysis"}:
                    completed_domain.add(agent)
                    if completed_domain == {"finance", "risk"}:
                        yield start("validate")
                elif graph_node.startswith("retry_"):
                    if agent == "product":
                        pending_retries = {"finance", "risk"}
                        yield start("finance")
                        yield start("risk")
                    else:
                        pending_retries.discard(agent)
                        if not pending_retries:
                            yield start("validate")
                elif graph_node == "validate_analysis":
                    if "validate" in pending_retries:
                        pending_retries.discard("validate")
                    if retry_count < 1:
                        retry_agents = _retry_agents(update.get("retry_nodes"))
                        if retry_agents:
                            pending_retries = retry_agents
                            if "product" in retry_agents:
                                yield start("product")
                            else:
                                for retry_agent in sorted(retry_agents):
                                    yield start(retry_agent)
                            continue
                    yield start("pitch")
                elif graph_node == "pitch_summary":
                    yield start("report")
                elif graph_node == "report_output":
                    final_report = update.get("report")
                    if final_report is None:
                        raise RuntimeError("Graph report node returned no report.")
                    report_data = _sanitize_user_content(
                        jsonable_encoder(final_report)
                    )
                    await finish_run(
                        run_id,
                        "completed",
                        report=report_data,
                        db_path=db_path,
                    )
                    yield _event(
                        "workflow_complete",
                        run_id=run_id,
                        report=report_data,
                    )
                    return
        raise RuntimeError("Graph finished without producing a report.")
    except asyncio.CancelledError:
        await asyncio.shield(finish_run(
            run_id,
            "failed",
            error="client_disconnected",
            db_path=db_path,
        ))
        raise
    except GeneratorExit:
        await asyncio.shield(finish_run(
            run_id,
            "failed",
            error="client_disconnected",
            db_path=db_path,
        ))
        raise
    except Exception as exc:
        message = f"Analysis failed ({type(exc).__name__}): {exc}"
        await finish_run(
            run_id,
            "failed",
            error=message,
            db_path=db_path,
        )
        yield _event("workflow_error", run_id=run_id, message=message)
    finally:
        if graph_task is not None and not graph_task.done():
            graph_task.cancel()
            try:
                await graph_task
            except asyncio.CancelledError:
                pass
        reset_llm_runtime(runtime_tokens)
        _release_slot()


@router.post("/analyze/stream")
async def analyze_stream(
    request: AnalyzeRequest,
    graph_factory: GraphFactory = Depends(get_graph_factory),
    db_path: str = Depends(get_runs_db_path),
    run_limit: int = Depends(get_run_limit),
):
    if not _reserve_slot(run_limit):
        raise HTTPException(
            status_code=429,
            detail=f"Maximum of {run_limit} concurrent analysis runs reached.",
        )
    try:
        run_id = await create_run(request.idea, db_path=db_path)
    except Exception:
        _release_slot()
        raise
    return StreamingResponse(
        _stream_run(
            run_id,
            request.idea,
            graph_factory,
            db_path,
            intake=request.to_intake(),
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/runs/{run_id}")
async def read_run(
    run_id: str,
    db_path: str = Depends(get_runs_db_path),
):
    run = await get_run(run_id, db_path=db_path)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    if run["status"] != "completed":
        run.pop("report", None)
    elif "report" in run:
        run["report"] = _sanitize_user_content(run["report"])
    return run


@router.get("/runs")
async def read_runs(
    db_path: str = Depends(get_runs_db_path),
):
    return _sanitize_user_content(await list_runs(limit=20, db_path=db_path))


@router.get("/health")
async def health():
    return {
        "status": "ok",
        "tavily_configured": bool((settings.TAVILY_API_KEY or "").strip()),
        "anthropic_configured": bool(settings.anthropic_credential),
        "llm_configured": settings.llm_configured,
    }
