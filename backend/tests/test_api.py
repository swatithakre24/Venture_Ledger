import asyncio
import json
import uuid

import aiosqlite
import httpx
import pytest

from app.api.v2.dependencies import (
    get_graph_factory,
    get_run_limit,
    get_runs_db_path,
)
from app.api.v2.persistence import (
    create_run,
    finish_run,
    get_run,
    initialize_runs_database,
)
from app.api.v2.router import _stream_run
from app.core.config import settings
from app.core_logic.state import Scorecard
from app.graph.graph import AGENT_DISPLAY_NAMES, GRAPH_NODE_AGENTS, build_graph
from app.graph.schemas import (
    Report,
    ReportDecisionSummary,
    ReportSection,
    ReportStatement,
    StartupFeasibilityReport,
)
from app import main
from app.main import app


class FakeGraph:
    def __init__(self, *, degraded_agent: str | None = None):
        self.degraded_agent = degraded_agent
        self.stream_mode = None
        self.input_state = None
        self.scorecard = Scorecard(
            criteria={},
            total=3.25,
            verdict="NEEDS WORK",
            data_confidence=0.75,
        )
        self.report = Report(
            scorecard=self.scorecard,
            feasibility_report=StartupFeasibilityReport(
                decision_summary=ReportDecisionSummary(
                    verdict="NEEDS WORK",
                    currency="INR",
                    unit="order",
                    next_actions=["Run a customer pilot."],
                ),
            ),
            pipeline_warnings=["Market cost research was unavailable."],
            node_status={
                "planner": "ok",
                "market": "degraded" if degraded_agent == "market" else "ok",
                "competitors": "ok",
                "product": "ok",
                "finance": "ok",
                "risk": "ok",
                "validate": "ok",
                "pitch": "ok",
                "report": "ok",
            },
        )
        self.updates = [
            {"planner": {
                "plan": {"normalized_idea": "AI restaurant platform"},
                "node_status": {"planner": "ok"},
            }},
            {"market_branch": {
                "market": {"summary": "Market demand signals"},
                "node_status": {
                    "market": "degraded" if degraded_agent == "market" else "ok"
                },
            }},
            {"competitors_branch": {
                "competitors": [],
                "node_status": {"competitors": "ok"},
            }},
            {"research_join": {}},
            {"product_plan": {
                "product": {"positioning": "Restaurant workflow automation"},
                "node_status": {"product": "ok"},
            }},
            {"finance_calc": {
                "finance_model": {"monthly_revenue": 2000},
                "node_status": {"finance": "ok"},
            }},
            {"risk_analysis": {
                "risk_register": {"risks": []},
                "node_status": {"risk": "ok"},
            }},
            {"domain_join": {}},
            {"validate_analysis": {
                "scorecard": self.scorecard,
                "retry_nodes": [],
                "node_status": {"validate": "ok"},
            }},
            {"pitch_summary": {
                "pitch": {"one_liner": "AI restaurant workflows"},
                "node_status": {"pitch": "ok"},
            }},
            {"report_output": {
                "report": self.report,
                "node_status": {"report": "ok"},
            }},
        ]

    async def astream(self, input_state, *, stream_mode):
        self.input_state = input_state
        self.stream_mode = stream_mode
        for update in self.updates:
            yield update


class RaisingGraph:
    async def astream(self, _input_state, *, stream_mode):
        if stream_mode == "updates":
            raise RuntimeError("simulated graph failure")
        yield {}


@pytest.fixture
def api_environment(tmp_path):
    db_path = str(tmp_path / "api-runs.sqlite3")
    asyncio.run(initialize_runs_database(db_path))
    app.dependency_overrides.clear()
    app.dependency_overrides[get_runs_db_path] = lambda: db_path
    app.dependency_overrides[get_run_limit] = lambda: 2

    def install(graph, run_limit=2):
        app.dependency_overrides[get_graph_factory] = lambda: lambda: graph
        app.dependency_overrides[get_runs_db_path] = lambda: db_path
        app.dependency_overrides[get_run_limit] = lambda: run_limit

    yield db_path, install
    app.dependency_overrides.clear()


async def _post_stream(
    idea: str = "AI SaaS for Indian restaurants",
    **intake: object,
):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        return await client.post(
            "/api/v2/analyze/stream",
            json={"idea": idea, **intake},
        )


def _events(response: httpx.Response) -> list[dict[str, object]]:
    return [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]


async def _get_run_response(run_id: str):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        return await client.get(f"/api/v2/runs/{run_id}")


async def _get_runs_response():
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        return await client.get("/api/v2/runs")


def test_run_list_sanitizes_incomplete_verdict(api_environment):
    db_path, _install = api_environment

    async def create_run_with_incomplete_verdict():
        run_id = await create_run("A flower shop", db_path=db_path)
        await finish_run(
            run_id,
            "completed",
            report={
                "scorecard": {
                    "verdict": "INSUFFICIENT DATA",
                    "insufficient_data": True,
                },
            },
            db_path=db_path,
        )

    asyncio.run(create_run_with_incomplete_verdict())
    response = asyncio.run(_get_runs_response())

    assert response.status_code == 200
    assert response.json()[0]["verdict"] == "Validate first"
    assert "INSUFFICIENT DATA" not in response.text
    assert "Rubric" not in response.text


def test_sse_happy_path_order_and_persisted_report(api_environment):
    db_path, install = api_environment
    graph = FakeGraph()
    install(graph)
    response = asyncio.run(_post_stream())

    assert response.status_code == 200
    events = _events(response)
    assert [event["type"] for event in events] == [
        "workflow_start",
        "agent_start",
        "agent_complete",
        "agent_start",
        "agent_start",
        "agent_complete",
        "agent_complete",
        "agent_start",
        "agent_complete",
        "agent_start",
        "agent_start",
        "agent_complete",
        "agent_complete",
        "agent_start",
        "agent_complete",
        "agent_start",
        "agent_complete",
        "agent_start",
        "agent_complete",
        "workflow_complete",
    ]
    assert events[0]["total_nodes"] == 9
    completed = events[-1]
    assert graph.stream_mode == "updates"
    assert graph.input_state["idea"] == "AI SaaS for Indian restaurants"
    assert completed["report"]["pipeline_warnings"] == [
        "Market cost research was unavailable."
    ]
    assert completed["report"]["feasibility_report"]["decision_summary"]["next_actions"] == [
        "Run a customer pilot."
    ]
    run_id = completed["run_id"]
    assert str(uuid.UUID(run_id)) == run_id
    stored = asyncio.run(get_run(run_id, db_path=db_path))
    fetched = asyncio.run(_get_run_response(run_id))
    assert fetched.status_code == 200
    assert fetched.json()["report"] == completed["report"]
    assert stored["status"] == "completed"
    assert completed["report"] == stored["report"]
    complete_events = [
        event for event in events if event["type"] == "agent_complete"
    ]
    assert all(isinstance(event["elapsed_seconds"], (int, float)) for event in complete_events)
    assert set(stored["report"]["node_durations_seconds"]) == set(AGENT_DISPLAY_NAMES)
    expected_report = graph.report.model_dump(mode="json")
    expected_report["node_durations_seconds"] = stored["report"]["node_durations_seconds"]
    expected_report["total_duration_seconds"] = stored["report"]["total_duration_seconds"]
    assert stored["report"] == expected_report


def test_sse_hides_incomplete_scorecard_and_zero_price_without_filling_funds(api_environment):
    _db_path, install = api_environment
    graph = FakeGraph()
    incomplete = Scorecard(
        criteria={},
        total=0,
        verdict="INSUFFICIENT DATA",
        data_confidence=0,
        insufficient_data=True,
    )
    graph.scorecard = incomplete
    graph.report = Report(
        scorecard=incomplete,
        finance_model={"price": 0, "selling_price": 0},
        feasibility_report=StartupFeasibilityReport(
            decision_summary=ReportDecisionSummary(
                verdict="INSUFFICIENT DATA",
            ),
            business_model=ReportSection(assumptions=[
                ReportStatement(text="Proposed price: INR 0 unspecified."),
            ]),
            validation_required=True,
            validation_items=["Confirm local prices and customer willingness to pay."],
        ),
    )
    graph.updates[8]["validate_analysis"]["scorecard"] = incomplete
    graph.updates[-1]["report_output"]["report"] = graph.report
    install(graph)

    response = asyncio.run(_post_stream(
        "I want to open a flower shop in Bhawarkua, Indore",
        city="Indore",
        area="Bhawarkua",
        budget=500_000,
    ))

    assert response.status_code == 200
    assert graph.input_state["intake"].funds_available is None
    serialized = response.text.casefold()
    assert "insufficient data" not in serialized
    assert "rubric" not in serialized
    assert "price: inr 0" not in serialized
    assert "price unavailable" in serialized
    events = _events(response)
    completed = events[-1]["report"]
    assert completed["scorecard"] is None
    assert completed["finance_model"]["price"] is None
    assert completed["finance_model"]["selling_price"] is None
    assert completed["feasibility_report"]["decision_summary"]["verdict"] == "Validate first"


def test_founder_funding_ask_is_passed_to_graph_intake(api_environment):
    _db_path, install = api_environment
    graph = FakeGraph()
    install(graph)

    response = asyncio.run(_post_stream(funding_ask=250_000))

    assert response.status_code == 200
    assert graph.input_state["intake"].funding_ask == 250_000


def test_stream_preserves_founder_location_and_separate_budget_cash_fields(api_environment):
    _db_path, install = api_environment
    graph = FakeGraph()
    graph.updates = [
        {
            **update,
            "finance_model": {"status": "insufficient_data", "monthly_revenue": None},
        }
        if "finance_calc" in update
        else update
        for update in graph.updates
    ]
    graph.scorecard = Scorecard(
        criteria={},
        total=0,
        verdict="INSUFFICIENT DATA",
        data_confidence=0.25,
    )
    for update in graph.updates:
        if "validate_analysis" in update:
            update["validate_analysis"]["scorecard"] = graph.scorecard
    install(graph)

    response = asyncio.run(_post_stream(
        city="Indore",
        area="Bhawarkua",
        budget=500_000,
        funds_available=125_000,
    ))

    assert response.status_code == 200
    intake = graph.input_state["intake"]
    assert intake.city == "Indore"
    assert intake.area == "Bhawarkua"
    assert intake.budget == 500_000
    assert intake.funds_available == 125_000
    events = _events(response)
    finance_event = next(
        event for event in events
        if event["type"] == "agent_complete" and event["agent"] == "finance"
    )
    validate_event = next(
        event for event in events
        if event["type"] == "agent_complete" and event["agent"] == "validate"
    )
    assert isinstance(finance_event["summary"], str)
    assert "None" not in finance_event["summary"]
    assert "Validate first" in validate_event["summary"]
    assert "monthly revenue: None" not in response.text


def test_sse_node_mapping_and_inferred_starts_match_graph_topology():
    async def unused_llm(schema, _system, _user):
        raise AssertionError(f"Unexpected LLM call: {schema.__name__}")

    graph = build_graph(unused_llm, {})
    topology = graph.get_graph()
    hidden_nodes = {
        "__start__",
        "__end__",
        "research_join",
        "domain_join",
        "retry_dispatch",
        "retry_direct_dispatch",
        "retry_after_product",
        "retry_validate",
        "validation_gate",
    }
    assert set(topology.nodes) - hidden_nodes == set(GRAPH_NODE_AGENTS)
    assert set(GRAPH_NODE_AGENTS.values()) == set(AGENT_DISPLAY_NAMES)

    edges = {(edge.source, edge.target) for edge in topology.edges}
    assert {
        ("planner", "market_branch"),
        ("planner", "competitors_branch"),
        ("market_branch", "research_join"),
        ("competitors_branch", "research_join"),
        ("research_join", "product_plan"),
        ("product_plan", "finance_calc"),
        ("product_plan", "risk_analysis"),
        ("finance_calc", "domain_join"),
        ("risk_analysis", "domain_join"),
        ("domain_join", "validate_analysis"),
        ("validate_analysis", "pitch_summary"),
        ("pitch_summary", "report_output"),
        ("retry_product_plan", "retry_after_product"),
        ("retry_after_product", "retry_finance_calc"),
        ("retry_after_product", "retry_risk_analysis"),
    } <= edges


def test_sse_infers_product_retry_and_downstream_starts(api_environment):
    _db_path, install = api_environment
    graph = FakeGraph()
    validation_index = next(
        index
        for index, update in enumerate(graph.updates)
        if "validate_analysis" in update
    )
    graph.updates = [
        *graph.updates[:validation_index + 1],
        {"retry_dispatch": {"retry_count": 1}},
        {"retry_product_plan": {
            "product": {"positioning": "Updated positioning"},
            "node_status": {"product": "ok"},
        }},
        {"retry_after_product": {}},
        {"retry_finance_calc": {
            "finance_model": {"monthly_revenue": 2000},
            "node_status": {"finance": "ok"},
        }},
        {"retry_risk_analysis": {
            "risk_register": {"risks": []},
            "node_status": {"risk": "ok"},
        }},
        {"retry_validate": {}},
        {"validate_analysis": {
            "scorecard": graph.scorecard,
            "retry_nodes": [],
            "node_status": {"validate": "ok"},
        }},
        *graph.updates[validation_index + 1:],
    ]
    graph.updates[validation_index]["validate_analysis"]["retry_nodes"] = ["product"]
    install(graph)
    events = _events(asyncio.run(_post_stream()))

    starts = [event["agent"] for event in events if event["type"] == "agent_start"]
    assert starts == [
        "planner",
        "market",
        "competitors",
        "product",
        "finance",
        "risk",
        "validate",
        "product",
        "finance",
        "risk",
        "validate",
        "pitch",
        "report",
    ]


def test_degraded_node_is_reported_and_run_completes(api_environment):
    _db_path, install = api_environment
    install(FakeGraph(degraded_agent="market"))
    events = _events(asyncio.run(_post_stream()))

    market_complete = next(
        event for event in events
        if event["type"] == "agent_complete" and event["agent"] == "market"
    )
    assert market_complete["status"] == "degraded"
    assert events[-1]["type"] == "workflow_complete"


def test_graph_exception_emits_error_and_persists_failed_run(api_environment):
    db_path, install = api_environment
    install(RaisingGraph())
    events = _events(asyncio.run(_post_stream()))

    assert events[-1]["type"] == "workflow_error"
    stored = asyncio.run(get_run(events[-1]["run_id"], db_path=db_path))
    assert stored["status"] == "failed"
    assert "RuntimeError" in stored["error"]


def test_unknown_run_returns_404(api_environment):
    _db_path, _install = api_environment

    async def request():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            return await client.get(f"/api/v2/runs/{uuid.uuid4()}")

    response = asyncio.run(request())
    assert response.status_code == 404


def test_runs_list_returns_latest_20_summaries_without_reports(api_environment):
    db_path, _install = api_environment

    async def create_runs():
        run_ids = []
        for index in range(21):
            run_ids.append(await create_run(f"Idea {index}", db_path=db_path))
        async with aiosqlite.connect(db_path) as db:
            for index, run_id in enumerate(run_ids):
                await db.execute(
                    "UPDATE runs SET created_at = ? WHERE run_id = ?",
                    (f"2026-01-01T00:00:{index:02d}+00:00", run_id),
                )
            await db.commit()
        await finish_run(
            run_ids[-1],
            "completed",
            report={
                "node_status": {
                    node: "ok"
                    for node in (
                        "planner", "market", "competitors", "product",
                        "finance", "risk", "validate", "pitch", "report",
                    )
                },
                "scorecard": {
                    "verdict": "GO",
                    "data_confidence": 0.75,
                },
                "large_private_report_body": "must not be returned",
            },
            db_path=db_path,
        )
        return run_ids

    run_ids = asyncio.run(create_runs())
    response = asyncio.run(_get_runs_response())

    assert response.status_code == 200
    summaries = response.json()
    assert len(summaries) == 20
    assert summaries[0]["run_id"] == run_ids[-1]
    assert summaries[-1]["run_id"] == run_ids[1]
    assert run_ids[0] not in {item["run_id"] for item in summaries}
    assert summaries[0]["nodes_ok"] == 9
    assert summaries[0]["verdict"] == "GO"
    assert summaries[0]["confidence"] == 0.75
    assert all("report" not in item for item in summaries)
    assert all("large_private_report_body" not in json.dumps(item) for item in summaries)


def test_run_over_concurrency_cap_returns_429(api_environment):
    db_path, install = api_environment

    async def exercise():
        started = asyncio.Event()
        release = asyncio.Event()
        graph = FakeGraph()
        original_astream = graph.astream

        async def blocked_astream(input_state, *, stream_mode):
            started.set()
            await release.wait()
            async for update in original_astream(input_state, stream_mode=stream_mode):
                yield update

        graph.astream = blocked_astream
        install(graph, run_limit=1)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            first_request = asyncio.create_task(client.post(
                "/api/v2/analyze/stream",
                json={"idea": "AI SaaS for Indian restaurants"},
            ))
            await asyncio.wait_for(started.wait(), timeout=2)
            second = await client.post(
                "/api/v2/analyze/stream",
                json={"idea": "Another startup idea for restaurants"},
            )
            release.set()
            first = await first_request
        return first, second

    first, second = asyncio.run(exercise())
    assert first.status_code == 200
    assert second.status_code == 429
    assert "concurrent analysis runs" in second.json()["detail"]


def test_client_disconnect_marks_run_failed(api_environment):
    db_path, _install = api_environment

    async def exercise():
        run_id = await create_run(
            "AI SaaS for Indian restaurants",
            db_path=db_path,
        )
        stream = _stream_run(
            run_id,
            "AI SaaS for Indian restaurants",
            lambda: FakeGraph(),
            db_path,
        )
        first_event = await anext(stream)
        assert json.loads(first_event.removeprefix("data: "))["type"] == "workflow_start"
        await stream.aclose()
        return await get_run(run_id, db_path=db_path)

    stored = asyncio.run(exercise())
    assert stored["status"] == "failed"
    assert stored["error"] == "client_disconnected"


def test_health_reports_only_secret_configuration_booleans(monkeypatch):
    monkeypatch.setattr(settings, "TAVILY_API_KEY", "test-tavily-secret")
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", None)
    monkeypatch.setattr(settings, "ANTHROPIC_AUTH_TOKEN", "test-anthropic-secret")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", None)

    async def request():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            return await client.get("/api/v2/health")

    response = asyncio.run(request())
    assert response.json() == {
        "status": "ok",
        "tavily_configured": True,
        "anthropic_configured": True,
        "llm_configured": True,
    }
    assert "test-tavily-secret" not in response.text
    assert "test-anthropic-secret" not in response.text


def test_health_marks_gemini_only_configuration_as_llm_ready(monkeypatch):
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", None)
    monkeypatch.setattr(settings, "ANTHROPIC_AUTH_TOKEN", None)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-gemini-secret")

    async def request():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            return await client.get("/api/v2/health")

    response = asyncio.run(request())

    assert response.json()["anthropic_configured"] is False
    assert response.json()["llm_configured"] is True
    assert "test-gemini-secret" not in response.text


def test_application_startup_creates_runs_table_without_network(
    tmp_path,
    monkeypatch,
):
    db_path = str(tmp_path / "startup-runs.sqlite3")
    monkeypatch.setattr(settings, "RUNS_DB_PATH", db_path)

    async def exercise():
        async with main.lifespan(app):
            run_id = await create_run("AI SaaS for Indian restaurants")
            return await get_run(run_id)

    stored = asyncio.run(exercise())
    assert stored["status"] == "running"
    assert stored["finished_at"] is None


def test_application_startup_has_no_legacy_database_probe(
    tmp_path,
    monkeypatch,
    capsys,
):
    db_path = str(tmp_path / "legacy-probe-runs.sqlite3")
    monkeypatch.setattr(settings, "RUNS_DB_PATH", db_path)

    async def exercise():
        async with main.lifespan(app):
            run_id = await create_run("AI SaaS for Indian restaurants")
            return await get_run(run_id)

    stored = asyncio.run(exercise())
    output = capsys.readouterr().out
    assert stored is not None
    assert stored["status"] == "running"
    assert "[legacy database check]" not in output
