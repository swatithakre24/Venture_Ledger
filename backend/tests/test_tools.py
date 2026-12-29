import asyncio
from types import SimpleNamespace

import httpx
import pytest

import app.tools as tools
from app.core.config import settings
from app.core_logic.state import Evidence


@pytest.fixture(autouse=True)
def reset_tool_globals(monkeypatch):
    monkeypatch.setattr(tools, "_HTTP_TRANSPORT", None)
    monkeypatch.setattr(tools, "TOOL_SEMAPHORE", asyncio.Semaphore(3))


def run(coroutine):
    return asyncio.run(coroutine)


def install_handler(monkeypatch, handler):
    monkeypatch.setattr(tools, "_HTTP_TRANSPORT", httpx.MockTransport(handler))


def set_tavily_key(monkeypatch, key="test-key"):
    monkeypatch.setattr(tools.settings, "TAVILY_API_KEY", key)


def invoke_http_tool(tool_name):
    if tool_name == "web_search":
        return tools.web_search("restaurant AI")
    if tool_name == "read_url":
        return tools.read_url("https://example.com")
    return tools.hacker_news("restaurant AI")


@pytest.mark.parametrize("tool_name", ["web_search", "read_url", "hacker_news"])
def test_http_tools_parse_success(tool_name, monkeypatch):
    if tool_name == "web_search":
        set_tavily_key(monkeypatch)

    async def handler(request):
        if tool_name == "web_search":
            return httpx.Response(200, json={"results": [
                {"title": "Restaurant AI", "url": "https://example.com", "content": "Useful."},
            ]})
        if tool_name == "read_url":
            return httpx.Response(
                200,
                text="Example services provide useful restaurant workflows. " * 8,
            )
        return httpx.Response(200, json={"hits": [
            {"title": "Founder story", "url": "https://news.example/story"},
        ]})

    install_handler(monkeypatch, handler)
    results = run(invoke_http_tool(tool_name))
    assert len(results) == 1
    assert results[0].status == "ok"
    assert results[0].source == {
        "web_search": "tavily",
        "read_url": "jina_reader",
        "hacker_news": "hacker_news",
    }[tool_name]
    assert results[0].query
    assert results[0].fetched_at is not None
    assert results[0].snippet


@pytest.mark.parametrize("tool_name", ["web_search", "read_url", "hacker_news"])
def test_http_tools_return_empty_evidence(tool_name, monkeypatch):
    if tool_name == "web_search":
        set_tavily_key(monkeypatch)

    async def handler(_request):
        if tool_name == "read_url":
            return httpx.Response(200, text=" \n ")
        if tool_name == "web_search":
            return httpx.Response(200, json={"results": []})
        return httpx.Response(200, json={"hits": []})

    install_handler(monkeypatch, handler)
    results = run(invoke_http_tool(tool_name))
    assert len(results) == 1
    assert results[0].status == "empty"


@pytest.mark.parametrize("tool_name", ["web_search", "read_url", "hacker_news"])
@pytest.mark.parametrize("failure", ["timeout", "429", "500"])
def test_http_tools_handle_failures_and_retry_only_timeout_or_5xx(
    tool_name, failure, monkeypatch
):
    if tool_name == "web_search":
        set_tavily_key(monkeypatch)
    calls = 0

    async def handler(_request):
        nonlocal calls
        calls += 1
        if failure == "timeout":
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(int(failure), json={})

    install_handler(monkeypatch, handler)
    results = run(invoke_http_tool(tool_name))
    assert len(results) == 1
    assert results[0].status == "error"
    assert calls == (1 if failure == "429" else 2)


@pytest.mark.parametrize("tool_name", ["web_search", "hacker_news"])
def test_json_tools_return_error_for_malformed_json(tool_name, monkeypatch):
    if tool_name == "web_search":
        set_tavily_key(monkeypatch)

    async def handler(_request):
        return httpx.Response(
            200,
            text="{ malformed",
            headers={"Content-Type": "application/json"},
        )

    install_handler(monkeypatch, handler)
    results = run(invoke_http_tool(tool_name))
    assert len(results) == 1
    assert results[0].status == "error"
    assert "Malformed JSON" in results[0].snippet


def test_web_search_missing_key_returns_error_and_keyless_jina_results(monkeypatch):
    set_tavily_key(monkeypatch, None)
    requests = []

    async def handler(request):
        requests.append(request)
        assert request.url.host == "s.jina.ai"
        return httpx.Response(200, json={"data": [
            {"title": "Search result", "url": "https://example.com", "description": "Found."},
        ]})

    install_handler(monkeypatch, handler)
    results = run(tools.web_search("restaurant AI"))
    assert [item.status for item in results] == ["error", "ok"]
    assert results[0].source == "tavily"
    assert "TAVILY_API_KEY" in results[0].snippet
    assert results[1].source == "jina_search"
    assert len(requests) == 1


def test_read_url_truncates_page_text(monkeypatch):
    async def handler(_request):
        return httpx.Response(
            200,
            text="Example " + "x" * (tools.MAX_READER_CHARS + 100),
        )

    install_handler(monkeypatch, handler)
    result = run(tools.read_url("https://example.com"))[0]
    assert result.status == "ok"
    assert len(result.snippet) == settings.JINA_READER_PROMPT_CHARS


@pytest.mark.parametrize(
    ("query", "text", "reason"),
    [
        (
            "https://sample.example",
            "Parked domain. This domain is for sale. " + "Purchase it now. " * 20,
            "parked or for-sale",
        ),
        (
            "https://sample.example",
            "Example",
            "too short",
        ),
        (
            "https://sample.example",
            "Unrelated article about gardening and seeds. " * 12,
            "does not overlap",
        ),
    ],
)
def test_jina_page_quality_rejects_junk_with_reason(query, text, reason):
    result = tools._jina_rejection_reason(query, text)
    assert result is not None
    assert reason in result


def test_jina_page_quality_accepts_long_relevant_content():
    content = "Sample Example describes restaurant scheduling tools. " * 8
    assert tools._jina_rejection_reason("https://sample.example", content) is None


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (
            "Parked domain. This domain is for sale. " + "Buy it today. " * 20,
            "parked or for-sale",
        ),
        ("Example", "too short"),
        ("Unrelated gardening content. " * 12, "does not overlap"),
    ],
)
def test_read_url_marks_junk_empty_and_includes_reason(text, reason, monkeypatch):
    async def handler(_request):
        return httpx.Response(200, text=text)

    install_handler(monkeypatch, handler)
    result = run(tools.read_url("https://sample.example"))[0]
    assert result.status == "empty"
    assert reason in result.snippet


@pytest.mark.parametrize(
    ("trend_result", "expected"),
    [
        (("rising", 65), "direction=rising; relative_index=65"),
        (("flat", 20), "direction=flat; relative_index=20"),
        (("falling", 5), "direction=falling; relative_index=5"),
    ],
)
def test_google_trends_returns_only_direction_and_relative_index(
    monkeypatch, trend_result, expected
):
    monkeypatch.setattr(tools, "_fetch_trends", lambda _keyword, _geo: trend_result)
    result = run(tools.google_trends("restaurant AI", "IN"))[0]
    assert result.status == "ok"
    assert result.source == "google_trends"
    assert result.snippet == expected
    assert "market" not in result.snippet.casefold()


def test_google_trends_empty_result(monkeypatch):
    monkeypatch.setattr(tools, "_fetch_trends", lambda _keyword, _geo: None)
    result = run(tools.google_trends("restaurant AI"))[0]
    assert result.status == "empty"


@pytest.mark.parametrize(
    ("failure", "expected_calls"),
    [("timeout", 2), ("429", 1), ("500", 2)],
)
def test_google_trends_failure_and_retry_policy(monkeypatch, failure, expected_calls):
    calls = 0

    def fail(_keyword, _geo):
        nonlocal calls
        calls += 1
        if failure == "timeout":
            raise TimeoutError("trend timeout")
        error = RuntimeError("trend HTTP error")
        error.response = SimpleNamespace(status_code=int(failure))
        raise error

    monkeypatch.setattr(tools, "_fetch_trends", fail)
    result = run(tools.google_trends("restaurant AI"))[0]
    assert result.status == "error"
    assert calls == expected_calls


def test_gather_evidence_isolates_failures_and_assigns_stable_unique_ids(monkeypatch):
    async def handler(_request):
        return httpx.Response(200, json={"hits": [
            {"title": "HN story", "url": "https://example.com/story"},
        ]})

    install_handler(monkeypatch, handler)

    async def fail():
        raise RuntimeError("isolated failure")

    async def call_once():
        return await tools.gather_evidence([
            tools.hacker_news("query"),
            fail(),
        ])

    first = run(call_once())
    second = run(call_once())
    assert [item.id for item in first] == ["ev_001", "ev_002"]
    assert [item.id for item in second] == ["ev_001", "ev_002"]
    assert len({item.id for item in first}) == len(first)
    assert [item.status for item in first] == ["ok", "error"]


def test_parallel_gathers_with_distinct_prefixes_do_not_collide():
    async def source(source_name):
        return [Evidence(
            id=f"{source_name}_local",
            source=source_name,
            query="q",
            status="ok",
        )]

    async def run_gathers():
        return await asyncio.gather(
            tools.gather_evidence([source("market")], id_prefix="mkt_"),
            tools.gather_evidence([source("competitors")], id_prefix="cmp_"),
        )

    market, competitors = run(run_gathers())
    ids = [item.id for items in (market, competitors) for item in items]
    assert ids == ["mkt_001", "cmp_001"]
    assert len(ids) == len(set(ids))


def test_shared_concurrency_limit_is_respected(monkeypatch):
    monkeypatch.setattr(tools, "TOOL_SEMAPHORE", asyncio.Semaphore(2))
    active = 0
    maximum = 0

    async def handler(_request):
        nonlocal active, maximum
        active += 1
        maximum = max(maximum, active)
        await asyncio.sleep(0.01)
        active -= 1
        return httpx.Response(200, json={"hits": []})

    install_handler(monkeypatch, handler)

    async def run_calls():
        return await asyncio.gather(
            *(tools.hacker_news(f"query {index}") for index in range(8))
        )

    results = run(run_calls())
    assert len(results) == 8
    assert maximum <= 2


def test_coverage_uses_ok_evidence_share():
    evidence = [
        Evidence(id="1", source="a", query="q", status="ok"),
        Evidence(id="2", source="b", query="q", status="error"),
        Evidence(id="3", source="c", query="q", status="empty"),
    ]
    assert tools.coverage(evidence) == pytest.approx(1 / 3)
    assert tools.coverage([]) == 0
