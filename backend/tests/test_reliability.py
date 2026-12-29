import asyncio

from scripts.live_run import _aggregate_metrics
from scripts.reliability import _per_call_usage, run_reliability


def test_aggregate_metrics_uses_latest_complete_call_history():
    first = {
        "output_tokens_used": 100,
        "max_output_tokens": 600,
        "provider_errors": [],
        "calls": [{
            "output_tokens_used": 100,
            "max_output_tokens": 600,
            "provider_errors": [],
        }],
    }
    second = {
        "output_tokens_used": 250,
        "max_output_tokens": 600,
        "provider_errors": [],
        "calls": [
            first["calls"][0],
            {
                "output_tokens_used": 150,
                "max_output_tokens": 600,
                "provider_errors": [],
            },
        ],
    }

    metrics = _aggregate_metrics({"product": [first, second]})["product"]

    assert metrics["output_tokens_used"] == 250
    assert metrics["call_count"] == 2


def test_per_call_usage_displays_product_subcall_attempts():
    metrics = {
        "calls": [
            {
                "provider_attempts": [{
                    "schema": "ProductCoreOutput",
                    "output_tokens_used": 300,
                    "max_output_tokens": 600,
                }],
            },
            {
                "provider_attempts": [{
                    "schema": "ProductRoadmapOutput",
                    "output_tokens_used": 200,
                    "max_output_tokens": 600,
                }],
            },
        ],
    }

    usage = _per_call_usage("product", metrics)

    assert "ProductCoreOutput [300/600]" in usage
    assert "ProductRoadmapOutput [200/600]" in usage


def test_per_call_usage_handles_legacy_metrics_without_attempts():
    assert _per_call_usage(
        "finance",
        {"calls": [{"output_tokens_used": 123, "max_output_tokens": 880}]},
    ) == "finance 123/880"


def test_reliability_runs_all_requested_runs_by_default(monkeypatch, capsys):
    results = []

    async def fake_run_and_save(_idea):
        run_number = len(results)
        statuses = (
            {"planner": "ok", "market": "degraded"}
            if run_number == 0
            else {node: "ok" for node in (
                "planner", "market", "competitors", "product", "finance",
                "risk", "validate", "pitch", "report",
            )}
        )
        result = {
            "run_id": f"test-run-{run_number}",
            "node_status": statuses,
            "node_reasons": {"market": "short evidence"} if run_number == 0 else {},
            "total_duration_seconds": 1.25,
            "llm_metrics": {},
            "report": {
                "competitors": [{"name": "Example Product", "support_class": "other"}],
                "issue_history": [{
                    "target_node": "competitors",
                    "message": "Competitor relevance drop: Example Product: insufficient overlap.",
                }],
            },
        }
        results.append(result)
        return result

    monkeypatch.setattr("scripts.reliability.run_and_save", fake_run_and_save)

    output = asyncio.run(run_reliability("Test idea", 3))

    assert len(results) == 3
    assert output == results
    text = capsys.readouterr().out
    assert "PASS RATE | 2/3 (66.7%)" in text
    assert "competitor sanity (kept/dropped)" in text
    assert "competitor Example Product | other | relevance=pass" in text
    assert "competitor dropped as not relevant" in text


def test_reliability_stops_only_when_explicitly_requested(monkeypatch):
    results = []

    async def fake_run_and_save(_idea):
        result = {
            "run_id": "test-run",
            "node_status": {"planner": "degraded"},
            "node_reasons": {"planner": "bad plan"},
            "total_duration_seconds": 1,
            "llm_metrics": {},
            "report": {},
        }
        results.append(result)
        return result

    monkeypatch.setattr("scripts.reliability.run_and_save", fake_run_and_save)

    asyncio.run(run_reliability("Test idea", 3, stop_on_fail=True))

    assert len(results) == 1
