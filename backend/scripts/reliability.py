"""Manually run sequential live analyses and summarize node reliability."""

import argparse
import asyncio
from collections.abc import Mapping
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import settings
from scripts.live_run import run_and_save


NODES = (
    "planner",
    "market",
    "competitors",
    "product",
    "finance",
    "risk",
    "validate",
    "pitch",
    "report",
)


def _per_call_usage(node: str, metrics: Mapping[str, object]) -> str:
    calls = metrics.get("calls")
    if not isinstance(calls, list) or not calls:
        output = metrics.get("output_tokens_used")
        cap = metrics.get("max_output_tokens")
        return f"{output}/{cap}" if output is not None and cap else "n/a"

    parts: list[str] = []
    for call in calls:
        if not isinstance(call, Mapping):
            continue
        attempts = call.get("provider_attempts")
        if isinstance(attempts, list) and attempts:
            first_attempt = next(
                (item for item in attempts if isinstance(item, Mapping)),
                None,
            )
            schema = (
                str(first_attempt.get("schema", node))
                if isinstance(first_attempt, Mapping)
                else node
            )
            values = []
            for attempt in attempts:
                if not isinstance(attempt, Mapping):
                    continue
                output = attempt.get("output_tokens_used")
                cap = attempt.get("max_output_tokens")
                values.append(
                    f"{output if output is not None else 'n/a'}/{cap}"
                )
            parts.append(f"{schema} [{', '.join(values)}]")
        else:
            output = call.get("output_tokens_used")
            cap = call.get("max_output_tokens")
            parts.append(
                f"{node} {output if output is not None else 'n/a'}/{cap}"
            )
    return "; ".join(parts) or "n/a"


def _competitor_counts(report: Mapping[str, object]) -> tuple[int, int]:
    competitors = report.get("competitors", [])
    kept = len(competitors) if isinstance(competitors, list) else 0
    issues = report.get("issue_history", [])
    dropped = sum(
        isinstance(issue, Mapping)
        and issue.get("target_node") == "competitors"
        and str(issue.get("message", "")).startswith("Competitor relevance drop:")
        for issue in issues
    ) if isinstance(issues, list) else 0
    return kept, dropped


async def run_reliability(
    idea: str,
    runs: int,
    *,
    stop_on_fail: bool = False,
) -> list[dict[str, object]]:
    if runs < 1:
        raise ValueError("runs must be at least one")
    results: list[dict[str, object]] = []
    for index in range(1, runs + 1):
        result = await run_and_save(idea)
        results.append(result)
        statuses = result.get("node_status", {})
        if not isinstance(statuses, Mapping):
            statuses = {}
        nodes_ok = sum(statuses.get(node) == "ok" for node in NODES)
        if stop_on_fail and nodes_ok != len(NODES):
            break

    passed = sum(
        all(
            isinstance(result.get("node_status"), Mapping)
            and result["node_status"].get(node) == "ok"
            for node in NODES
        )
        for result in results
    )
    print(
        "run | nodes ok | competitor sanity (kept/dropped) | total seconds | "
        "pass | run URL"
    )
    for index, result in enumerate(results, start=1):
        report = result.get("report")
        if not isinstance(report, Mapping):
            report = {}
        statuses = result.get("node_status", {})
        statuses = statuses if isinstance(statuses, Mapping) else {}
        nodes_ok = sum(statuses.get(node) == "ok" for node in NODES)
        kept, dropped = _competitor_counts(report)
        run_id = result.get("run_id", "unknown")
        print(
            f"{index} | {nodes_ok}/9 | {kept}/{dropped} | "
            f"{result.get('total_duration_seconds', 'n/a')} | "
            f"{'yes' if nodes_ok == len(NODES) else 'no'} | "
            f"http://localhost:3000/runs/{run_id}"
        )

    print(f"PASS RATE | {passed}/{len(results)} ({passed / len(results):.1%})")
    for index, result in enumerate(results, start=1):
        report = result.get("report")
        if not isinstance(report, Mapping):
            report = {}
        statuses = result.get("node_status", {})
        statuses = statuses if isinstance(statuses, Mapping) else {}
        reasons = result.get("node_reasons", {})
        reasons = reasons if isinstance(reasons, Mapping) else {}
        print(f"\nRun {index} details:")
        for node in NODES:
            if statuses.get(node) != "ok":
                print(
                    f"  {node} {statuses.get(node, 'missing')}: "
                    f"{reasons.get(node, 'No reason recorded.')}"
                )
        metrics = result.get("llm_metrics", {})
        if isinstance(metrics, Mapping):
            for node in NODES:
                node_metrics = metrics.get(node)
                usage = (
                    _per_call_usage(node, node_metrics)
                    if isinstance(node_metrics, Mapping)
                    else "no LLM call"
                )
                print(f"  {node} output/cap: {usage}")

        competitors = report.get("competitors", [])
        if isinstance(competitors, list):
            for competitor in competitors:
                if isinstance(competitor, Mapping):
                    print(
                        f"  competitor {competitor.get('name', 'n/a')} | "
                        f"{competitor.get('support_class', 'other')} | "
                        "relevance=pass | "
                        f"{competitor.get('supporting_url') or 'no supporting URL'}"
                    )
        issue_history = report.get("issue_history", [])
        if isinstance(issue_history, list):
            for issue in issue_history:
                if (
                    isinstance(issue, Mapping)
                    and issue.get("target_node") == "competitors"
                    and str(issue.get("message", "")).startswith(
                        "Competitor relevance drop:"
                    )
                ):
                    print(f"  competitor dropped as not relevant: {issue['message']}")

        scorecard = report.get("scorecard")
        confidence = (
            scorecard.get("confidence_inputs", {})
            if isinstance(scorecard, Mapping)
            else {}
        )
        if isinstance(confidence, Mapping):
            print(
                f"  confidence: "
                f"evidence={confidence.get('evidence_coverage', 'n/a')} "
                f"node_health={confidence.get('node_health_share', 'n/a')} "
                f"claim_support={confidence.get('claim_support_ratio', 'n/a')} "
                f"headline={scorecard.get('data_confidence', 'n/a') if isinstance(scorecard, Mapping) else 'n/a'}"
            )
        print(
            "  URL: "
            f"http://localhost:3000/runs/{result.get('run_id', 'unknown')}"
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--idea",
        default="AI SaaS for Indian restaurants",
        help="startup idea to evaluate",
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--stop-on-fail",
        action="store_true",
        help="stop after the first run with a non-OK node",
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least one")
    if not settings.llm_configured:
        raise SystemExit(
            "No Anthropic or Gemini API credential is configured; "
            "no live calls were made."
        )
    asyncio.run(run_reliability(
        args.idea,
        args.runs,
        stop_on_fail=args.stop_on_fail,
    ))


if __name__ == "__main__":
    main()
