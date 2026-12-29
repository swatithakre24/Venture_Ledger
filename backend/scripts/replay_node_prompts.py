"""Rebuild saved-run prompts offline; --live runs an explicit Anthropic diagnostic."""

import argparse
import asyncio
import json
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel

from app.core.config import settings
from app.core_logic.state import Evidence, FinanceInputs
from app.graph.finance import finance_node
from app.graph.market import market_node
from app.graph.risk import risk_node
from app.graph.schemas import MarketFindings, Report, RiskRegister
from app.llm import (
    LLMCallError,
    TokenBucketLimiter,
    _get_limiter,
    _output_budget,
    _safe_error_message,
    _status_code,
    create_chat_anthropic,
)
from app.llm_budget import estimate_input_tokens


DEFAULT_RUN_ID = "2271968c-8b34-4f6d-b397-91080d853f3b"
RUNTIME_TEMPERATURE = 0.2
METHODS = ("function_calling",)
TEMPERATURES = (RUNTIME_TEMPERATURE, 0.0)
NODES = {
    "market": MarketFindings,
    "finance": FinanceInputs,
    "risk": RiskRegister,
}


def _load_saved_run(run_id: str) -> tuple[str, Report]:
    path = Path(settings.RUNS_DB_PATH)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    with sqlite3.connect(path) as connection:
        row = connection.execute(
            "SELECT idea, report_json FROM runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
    if row is None or not row[1]:
        raise ValueError(f"Completed report not found for run {run_id}.")
    return str(row[0]), Report.model_validate_json(row[1])


def _market_tools(evidence: list[Evidence]):
    queues: dict[tuple[str, str], list[Evidence]] = defaultdict(list)
    for item in sorted(evidence, key=lambda value: value.id):
        queues[(item.source, item.query)].append(item)

    def take(sources: tuple[str, ...], query: str, limit: int) -> list[Evidence]:
        found: list[Evidence] = []
        for source in sources:
            bucket = queues[(source, query)]
            found.extend(bucket[:limit])
            queues[(source, query)] = bucket[limit:]
        return found

    async def web_search(query: str, max_results: int = 5) -> list[Evidence]:
        return take(("tavily",), query, max_results)

    async def hacker_news(query: str, max_results: int = 5) -> list[Evidence]:
        return take(("hacker_news",), query, max_results)

    async def google_trends(
        keyword: str, geo: str = "IN"
    ) -> list[Evidence]:
        return take(("google_trends",), keyword, 1)

    return {
        "web_search": web_search,
        "hacker_news": hacker_news,
        "google_trends": google_trends,
    }


async def _rebuild_prompts(
    idea: str,
    report: Report,
) -> dict[str, tuple[type[BaseModel], str, str]]:
    captured: dict[str, tuple[type[BaseModel], str, str]] = {}
    active_node = ""

    async def capture(
        schema: type[BaseModel],
        system: str,
        user: str,
    ) -> BaseModel:
        captured[active_node] = (schema, system, user)
        if schema is MarketFindings:
            return report.market or MarketFindings()
        if schema is FinanceInputs:
            return report.finance_inputs or FinanceInputs.model_validate({})
        if schema is RiskRegister:
            return RiskRegister(risks=[], regulatory_flag=False)
        raise AssertionError(f"Unexpected schema: {schema.__name__}")

    active_node = "market"
    await market_node(
        {"idea": idea, "plan": report.plan, "retry_count": 0},
        capture,
        _market_tools([
            item for item in report.evidence if item.id.startswith("mkt_r0_")
        ]),
    )
    active_node = "finance"
    await finance_node({
        "idea": idea,
        "product": report.product,
        "market": report.market,
        "competitors": report.competitors,
        "evidence": report.evidence,
    }, capture)
    active_node = "risk"
    await risk_node({
        "plan": report.plan,
        "market": report.market,
        "product": report.product,
        "competitors": report.competitors,
        "evidence": report.evidence,
    }, capture)
    missing = set(NODES) - set(captured)
    if missing:
        raise ValueError(f"Could not rebuild prompts for: {', '.join(sorted(missing))}.")
    return captured


def _failed_generation(error: Exception) -> str | None:
    body = getattr(error, "body", None)
    if not isinstance(body, dict):
        return None
    detail = body.get("error")
    if isinstance(detail, dict):
        value = detail.get("failed_generation")
        return value if isinstance(value, str) else None
    value = getattr(detail, "failed_generation", None)
    if isinstance(value, str):
        return value
    return None


def _safe_failed_generation(text: str, system: str, user: str) -> str:
    secret = settings.anthropic_credential
    if secret:
        text = text.replace(secret, "[REDACTED]")
    for sensitive in (system, user):
        if sensitive:
            text = text.replace(sensitive, "[REDACTED PROMPT]")
    text = re.sub(
        r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,;]+",
        r"\1[REDACTED]",
        text,
    )
    text = re.sub(
        r'(?i)(["\']?(?:api[_-]?key|access[_-]?token)["\']?\s*[:=]\s*["\']?)[^"\',\s}]+',
        r"\1[REDACTED]",
        text,
    )
    return " ".join(text.split())[:600]


async def _attempt(
    *,
    schema: type[BaseModel],
    system: str,
    user: str,
    method: str,
    temperature: float,
    limiter: TokenBucketLimiter,
) -> tuple[bool, LLMCallError | None, str | None, str | None]:
    live_system = system
    prompt_tokens = estimate_input_tokens(schema, live_system, user)
    output_tokens = _output_budget(schema)
    await limiter.acquire(prompt_tokens + output_tokens)
    raw_completion: str | None = None
    parser_error_detail: str | None = None
    raw_length: int | None = None
    finish_reason: str | None = None
    try:
        llm = create_chat_anthropic(
            model=settings.ANTHROPIC_MODEL,
            temperature=temperature,
            max_tokens=output_tokens,
        )
        output = await llm.with_structured_output(
            schema,
            include_raw=True,
        ).ainvoke([("system", live_system), ("human", user)])
        if not isinstance(output, dict):
            schema.model_validate(output)
        else:
            if output.get("parsing_error") is not None:
                raw = output.get("raw")
                content = getattr(raw, "content", None)
                if isinstance(content, str):
                    raw_length = len(content)
                    raw_completion = _safe_failed_generation(
                        content,
                        live_system,
                        user,
                    )
                metadata = getattr(raw, "response_metadata", None)
                if isinstance(metadata, dict):
                    value = metadata.get("finish_reason")
                    if isinstance(value, str):
                        finish_reason = value
                parse_error = output["parsing_error"]
                parser_error_detail = _safe_failed_generation(
                    str(parse_error),
                    live_system,
                    user,
                )
                cause = getattr(parse_error, "__cause__", None)
                if cause is not None:
                    parser_error_detail += (
                        " | cause: "
                        + _safe_failed_generation(
                            str(cause),
                            live_system,
                            user,
                        )
                    )
                raise parse_error
            schema.model_validate(output.get("parsed"))
        return True, None, None, None
    except Exception as error:
        safe_error = LLMCallError(
            _safe_error_message(error, (live_system, user)),
            cause_type=type(error).__name__,
            status_code=_status_code(error),
        )
        failed = _failed_generation(error)
        if failed:
            failed = _safe_failed_generation(failed, live_system, user)
            return False, safe_error, "failed_generation", failed
        if raw_completion:
            diagnostic = (
                f"parser_error: {(parser_error_detail or str(error))[:600]} | "
                f"raw_length: {raw_length}; finish_reason: {finish_reason}; "
                f"raw_head: {raw_completion[:400]}; "
                f"raw_tail: {raw_completion[-400:]}"
            )
            return False, safe_error, "parser_error_and_raw_completion", diagnostic
        return False, safe_error, None, None


async def _live_diagnostic(
    prompts: dict[str, tuple[type[BaseModel], str, str]],
) -> None:
    credential = settings.anthropic_credential
    if not credential:
        raise ValueError(
            "ANTHROPIC_AUTH_TOKEN or ANTHROPIC_API_KEY is not configured; "
            "no provider calls were made."
        )
    limiter = _get_limiter()
    counts: dict[tuple[str, str, float], list[int]] = {}
    for node, (schema, system, user) in prompts.items():
        for method in METHODS:
            for temperature in TEMPERATURES:
                key = (node, method, temperature)
                counts[key] = [0, 0]
                attempts = 3
                for attempt_number in range(1, attempts + 1):
                    success, error, diagnostic_field, diagnostic_text = await _attempt(
                        schema=schema,
                        system=system,
                        user=user,
                        method=method,
                        temperature=temperature,
                        limiter=limiter,
                    )
                    counts[key][1] += 1
                    counts[key][0] += int(success)
                    print(
                        f"{node} attempt={attempt_number}/{attempts} "
                        f"temperature={temperature}: "
                        f"{'PASS' if success else 'FAIL'}"
                    )
                    if error:
                        print(f"  exception_class: {error.cause_type}")
                        print(f"  http_status: {error.status_code or 'none'}")
                        print(f"  message: {error.detail}")
                        field_label = diagnostic_field or "failed_generation"
                        field_value = diagnostic_text or "(not present in error body)"
                        print(f"  {field_label}: {field_value}")

    print("\nPass counts (successful schema validation / attempts):")
    print("node      method             temperature    pass count")
    for (node, method, temperature), (passed, total) in counts.items():
        print(f"{node:<9} {method:<18} {temperature:<14g} {passed}/{total}")


async def _inspect_structured_output(
    prompts: dict[str, tuple[type[BaseModel], str, str]],
) -> None:
    credential = settings.anthropic_credential
    if not credential:
        raise ValueError(
            "ANTHROPIC_AUTH_TOKEN or ANTHROPIC_API_KEY is not configured; "
            "no provider calls were made."
        )
    limiter = _get_limiter()
    for node in ("finance", "risk"):
        schema, system, user = prompts[node]
        success, error, field, text = await _attempt(
            schema=schema,
            system=system,
            user=user,
            method="function_calling",
            temperature=0,
            limiter=limiter,
        )
        print(f"{node}: {'PASS' if success else 'FAIL'}")
        if error:
            print(f"  exception_class: {error.cause_type}")
            print(f"  http_status: {error.status_code or 'none'}")
            print(f"  parser_error: {error.detail}")
            print(f"  {field or 'provider_error_body'}: {text or '(not available)'}")


async def main(run_id: str, live: bool, inspect_structured_output: bool) -> int:
    idea, report = _load_saved_run(run_id)
    prompts = await _rebuild_prompts(idea, report)
    print(f"Saved run: {run_id}")
    print("Prompt estimates use chars/4 and include the schema description.")
    for node, (schema, system, user) in prompts.items():
        print(
            f"{node}: {estimate_input_tokens(schema, system, user)} estimated "
            f"input tokens; system_chars={len(system)}; user_chars={len(user)}; "
            f"schema={schema.__name__}"
        )
    if live:
        await _live_diagnostic(prompts)
    elif inspect_structured_output:
        await _inspect_structured_output(prompts)
    else:
        print("Offline mode only; no provider calls were made. Pass --live only after approval.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    diagnostic_group = parser.add_mutually_exclusive_group()
    diagnostic_group.add_argument(
        "--live",
        action="store_true",
        help="Make 9 paced diagnostic calls; requires explicit user approval.",
    )
    diagnostic_group.add_argument(
        "--inspect-structured-output",
        action="store_true",
        help="Make one Finance and one Risk structured-output call.",
    )
    args = parser.parse_args()
    try:
        raise SystemExit(asyncio.run(main(
            args.run_id,
            args.live,
            args.inspect_structured_output,
        )))
    except (ValueError, sqlite3.Error) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
