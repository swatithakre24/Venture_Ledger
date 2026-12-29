"""Manually diagnose the configured Anthropic model and structured-output schemas."""

import asyncio
import argparse
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
import sys
from typing import TypeVar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel

from app.core.config import settings
from app.core_logic.state import FinanceInputs
from app.graph.schemas import (
    CompetitorsOutput,
    MarketFindings,
    PitchSummary,
    PlanOutput,
    ProductPlan,
    RiskRegister,
)
from app.llm import create_chat_anthropic


ModelT = TypeVar("ModelT", bound=BaseModel)


class TinyOutput(BaseModel):
    answer: str


def _http_status(exc: Exception) -> int | None:
    for candidate in (exc, getattr(exc, "response", None)):
        status = getattr(candidate, "status_code", None)
        if status is not None:
            try:
                return int(status)
            except (TypeError, ValueError):
                pass
    return None


def _safe_message(message: str) -> str:
    secret = settings.anthropic_credential
    if secret:
        message = message.replace(secret, "[REDACTED]")
    message = re.sub(
        r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,;]+",
        r"\1[REDACTED]",
        message,
    )
    message = re.sub(
        r'(?i)(["\']?(?:api[_-]?key|access[_-]?token)["\']?\s*[:=]\s*["\']?)[^"\',\s}]+',
        r"\1[REDACTED]",
        message,
    )
    return message.strip() or "(no message)"


async def _check(
    name: str,
    operation: Callable[[], Awaitable[object]],
) -> bool:
    print(f"\n[{name}]")
    try:
        await operation()
    except Exception as exc:
        print("result: FAIL")
        print(f"exception_type: {type(exc).__name__}")
        print(f"http_status: {_http_status(exc) or 'none'}")
        print(f"message: {_safe_message(str(exc))}")
        return False
    print("result: PASS")
    print("exception_type: none")
    print("http_status: none")
    print("message: none")
    return True


async def main(model_name: str) -> int:
    credential = settings.anthropic_credential
    if not credential:
        print(
            "ANTHROPIC_AUTH_TOKEN or ANTHROPIC_API_KEY is not configured; "
            "no provider calls were made."
        )
        return 1

    llm = create_chat_anthropic(
        model=model_name,
        temperature=settings.ANTHROPIC_TEMPERATURE,
        max_tokens=4096,
    )
    checks: list[tuple[str, Callable[[], Awaitable[object]]]] = [
        ("plain ChatAnthropic call", lambda: llm.ainvoke("Say OK")),
        (
            "tiny structured schema",
            lambda: llm.with_structured_output(
                TinyOutput,
            ).ainvoke(
                "Return an object with answer set to OK."
            ),
        ),
    ]

    schemas: tuple[tuple[str, type[BaseModel]], ...] = (
        ("PlanOutput", PlanOutput),
        ("MarketFindings", MarketFindings),
        ("CompetitorsOutput", CompetitorsOutput),
        ("ProductPlan", ProductPlan),
        ("FinanceInputs", FinanceInputs),
        ("RiskRegister", RiskRegister),
        ("PitchSummary", PitchSummary),
    )
    prompt = (
        "Return the smallest valid object for this schema. Use empty lists "
        "where allowed, null for optional values, concise strings, and "
        "assumption-tagged numeric claims with value 1."
    )
    checks.extend(
        (
            f"{name} structured schema",
            lambda schema=schema: llm.with_structured_output(
                schema,
            ).ainvoke(prompt),
        )
        for name, schema in schemas
    )

    passed = 0
    for name, operation in checks:
        passed += await _check(name, operation)
    failed = len(checks) - passed
    print(f"\nSummary: {passed} passed, {failed} failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=settings.ANTHROPIC_MODEL,
        help="Anthropic model ID to test (defaults to ANTHROPIC_MODEL).",
    )
    arguments = parser.parse_args()
    print(f"Testing configured model ID: {arguments.model}")
    raise SystemExit(asyncio.run(main(arguments.model)))
