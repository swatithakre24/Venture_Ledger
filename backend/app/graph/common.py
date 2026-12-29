from collections.abc import Awaitable, Callable, Mapping
import logging
from typing import TypeVar

from pydantic import BaseModel

from app.core_logic.checks import country_for_geography
from app.core_logic.state import Evidence, Issue
from app.llm import LLMCallError, _safe_error_message


ModelT = TypeVar("ModelT", bound=BaseModel)
logger = logging.getLogger(__name__)
LLMCall = Callable[[type[ModelT], str, str], Awaitable[ModelT]]
Tool = Callable[..., Awaitable[list[Evidence]]]
ToolSet = Mapping[str, Tool]


async def call_model(
    llm_call: LLMCall[ModelT],
    schema: type[ModelT],
    system: str,
    user: str,
) -> ModelT:
    return schema.model_validate(await llm_call(schema, system, user))


def shortened_keyword(query: str) -> str | None:
    words = query.split()
    if len(words) <= 1:
        return None
    return " ".join(words[: min(2, len(words) - 1)])


def trends_geo(geography: str, *, city: str | None = None) -> str:
    resolved = country_for_geography(geography, city=city)
    normalized = (resolved or geography).strip().casefold()
    common_codes = {
        "india": "IN",
        "united states": "US",
        "usa": "US",
        "united kingdom": "GB",
        "uk": "GB",
        "united arab emirates": "AE",
        "uae": "AE",
        "singapore": "SG",
        "canada": "CA",
        "australia": "AU",
        "germany": "DE",
        "france": "FR",
        "netherlands": "NL",
        "ireland": "IE",
        "spain": "ES",
        "italy": "IT",
        "portugal": "PT",
        "austria": "AT",
        "belgium": "BE",
        "switzerland": "CH",
        "japan": "JP",
        "global": "",
    }
    return common_codes.get(
        normalized,
        geography.upper() if len(geography.strip()) == 2 else "IN",
    )


def tool_failure_issues(node: str, evidence: list[Evidence]) -> list[Issue]:
    return [
        Issue(
            target_node=node,
            severity="warning",
            message=(
                f"{item.source} returned {item.status}: "
                f"{(item.snippet or 'no additional detail')[:240]}"
            ),
        )
        for item in evidence
        if item.status != "ok"
    ]


def node_failure_reason(node: str, error: Exception) -> str:
    if isinstance(error, LLMCallError):
        error_type = error.cause_type
        status = f" (HTTP {error.status_code})" if error.status_code else ""
        detail = error.detail
    else:
        error_type = type(error).__name__
        status_code = getattr(error, "status_code", None)
        status = f" (HTTP {status_code})" if status_code else ""
        detail = _safe_error_message(error)
    reason = f"{error_type}{status}: {detail}"
    logger.warning("Node %s degraded: %s", node, reason)
    return reason
