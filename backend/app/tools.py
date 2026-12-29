import asyncio
import json
import re
from collections.abc import Awaitable, Sequence
from datetime import datetime, timezone
from urllib.parse import quote, urlparse

import httpx

from app.core.config import settings
from app.core_logic.state import Evidence, EvidenceStatus
from app.llm_budget import reader_excerpt


REQUEST_TIMEOUT = 10.0
MAX_READER_CHARS = 8000
MIN_READER_CHARS = 200
TOOL_SEMAPHORE = asyncio.Semaphore(3)
_HTTP_TRANSPORT: httpx.AsyncBaseTransport | None = None
_PARKED_PAGE = re.compile(
    r"\b(?:parked domain|domain is parked|domain has been parked|"
    r"domain for sale|domain is for sale|this domain is for sale|"
    r"buy this domain|purchase this domain|domain name for sale)\b",
    re.IGNORECASE,
)


def _evidence(
    query: str,
    source: str,
    status: EvidenceStatus,
    snippet: str,
    *,
    url: str | None = None,
    index: int = 1,
) -> Evidence:
    return Evidence(
        id=f"{source}_{index:03d}",
        source=source,
        query=query,
        url=url,
        snippet=snippet[:MAX_READER_CHARS],
        status=status,
        fetched_at=datetime.now(timezone.utc),
        evidence_type=(
            "market_indicator"
            if source == "google_trends"
            else "secondary_research"
        ),
    )


def _error(query: str, source: str, reason: str, url: str | None = None) -> list[Evidence]:
    return [_evidence(query, source, "error", reason, url=url)]


def _empty(query: str, source: str, reason: str, url: str | None = None) -> list[Evidence]:
    return [_evidence(query, source, "empty", reason, url=url)]


async def _request(
    method: str,
    url: str,
    *,
    params: dict[str, object] | None = None,
    json_body: dict[str, object] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[httpx.Response | None, str | None]:
    for attempt in range(2):
        try:
            async with TOOL_SEMAPHORE:
                async with httpx.AsyncClient(
                    transport=_HTTP_TRANSPORT,
                    timeout=REQUEST_TIMEOUT,
                    follow_redirects=True,
                ) as client:
                    response = await client.request(
                        method,
                        url,
                        params=params,
                        json=json_body,
                        headers=headers,
                    )
        except (httpx.TimeoutException, asyncio.TimeoutError):
            if attempt == 0:
                continue
            return None, "Request timed out after one retry."
        except Exception as exc:
            return None, f"Request failed ({type(exc).__name__})."

        if response.status_code >= 500:
            if attempt == 0:
                continue
            return None, f"HTTP {response.status_code} after one retry."
        if response.status_code >= 400:
            return None, f"HTTP {response.status_code}."
        return response, None

    return None, "Request failed."


def _json_body(response: httpx.Response) -> object:
    try:
        return response.json()
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError("Malformed JSON response.") from exc


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _jina_rejection_reason(query: str, text: str) -> str | None:
    if len(text.strip()) < MIN_READER_CHARS:
        return f"Jina page content is too short ({len(text.strip())} characters)."
    if _PARKED_PAGE.search(text):
        return "Jina page appears to be a parked or for-sale domain."

    query_terms = {
        term for term in re.findall(r"[a-z0-9]{3,}", query.casefold())
        if term not in {
            "https", "http", "www", "com", "org", "net", "html",
            "the", "and", "for", "with", "from", "india", "startup",
            "business", "platform", "software", "service", "services",
            "tool", "tools", "market", "pricing",
        }
    }
    if query_terms:
        normalized_text = re.sub(r"[^a-z0-9]", "", text.casefold())
        if not any(term in normalized_text for term in query_terms):
            return "Jina page content does not overlap its query keywords."
    return None


def _result_evidence(
    query: str, source: str, records: Sequence[object], limit: int
) -> list[Evidence]:
    evidence: list[Evidence] = []
    for record in records[:limit]:
        if not isinstance(record, dict):
            continue
        title = _text(record.get("title"))
        snippet = _text(
            record.get("content")
            or record.get("snippet")
            or record.get("description")
            or record.get("story_text")
        )
        result_url = record.get("url")
        result_url = result_url if isinstance(result_url, str) and result_url else None
        text = ". ".join(part for part in (title, snippet) if part)
        if not text and result_url is None:
            continue
        evidence.append(_evidence(
            query,
            source,
            "ok",
            text,
            url=result_url,
            index=len(evidence) + 1,
        ))
    return evidence


def _payload_records(payload: object) -> list[object] | None:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("results", "hits", "data"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
            nested = _payload_records(value)
            if nested is not None:
                return nested
    return None


async def _jina_search(query: str, max_results: int) -> list[Evidence]:
    source = "jina_search"
    search_url = f"https://s.jina.ai/{quote(query, safe='')}"
    response, reason = await _request("GET", search_url)
    if reason:
        return _error(query, source, reason)
    assert response is not None

    body = response.text.strip()
    if not body:
        return _empty(query, source, "Jina search returned no results.")

    is_json = "json" in response.headers.get("content-type", "").casefold()
    if is_json or body.startswith(("{", "[")):
        try:
            payload = _json_body(response)
        except ValueError as exc:
            return _error(query, source, str(exc))
        records = _payload_records(payload)
        if records is None:
            return _error(query, source, "Unexpected Jina search response.")
        results = _result_evidence(query, source, records, max_results)
        return results or _empty(query, source, "Jina search returned no results.")

    links = re.findall(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", body)
    if links:
        return [
            _evidence(query, source, "ok", title, url=result_url, index=index)
            for index, (title, result_url) in enumerate(links[:max_results], 1)
        ]
    return [_evidence(query, source, "ok", body)]


async def web_search(query: str, max_results: int = 5) -> list[Evidence]:
    source = "tavily"
    try:
        limit = max(1, min(int(max_results), 20))
        api_key = (settings.TAVILY_API_KEY or "").strip()
        if not api_key:
            primary_error = _error(query, source, "TAVILY_API_KEY is not configured.")
            return primary_error + await _jina_search(query, limit)

        response, reason = await _request(
            "POST",
            "https://api.tavily.com/search",
            json_body={
                "api_key": api_key,
                "query": query,
                "max_results": limit,
                "search_depth": "basic",
                "include_answer": False,
            },
        )
        if reason:
            return _error(query, source, reason)
        assert response is not None
        try:
            payload = _json_body(response)
        except ValueError as exc:
            return _error(query, source, str(exc))
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            return _error(query, source, "Unexpected Tavily response.")
        results = _result_evidence(query, source, payload["results"], limit)
        return results or _empty(query, source, "Tavily returned no results.")
    except Exception as exc:
        return _error(query, source, f"Search failed ({type(exc).__name__}).")


async def read_url(url: str, query: str | None = None) -> list[Evidence]:
    source = "jina_reader"
    search_query = query or url
    try:
        if urlparse(url).scheme not in {"http", "https"}:
            return _error(search_query, source, "URL must use HTTP or HTTPS.", url=url)
        response, reason = await _request(
            "GET",
            f"https://r.jina.ai/{url}",
            headers={"Accept": "text/plain"},
        )
        if reason:
            return _error(search_query, source, reason, url=url)
        assert response is not None
        text = response.text.strip()
        if not text:
            return _empty(search_query, source, "Jina reader returned no text.", url=url)
        rejection = _jina_rejection_reason(search_query, text)
        if rejection:
            return _empty(
                search_query,
                source,
                f"Jina reader rejected page: {rejection}",
                url=url,
            )
        return [
            _evidence(
                search_query,
                source,
                "ok",
                reader_excerpt(text, search_query),
                url=url,
            )
        ]
    except Exception as exc:
        return _error(
            search_query,
            source,
            f"Reader failed ({type(exc).__name__}).",
            url=url,
        )


async def hacker_news(query: str, max_results: int = 5) -> list[Evidence]:
    source = "hacker_news"
    try:
        limit = max(1, min(int(max_results), 100))
        response, reason = await _request(
            "GET",
            "https://hn.algolia.com/api/v1/search",
            params={"query": query, "tags": "story", "hitsPerPage": limit},
        )
        if reason:
            return _error(query, source, reason)
        assert response is not None
        try:
            payload = _json_body(response)
        except ValueError as exc:
            return _error(query, source, str(exc))
        if not isinstance(payload, dict) or not isinstance(payload.get("hits"), list):
            return _error(query, source, "Unexpected Hacker News response.")

        results: list[Evidence] = []
        for hit in payload["hits"][:limit]:
            if not isinstance(hit, dict):
                continue
            title = _text(hit.get("title"))
            story = _text(hit.get("story_text"))
            url = hit.get("url")
            if not isinstance(url, str) or not url:
                object_id = hit.get("objectID")
                url = (
                    f"https://news.ycombinator.com/item?id={object_id}"
                    if object_id
                    else None
                )
            snippet = ". ".join(part for part in (title, story[:1000]) if part)
            if snippet or url:
                results.append(_evidence(
                    query,
                    source,
                    "ok",
                    snippet,
                    url=url,
                    index=len(results) + 1,
                ))
        return results or _empty(query, source, "Hacker News returned no results.")
    except Exception as exc:
        return _error(query, source, f"Hacker News search failed ({type(exc).__name__}).")


def _fetch_trends(keyword: str, geo: str) -> tuple[str, int] | None:
    from pytrends.request import TrendReq

    trends = TrendReq(
        hl="en-US",
        tz=0,
        timeout=(10, 10),
        retries=0,
        backoff_factor=0,
    )
    trends.build_payload([keyword], geo=geo, timeframe="today 12-m")
    frame = trends.interest_over_time()
    if frame.empty or keyword not in frame.columns:
        return None
    values = frame[keyword].dropna().tolist()
    if not values:
        return None
    first, last = float(values[0]), float(values[-1])
    direction = "rising" if last > first else "falling" if last < first else "flat"
    return direction, round(max(0.0, min(100.0, last)))


def _retryable_trends_error(error: Exception) -> bool:
    if isinstance(error, (TimeoutError, asyncio.TimeoutError)):
        return True
    if "timeout" in type(error).__name__.casefold():
        return True
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", getattr(error, "status_code", 0))
    return isinstance(status, int) and status >= 500


async def google_trends(keyword: str, geo: str = "IN") -> list[Evidence]:
    source = "google_trends"
    if not keyword.strip():
        return _empty(keyword, source, "Keyword is empty.")
    for attempt in range(2):
        try:
            async with TOOL_SEMAPHORE:
                loop = asyncio.get_running_loop()
                result = await loop.run_in_executor(None, _fetch_trends, keyword, geo)
            if result is None:
                return _empty(keyword, source, "Google Trends returned no data.")
            direction, relative_index = result
            return [_evidence(
                keyword,
                source,
                "ok",
                f"direction={direction}; relative_index={relative_index}",
            )]
        except Exception as exc:
            if attempt == 0 and _retryable_trends_error(exc):
                continue
            return _error(keyword, source, f"Google Trends failed ({type(exc).__name__}).")
    return _error(keyword, source, "Google Trends failed after one retry.")


async def gather_evidence(
    calls: Sequence[Awaitable[list[Evidence]]],
    *,
    id_prefix: str = "ev_",
) -> list[Evidence]:
    try:
        gathered = await asyncio.gather(*calls, return_exceptions=True)
    except Exception as exc:
        return [
            _evidence(
                "",
                "gather_evidence",
                "error",
                f"Could not gather tool results ({type(exc).__name__}).",
            )
        ]

    flattened: list[Evidence] = []
    for result in gathered:
        if isinstance(result, BaseException):
            flattened.extend(_error(
                "",
                "gather_evidence",
                f"Tool call failed ({type(result).__name__}).",
            ))
        elif isinstance(result, list):
            valid = [item for item in result if isinstance(item, Evidence)]
            flattened.extend(valid)
            if len(valid) != len(result):
                flattened.extend(_error(
                    "",
                    "gather_evidence",
                    "Tool call returned an invalid evidence item.",
                ))
        else:
            flattened.extend(_error(
                "",
                "gather_evidence",
                "Tool call returned an invalid result.",
            ))
    return [
        item.model_copy(update={"id": f"{id_prefix}{index:03d}"})
        for index, item in enumerate(flattened, 1)
    ]


def coverage(evidence: Sequence[Evidence]) -> float:
    return (
        sum(item.status == "ok" for item in evidence) / len(evidence)
        if evidence
        else 0.0
    )
