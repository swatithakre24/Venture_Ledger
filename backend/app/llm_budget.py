import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel

from app.core.config import settings
from app.core_logic.state import Evidence


_WORD = re.compile(r"[a-z0-9]{3,}")
_STOP_WORDS = {
    "about", "after", "also", "and", "are", "for", "from", "how", "into",
    "market", "more", "news", "the", "their", "this", "with",
}
_UPSTREAM_MARKER = "UPSTREAM_JSON: "
_EVIDENCE_MARKER = "EVIDENCE_JSON: "
_VALIDATION_NOTE = "Previous structured output failed validation; correct the response."
_SCHEMA_NOTE = "Return only a JSON object matching this JSON Schema:\n"


def _terms(values: Sequence[str]) -> set[str]:
    return {
        word
        for value in values
        for word in _WORD.findall(value.casefold())
        if word not in _STOP_WORDS
    }


def compact_evidence(
    evidence: Sequence[Evidence],
    keywords: Sequence[str],
    *,
    top_n: int | None = None,
    snippet_chars: int | None = None,
) -> list[dict[str, object]]:
    terms = _terms(keywords)
    ranked = sorted(
        enumerate(evidence),
        key=lambda pair: (
            -len(terms & _terms([pair[1].query, pair[1].snippet])),
            pair[0],
        ),
    )
    limit = top_n if top_n is not None else settings.LLM_EVIDENCE_TOP_N
    cap = (
        snippet_chars
        if snippet_chars is not None
        else settings.LLM_EVIDENCE_SNIPPET_CHARS
    )
    return [
        {
            "id": item.id,
            "source": item.source,
            "query": item.query[: settings.LLM_EVIDENCE_QUERY_CHARS],
            "url": item.url,
            "snippet": item.snippet[:cap],
            "status": item.status,
        }
        for _, item in ranked[:limit]
    ]


def reader_excerpt(
    text: str,
    query: str,
    *,
    limit: int | None = None,
) -> str:
    cap = limit if limit is not None else settings.JINA_READER_PROMPT_CHARS
    if len(text) <= cap:
        return text
    terms = _terms([query])
    lowered = text.casefold()
    positions = [lowered.find(term) for term in terms if lowered.find(term) >= 0]
    center = min(positions) if positions else 0
    start = max(0, min(center - cap // 3, len(text) - cap))
    excerpt = text[start : start + cap]
    if start:
        excerpt = "..." + excerpt[3:]
    if start + cap < len(text):
        excerpt = excerpt[:-3] + "..."
    return excerpt


def _compact_upstream(value: Any, key: str = "") -> Any:
    if isinstance(value, dict):
        return {
            item_key: _compact_upstream(item, item_key)
            for item_key, item in value.items()
        }
    if isinstance(value, list):
        if key == "evidence_ids":
            return value
        return [
            _compact_upstream(item)
            for item in value[: settings.LLM_UPSTREAM_LIST_ITEMS]
        ]
    return value


def prompt_user_text(
    task: str,
    *,
    upstream: Mapping[str, object] | None = None,
    evidence: Sequence[Evidence] = (),
    keywords: Sequence[str] = (),
) -> str:
    parts = [task]
    if upstream:
        parts.append(
            _UPSTREAM_MARKER
            + json.dumps(
                _compact_upstream(dict(upstream)),
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
    if evidence:
        parts.append(
            _EVIDENCE_MARKER
            + json.dumps(
                compact_evidence(evidence, keywords),
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
    return "\n".join(parts)


def add_json_schema_instructions(
    system: str,
    schema: type[BaseModel],
) -> str:
    schema_json = json.dumps(
        schema.model_json_schema(),
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return f"{system}\n{_SCHEMA_NOTE}{schema_json}"


def add_validation_note(user: str, detail: str = "") -> str:
    note = _VALIDATION_NOTE
    if detail:
        note += " Details: " + " ".join(detail.split())[
            :settings.LLM_REPAIR_DETAIL_CHARS
        ]
    markers = [
        position for marker in (_UPSTREAM_MARKER, _EVIDENCE_MARKER)
        if (position := user.find(marker)) >= 0
    ]
    position = min(markers) if markers else len(user)
    return user[:position] + note + "\n" + user[position:]


def estimate_input_tokens(
    schema: type[BaseModel],
    system: str,
    user: str,
    *,
    schema_in_prompt: bool = False,
) -> int:
    tool_description = ""
    if not schema_in_prompt:
        tool_description = json.dumps(
            convert_to_openai_tool(schema),
            ensure_ascii=False,
            separators=(",", ":"),
        )
    return (len(system) + len(user) + len(tool_description) + 3) // 4


def _shrink_value(
    value: Any,
    string_limit: int,
    list_limit: int,
    key: str = "",
) -> Any:
    if key == "decision_critical":
        return value
    if isinstance(value, str):
        if len(value) <= string_limit:
            return value
        return value[: max(0, string_limit - 3)] + "..."
    if isinstance(value, list):
        if key == "evidence_ids":
            return value
        return [
            _shrink_value(item, string_limit, list_limit)
            for item in value[:list_limit]
        ]
    if isinstance(value, dict):
        return {
            item_key: _shrink_value(item, string_limit, list_limit, item_key)
            for item_key, item in value.items()
        }
    return value


def trim_prompt(
    schema: type[BaseModel],
    system: str,
    user: str,
    budget: int,
    *,
    force_trim: bool = False,
    schema_in_prompt: bool = False,
) -> tuple[str, bool]:
    """Drop low-ranked evidence, then shrink upstream context to fit the budget."""
    original_user = user
    protected_context: Any = None
    protected_prefix = ""
    upstream_prefix, upstream_separator, upstream_json = user.partition(
        _UPSTREAM_MARKER
    )
    if upstream_separator:
        try:
            original_upstream = json.loads(upstream_json)
        except json.JSONDecodeError:
            original_upstream = None
        if isinstance(original_upstream, dict):
            protected_context = original_upstream.get("decision_critical")
            protected_prefix = upstream_prefix + _UPSTREAM_MARKER

    if not force_trim and estimate_input_tokens(
        schema, system, user, schema_in_prompt=schema_in_prompt
    ) <= budget:
        return user, False

    evidence_prefix, separator, evidence_json = user.partition(_EVIDENCE_MARKER)
    if separator:
        try:
            evidence_items = json.loads(evidence_json)
        except json.JSONDecodeError:
            evidence_items = None
        if isinstance(evidence_items, list):
            if force_trim and evidence_items:
                evidence_items.pop()
            while evidence_items:
                candidate = (
                    evidence_prefix
                    + _EVIDENCE_MARKER
                    + json.dumps(evidence_items, ensure_ascii=False, separators=(",", ":"))
                )
                if estimate_input_tokens(
                    schema, system, candidate,
                    schema_in_prompt=schema_in_prompt,
                ) <= budget:
                    return candidate, True
                if len(evidence_items) > 1:
                    evidence_items.pop()
                    continue
                snippet = evidence_items[0].get("snippet")
                if isinstance(snippet, str) and snippet:
                    evidence_items[0]["snippet"] = snippet[:-128]
                    continue
                evidence_items.pop()
            user = evidence_prefix.rstrip()

    upstream_prefix, separator, upstream_json = user.partition(_UPSTREAM_MARKER)
    if separator:
        try:
            upstream = json.loads(upstream_json)
        except json.JSONDecodeError:
            upstream = None
        if isinstance(upstream, dict):
            for step in range(1, settings.LLM_UPSTREAM_TRIM_STEPS + 1):
                string_limit = max(0, settings.LLM_UPSTREAM_STRING_CHARS // (2 ** (step - 1)))
                list_limit = max(0, settings.LLM_UPSTREAM_LIST_ITEMS // (2 ** (step - 1)))
                candidate = (
                    upstream_prefix
                    + _UPSTREAM_MARKER
                    + json.dumps(
                        _shrink_value(upstream, string_limit, list_limit),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
                if estimate_input_tokens(
                    schema, system, candidate,
                    schema_in_prompt=schema_in_prompt,
                ) <= budget:
                    return candidate, True
            user = (
                protected_prefix
                + json.dumps(
                    {"decision_critical": protected_context},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                if protected_context is not None
                else upstream_prefix.rstrip()
            )

    if estimate_input_tokens(
        schema, system, user, schema_in_prompt=schema_in_prompt
    ) > budget:
        if protected_context is not None:
            protected_user = (
                protected_prefix
                + json.dumps(
                    {"decision_critical": protected_context},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
            if estimate_input_tokens(
                schema,
                system,
                protected_user,
                schema_in_prompt=schema_in_prompt,
            ) > budget:
                raise ValueError(
                    "Decision-critical finance, verdict, and risk context "
                    "cannot fit the configured input budget."
                )
            return protected_user, True
        schema_chars = 0
        if not schema_in_prompt:
            schema_chars = len(json.dumps(
                convert_to_openai_tool(schema),
                ensure_ascii=False,
                separators=(",", ":"),
            ))
        available_chars = max(0, budget * 4 - len(system) - schema_chars - 3)
        if len(user) > available_chars:
            user = user[:max(0, available_chars - 3)] + "..."
        if estimate_input_tokens(
            schema, system, user, schema_in_prompt=schema_in_prompt
        ) > budget:
            raise ValueError("System prompt and schema exceed the configured input budget.")
    if force_trim and user == original_user:
        user = user[:max(
            0,
            int(len(user) * settings.LLM_413_RETRY_BUDGET_RATIO),
        )] + "..."
    return user, True
