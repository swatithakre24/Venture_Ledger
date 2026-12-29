import asyncio
import contextvars
import email.utils
import json
import logging
import re
import time
from collections.abc import Callable, Mapping, Sequence
from functools import cached_property
from weakref import WeakKeyDictionary
from typing import TypeVar

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, ValidationError

from app.core.config import settings
from app.llm_budget import (
    add_json_schema_instructions,
    add_validation_note,
    estimate_input_tokens,
    trim_prompt,
)


ModelT = TypeVar("ModelT", bound=BaseModel)
ResultT = TypeVar("ResultT")
logger = logging.getLogger(__name__)
_progress_callback: contextvars.ContextVar[Callable[[str, str | None], None] | None] = (
    contextvars.ContextVar("llm_progress_callback", default=None)
)
_metrics_context: contextvars.ContextVar[dict[str, dict[str, object]] | None] = (
    contextvars.ContextVar("llm_metrics", default=None)
)
_disabled_provider_context: contextvars.ContextVar[set[str] | None] = (
    contextvars.ContextVar("llm_disabled_providers", default=None)
)
_NODE_BY_SCHEMA = {
    "PlanOutput": "planner",
    "MarketFindings": "market",
    "CostResearchOutput": "market",
    "CompetitorsOutput": "competitors",
    "ProductPlan": "product",
    "ProductCoreOutput": "product",
    "ProductRoadmapOutput": "product",
    "ProductTechStackOutput": "product",
    "FinanceInputs": "finance",
    "RestaurantFinanceInputs": "finance",
    "UnitEconomicsFinanceInputs": "finance",
    "RiskRegister": "risk",
    "PitchSummary": "pitch",
    "InvestorPitch": "pitch",
    "InvestorPitchDraft": "pitch",
    "StartupFeasibilityReport": "report",
    "FeasibilityReportDraft": "report",
}
_limiter: "TokenBucketLimiter | None" = None
_limiter_config: tuple[int, int, float] | None = None
_call_semaphores: WeakKeyDictionary[
    asyncio.AbstractEventLoop, tuple[int, asyncio.Semaphore]
] = WeakKeyDictionary()


class LLMCallError(RuntimeError):
    """A model call failed, preserving a sanitized cause for reporting."""

    def __init__(
        self,
        message: str,
        *,
        cause_type: str = "LLMCallError",
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.cause_type = cause_type
        self.status_code = status_code
        self.detail = message


class _BearerAuthChatAnthropic(ChatAnthropic):
    @cached_property
    def _client_params(self) -> dict[str, object]:
        params = super()._client_params.copy()
        params["auth_token"] = params.pop("api_key")
        return params


def create_chat_anthropic(
    *,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int = 2048,
) -> ChatAnthropic:
    model_kwargs: dict[str, object] = {
        "base_url": settings.ANTHROPIC_BASE_URL or None,
        "model": model or settings.ANTHROPIC_MODEL,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    auth_token = (settings.ANTHROPIC_AUTH_TOKEN or "").strip()
    if auth_token:
        return _BearerAuthChatAnthropic(
            api_key=auth_token,
            **model_kwargs,
        )
    return ChatAnthropic(
        api_key=(settings.ANTHROPIC_API_KEY or "").strip() or None,
        **model_kwargs,
    )


def create_chat_gemini(
    *,
    model: str,
    temperature: float | None = None,
    max_output_tokens: int = 2048,
) -> ChatGoogleGenerativeAI:
    credential = settings.gemini_credential
    if not credential:
        raise LLMCallError(
            "GEMINI_API_KEY is not configured.",
            cause_type="ConfigurationError",
        )
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=credential,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )


def get_llm_chain(
    temperature: float | None = None,
    *,
    max_output_tokens: int = 2048,
) -> tuple[BaseChatModel, ...]:
    resolved_temperature = (
        temperature
        if temperature is not None
        else settings.ANTHROPIC_TEMPERATURE
        if settings.ANTHROPIC_TEMPERATURE is not None
        else 0.2
    )
    providers: list[BaseChatModel] = []
    if settings.anthropic_credential:
        providers.append(
            create_chat_anthropic(
                temperature=resolved_temperature,
                max_tokens=max_output_tokens,
            )
        )
    if settings.gemini_credential:
        providers.extend(
            (
                create_chat_gemini(
                    model=settings.GEMINI_FLASH_LITE_MODEL,
                    temperature=resolved_temperature,
                    max_output_tokens=max_output_tokens,
                ),
                create_chat_gemini(
                    model=settings.GEMINI_HYDROGEN_MODEL,
                    temperature=resolved_temperature,
                    max_output_tokens=max_output_tokens,
                ),
            )
        )
    if not providers:
        raise LLMCallError(
            "No LLM credentials are configured. Set an Anthropic credential "
            "or GEMINI_API_KEY.",
            cause_type="ConfigurationError",
        )
    return tuple(providers)


def get_llm(
    temperature: float | None = None,
    *,
    max_output_tokens: int = 2048,
) -> BaseChatModel:
    return get_llm_chain(
        temperature,
        max_output_tokens=max_output_tokens,
    )[0]


async def invoke_with_fallback(
    llms: Sequence[BaseChatModel],
    messages: Sequence[BaseMessage],
    *,
    operation: str,
    transform: Callable[[BaseMessage], ResultT],
) -> ResultT:
    failures: list[str] = []
    sensitive_text = tuple(
        content
        for message in messages
        if isinstance((content := getattr(message, "content", None)), str)
        and content
    )
    for index, llm in enumerate(llms):
        provider = _provider_label(llm)
        try:
            response = await llm.ainvoke(messages)
            return transform(response)
        except Exception as exc:
            status_code = _status_code(exc)
            detail = _safe_error_message(exc, sensitive_text)
            failures.append(
                f"{provider}: {type(exc).__name__}"
                f"{f' (HTTP {status_code})' if status_code else ''}: {detail}"
            )
            if index < len(llms) - 1:
                logger.warning(
                    "LLM provider failed operation=%s provider=%s "
                    "status_code=%s; trying_fallback=%s detail=%s",
                    operation,
                    provider,
                    status_code,
                    _provider_label(llms[index + 1]),
                    detail,
                )
    last_error = failures[-1] if failures else "No providers were configured."
    raise LLMCallError(
        f"All configured LLM providers failed during {operation}: "
        + "; ".join(failures or [last_error]),
        cause_type="ProviderFallbackError",
    )


class TokenBucketLimiter:
    def __init__(
        self,
        tokens_per_minute: int,
        *,
        output_tokens_per_minute: int | None = None,
        safety_margin: float = 0.15,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], object] = asyncio.sleep,
    ) -> None:
        # Provider token accounting is not exact; reserve the configured margin.
        self.configured_tpm_limit = tokens_per_minute
        self.safety_margin = safety_margin
        self.observed_tpm_limit: int | None = None
        self.observed_remaining_tokens: int | None = None
        self.capacity = tokens_per_minute * (1 - safety_margin)
        self.tokens = self.capacity
        self.refill_per_second = self.capacity / 60
        self.configured_otpm_limit = (
            output_tokens_per_minute
            if output_tokens_per_minute is not None
            else tokens_per_minute
        )
        self.observed_otpm_limit: int | None = None
        # OTPM is a separate provider bucket; exact provider accounting is unverified.
        # Groq's exact output-token accounting is unverified; cap each request
        # at the configured OTPM limit and pace the full bucket.
        self.output_capacity = float(self.configured_otpm_limit)
        self.output_tokens = self.output_capacity
        self.output_refill_per_second = self.output_capacity / 60
        self.clock = clock
        self.sleep = sleep
        self.updated_at = clock()
        self._lock = asyncio.Lock()

    def update_from_headers(self, headers: Mapping[str, str]) -> None:
        normalized = {str(key).casefold(): value for key, value in headers.items()}
        limit_value = (
            normalized.get("anthropic-ratelimit-tokens-limit")
            or normalized.get("x-ratelimit-limit-tokens")
        )
        remaining_value = (
            normalized.get("anthropic-ratelimit-tokens-remaining")
            or normalized.get("x-ratelimit-remaining-tokens")
        )
        try:
            observed_limit = int(limit_value) if limit_value is not None else None
        except (TypeError, ValueError):
            observed_limit = None
        try:
            remaining = (
                max(0, int(remaining_value))
                if remaining_value is not None
                else None
            )
        except (TypeError, ValueError):
            remaining = None

        if observed_limit and observed_limit > 0:
            self.observed_tpm_limit = observed_limit
            self.capacity = observed_limit * (1 - self.safety_margin)
            self.refill_per_second = self.capacity / 60
            self.tokens = min(self.tokens, self.capacity)
        if remaining is not None:
            self.observed_remaining_tokens = remaining
            self.tokens = min(
                self.capacity,
                remaining * (1 - self.safety_margin),
            )
            self.updated_at = self.clock()

    def update_from_429(self, limit: int | None, used: int | None) -> None:
        if limit is None or limit <= 0:
            return
        self.observed_otpm_limit = limit
        self.output_capacity = float(limit)
        self.output_refill_per_second = self.output_capacity / 60
        if used is not None:
            remaining = max(0, limit - used)
            self.output_tokens = min(
                self.output_capacity,
                remaining * (1 - self.safety_margin),
            )
        else:
            self.output_tokens = 0.0
        self.updated_at = self.clock()

    def reconcile_output(self, reserved: int, actual: int) -> None:
        now = self.clock()
        self.output_tokens = min(
            self.output_capacity,
            self.output_tokens
            + (now - self.updated_at) * self.output_refill_per_second
            + reserved
            - actual,
        )
        self.updated_at = now

    async def acquire(
        self,
        token_count: int,
        output_token_count: int = 0,
        on_wait: Callable[[], None] | None = None,
    ) -> float:
        if token_count > self.capacity:
            raise ValueError("Call token estimate exceeds the configured TPM bucket.")
        if output_token_count > self.output_capacity:
            raise ValueError("Call output budget exceeds the configured OTPM bucket.")
        waited = 0.0
        async with self._lock:
            while True:
                now = self.clock()
                self.tokens = min(
                    self.capacity,
                    self.tokens + (now - self.updated_at) * self.refill_per_second,
                )
                self.output_tokens = min(
                    self.output_capacity,
                    self.output_tokens
                    + (now - self.updated_at) * self.output_refill_per_second,
                )
                self.updated_at = now
                if (
                    self.tokens >= token_count
                    and self.output_tokens >= output_token_count
                ):
                    self.tokens -= token_count
                    self.output_tokens -= output_token_count
                    return waited
                tpm_delay = (
                    max(0.0, token_count - self.tokens) / self.refill_per_second
                )
                otpm_delay = (
                    max(0.0, output_token_count - self.output_tokens)
                    / self.output_refill_per_second
                )
                delay = max(tpm_delay, otpm_delay)
                if on_wait:
                    on_wait()
                await self.sleep(delay)
                waited += delay


def set_llm_runtime(
    metrics: dict[str, dict[str, object]],
    progress_callback: Callable[[str, str | None], None] | None = None,
) -> tuple[contextvars.Token[dict[str, dict[str, object]] | None],
           contextvars.Token[Callable[[str, str | None], None] | None],
           contextvars.Token[set[str] | None]]:
    return (
        _metrics_context.set(metrics),
        _progress_callback.set(progress_callback),
        _disabled_provider_context.set(set()),
    )


def reset_llm_runtime(tokens: tuple[
    contextvars.Token[dict[str, dict[str, object]] | None],
    contextvars.Token[Callable[[str, str | None], None] | None],
    contextvars.Token[set[str] | None],
]) -> None:
    _metrics_context.reset(tokens[0])
    _progress_callback.reset(tokens[1])
    _disabled_provider_context.reset(tokens[2])


def _get_limiter() -> TokenBucketLimiter:
    global _limiter, _limiter_config
    config = (
        settings.LLM_TPM_LIMIT,
        settings.LLM_OTPM_LIMIT,
        settings.LLM_RATE_LIMIT_SAFETY_MARGIN,
    )
    if _limiter is None or _limiter_config != config:
        _limiter = TokenBucketLimiter(
            config[0],
            output_tokens_per_minute=config[1],
            safety_margin=config[2],
        )
        _limiter_config = config
    return _limiter


def _get_call_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    configured = settings.LLM_MAX_CONCURRENCY
    current = _call_semaphores.get(loop)
    if current is None or current[0] != configured:
        semaphore = asyncio.Semaphore(configured)
        _call_semaphores[loop] = (configured, semaphore)
        return semaphore
    return current[1]


def _output_budget(schema: type[BaseModel]) -> int:
    node = _NODE_BY_SCHEMA.get(schema.__name__, "pitch")
    if schema.__name__ == "CostResearchOutput":
        return min(
            settings.LLM_MAX_OUTPUT_TOKENS_COST_RESEARCH,
            settings.LLM_OTPM_LIMIT,
        )
    if schema.__name__ in {
        "ProductCoreOutput",
        "ProductRoadmapOutput",
        "ProductTechStackOutput",
    }:
        return min(
            settings.LLM_MAX_OUTPUT_TOKENS_PRODUCT_PART,
            settings.LLM_OTPM_LIMIT,
        )
    return min(
        getattr(settings, f"LLM_MAX_OUTPUT_TOKENS_{node.upper()}"),
        settings.LLM_OTPM_LIMIT,
    )


def _with_output_budget(llm: object, output_tokens: int) -> object:
    if isinstance(llm, BaseModel):
        model_fields = type(llm).model_fields
        output_field = (
            "max_tokens"
            if "max_tokens" in model_fields
            else "max_output_tokens"
            if "max_output_tokens" in model_fields
            else None
        )
        if output_field:
            return llm.model_copy(update={output_field: output_tokens})
    bind = getattr(llm, "bind", None)
    return bind(max_tokens=output_tokens) if callable(bind) else llm


def _structured_output_runnable(
    llm: BaseChatModel,
    schema: type[BaseModel],
) -> Runnable:
    if isinstance(llm, ChatGoogleGenerativeAI):
        return llm.bind_tools([schema], tool_choice=True)
    return llm.with_structured_output(schema, include_raw=True)


def _google_tool_output(raw_output: object, schema: type[BaseModel]) -> dict[str, object]:
    tool_calls = getattr(raw_output, "tool_calls", None)
    if not isinstance(tool_calls, list) or not tool_calls:
        invalid_tool_calls = getattr(raw_output, "invalid_tool_calls", None)
        detail = (
            f"Gemini returned invalid arguments for the required {schema.__name__} "
            "tool call."
            if isinstance(invalid_tool_calls, list) and invalid_tool_calls
            else f"Gemini returned no required {schema.__name__} tool call."
        )
        raise _StructuredOutputError(detail, _raw_content(raw_output))
    tool_call = tool_calls[0]
    if not isinstance(tool_call, Mapping):
        raise _StructuredOutputError(
            f"Gemini returned an invalid {schema.__name__} tool call.",
            _raw_content(raw_output),
        )
    arguments = tool_call.get("args")
    if not isinstance(arguments, Mapping):
        raise _StructuredOutputError(
            f"Gemini returned non-object arguments for {schema.__name__}.",
            _raw_content(raw_output),
        )
    return {
        "raw": raw_output,
        "parsed": dict(arguments),
        "parsing_error": None,
    }


def _status_code(error: Exception) -> int | None:
    candidates = (error, getattr(error, "response", None))
    for candidate in candidates:
        value = getattr(candidate, "status_code", None)
        if value is None:
            value = getattr(candidate, "code", None)
        try:
            if value is not None:
                return int(value)
        except (TypeError, ValueError):
            continue
    return None


def _provider_label(llm: BaseChatModel) -> str:
    model = getattr(llm, "model", None) or getattr(llm, "model_name", None)
    if isinstance(llm, ChatAnthropic):
        provider = "anthropic"
    elif isinstance(llm, ChatGoogleGenerativeAI):
        provider = "google"
    else:
        provider = type(llm).__name__
    return f"{provider}/{model}" if model else provider


def _configured_credentials() -> tuple[str, ...]:
    return tuple(
        credential
        for credential in (
            settings.anthropic_credential,
            settings.gemini_credential,
        )
        if credential
    )


def _safe_error_message(
    error: Exception,
    sensitive_text: tuple[str, ...] = (),
    *,
    max_chars: int | None = 240,
) -> str:
    message = str(error)
    response = getattr(error, "response", None)
    json_method = getattr(response, "json", None)
    if callable(json_method):
        try:
            body = json_method()
        except Exception:
            body = None
        if isinstance(body, dict):
            body_error = body.get("error")
            if isinstance(body_error, dict) and isinstance(body_error.get("message"), str):
                message = body_error["message"]

    for credential in _configured_credentials():
        message = message.replace(credential, "[REDACTED]")
    for sensitive in sensitive_text:
        if sensitive:
            message = message.replace(sensitive, "[REDACTED PROMPT]")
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
    message = " ".join(message.split()) or "No provider error message."
    return message[:max_chars] if max_chars is not None else message


def _retry_after(error: Exception) -> float | None:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if not isinstance(headers, Mapping):
        return None
    value = headers.get("Retry-After") or headers.get("retry-after")
    if not isinstance(value, str):
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            parsed = email.utils.parsedate_to_datetime(value)
            return max(0.0, (parsed.timestamp() - time.time()))
        except (TypeError, ValueError, OverflowError):
            return None


def _message_retry_after(error: Exception) -> float | None:
    message = _safe_error_message(error, max_chars=None)
    match = re.search(
        r"\b(?:try again|retry after)\s+(?:in\s+)?"
        r"(\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|m)\b",
        message,
        re.IGNORECASE,
    )
    if not match:
        return None
    delay = float(match.group(1))
    if match.group(2).casefold().startswith(("m", "min")):
        delay *= 60
    return max(0.0, delay)


def _output_rate_limit(error: Exception) -> dict[str, int | None]:
    message = _safe_error_message(error, max_chars=None)
    if not re.search(r"output tokens per minute|\bOTPM\b", message, re.IGNORECASE):
        return {}

    def value(name: str) -> int | None:
        match = re.search(
            rf"\b{name}\s+([\d,]+)",
            message,
            re.IGNORECASE,
        )
        return int(match.group(1).replace(",", "")) if match else None

    return {
        "limit": value("Limit"),
        "used": value("Used"),
        "requested": value("Requested"),
    }


def _rate_limit_headers(value: object) -> dict[str, str]:
    headers = getattr(value, "headers", None)
    if headers is None:
        metadata = getattr(value, "response_metadata", None)
        if isinstance(metadata, Mapping):
            headers = metadata.get("headers")
    if headers is None:
        response = getattr(value, "response", None)
        headers = getattr(response, "headers", None)
    if not isinstance(headers, Mapping):
        return {}
    return {
        str(name): str(header_value)
        for name, header_value in headers.items()
        if (
            "rate" in str(name).casefold()
            or "token" in str(name).casefold()
            or str(name).casefold() == "retry-after"
        )
    }


def _failed_generation(error: Exception) -> str | None:
    body = getattr(error, "body", None)
    if not isinstance(body, Mapping):
        return None
    detail = body.get("error")
    if isinstance(detail, Mapping):
        value = detail.get("failed_generation")
        return value if isinstance(value, str) else None
    value = getattr(detail, "failed_generation", None)
    return value if isinstance(value, str) else None


def _raw_content(message: object) -> str | None:
    content = getattr(message, "content", None)
    return content if isinstance(content, str) else None


_TRUNCATED_REASONS = frozenset({"length", "max_tokens"})


def _finish_reason(message: object) -> str | None:
    metadata = getattr(message, "response_metadata", None)
    if not isinstance(metadata, Mapping):
        return None
    reason = metadata.get("finish_reason") or metadata.get("stop_reason")
    if reason is None:
        return None
    name = getattr(reason, "name", None)
    normalized = str(name or reason).casefold()
    normalized = normalized.rsplit(".", 1)[-1]
    if normalized in _TRUNCATED_REASONS:
        return normalized
    return str(name or reason)


def _output_token_count(message: object) -> int | None:
    metadata = getattr(message, "usage_metadata", None)
    candidates = [metadata] if isinstance(metadata, Mapping) else []
    response_metadata = getattr(message, "response_metadata", None)
    if isinstance(response_metadata, Mapping):
        candidates.extend(
            response_metadata.get(key)
            for key in ("token_usage", "usage")
            if isinstance(response_metadata.get(key), Mapping)
        )
    for usage in candidates:
        for key in ("output_tokens", "completion_tokens"):
            count = usage.get(key)
            if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
                return count
    return None


def _repair_detail(
    error: Exception,
    sensitive_text: tuple[str, ...],
) -> str:
    message = str(error)
    for credential in _configured_credentials():
        message = message.replace(credential, "[REDACTED]")
    for sensitive in sensitive_text:
        if sensitive:
            message = message.replace(sensitive, "[REDACTED PROMPT]")
    message = re.sub(
        r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,;]+",
        r"\1[REDACTED]",
        message,
    )
    return " ".join(message.split())[: settings.LLM_REPAIR_DETAIL_CHARS]


def _recover_json(
    candidate: str | None,
    schema: type[ModelT],
) -> ModelT | None:
    if not candidate:
        return None
    try:
        value = json.loads(candidate)
        return schema.model_validate(value)
    except (json.JSONDecodeError, ValidationError):
        return None


class _StructuredOutputError(ValueError):
    def __init__(self, detail: str, raw_content: str | None = None) -> None:
        super().__init__(detail)
        self.raw_content = raw_content


def _input_budget(schema: type[BaseModel]) -> int:
    node = _NODE_BY_SCHEMA.get(schema.__name__, schema.__name__.casefold())
    if node == "pitch":
        return settings.LLM_MAX_INPUT_TOKENS_PITCH
    if node == "report":
        return settings.LLM_MAX_INPUT_TOKENS_REPORT
    return settings.LLM_MAX_INPUT_TOKENS_PER_CALL


async def structured_call(
    llm: BaseChatModel,
    schema: type[ModelT],
    system: str,
    user: str,
    *,
    fallback_llms: Sequence[BaseChatModel] = (),
) -> ModelT:
    async with _get_call_semaphore():
        configured_candidates = (llm, *fallback_llms)
        disabled_providers = _disabled_provider_context.get()
        candidates = tuple(
            candidate
            for candidate in configured_candidates
            if disabled_providers is None
            or _provider_label(candidate) not in disabled_providers
        )
        if not candidates:
            raise LLMCallError(
                "All configured LLM providers were unavailable earlier in this "
                "analysis.",
                cause_type="ProviderFallbackError",
            )
        failures: list[tuple[str, LLMCallError]] = []
        for index, candidate in enumerate(candidates):
            provider = _provider_label(candidate)
            try:
                result = await _structured_call_impl(
                    candidate,
                    schema,
                    system,
                    user,
                    provider_name=provider,
                )
                if failures:
                    logger.warning(
                        "LLM provider fallback succeeded node=%s schema=%s "
                        "provider=%s after=%s",
                        _NODE_BY_SCHEMA.get(schema.__name__, schema.__name__.casefold()),
                        schema.__name__,
                        provider,
                        ", ".join(name for name, _ in failures),
                    )
                return result
            except LLMCallError as exc:
                if exc.cause_type == "PromptBudgetError":
                    raise
                failures.append((provider, exc))
                if (
                    exc.status_code in {401, 403, 404}
                    and disabled_providers is not None
                    and provider not in disabled_providers
                ):
                    disabled_providers.add(provider)
                    logger.warning(
                        "LLM provider disabled for this analysis "
                        "provider=%s status_code=%s",
                        provider,
                        exc.status_code,
                    )
                if index < len(candidates) - 1:
                    logger.warning(
                        "LLM provider failed node=%s schema=%s provider=%s "
                        "cause=%s status_code=%s; trying_fallback=%s detail=%s",
                        _NODE_BY_SCHEMA.get(schema.__name__, schema.__name__.casefold()),
                        schema.__name__,
                        provider,
                        exc.cause_type,
                        exc.status_code,
                        _provider_label(candidates[index + 1]),
                        exc.detail,
                    )
                    continue
                if len(failures) == 1:
                    raise
                break

        last_error = failures[-1][1]
        details = "; ".join(
            f"{provider}: {error.cause_type}"
            f"{f' (HTTP {error.status_code})' if error.status_code else ''}: "
            f"{error.detail}"
            for provider, error in failures
        )
        raise LLMCallError(
            f"All configured LLM providers failed for {schema.__name__}: {details}",
            cause_type=last_error.cause_type,
            status_code=last_error.status_code,
        ) from last_error


async def _structured_call_impl(
    llm: BaseChatModel,
    schema: type[ModelT],
    system: str,
    user: str,
    *,
    provider_name: str,
) -> ModelT:
    user_prompt = user
    repair_retries = 0
    rate_limit_retries = 0
    payload_retries = 0
    configured_output_tokens = _output_budget(schema)
    output_tokens = configured_output_tokens
    node = _NODE_BY_SCHEMA.get(schema.__name__, schema.__name__.casefold())
    prompt_budget = _input_budget(schema)
    total_wait = 0.0
    estimated_tokens = 0
    retries = 0
    http_400_errors = 0
    http_429_errors = 0
    provider_errors: list[dict[str, object]] = []
    recovery_used = False
    repair_retry_used = False
    truncated = False
    output_tokens_used = 0
    output_tokens_reported = False
    provider_attempts: list[dict[str, object]] = []
    all_headers: dict[str, str] = {}
    reserved_output_tokens = 0
    schema_in_prompt = False
    # Retry policy: 400 gets one changed-prompt repair only when a failed generation
    # exists; 413 gets one trimmed retry; 429 gets up to two waits/retries;
    # 5xx gets none; structured validation gets one changed-prompt repair.
    call_system = (
        add_json_schema_instructions(system, schema)
        if schema_in_prompt
        else system
    )

    def record_metrics(limiter: TokenBucketLimiter) -> None:
        metrics = _metrics_context.get()
        if metrics is not None:
            snapshot: dict[str, object] = {
                "provider": provider_name,
                "estimated_input_tokens": estimated_tokens,
                "max_output_tokens": output_tokens,
                "limiter_wait_seconds": round(total_wait, 3),
                "retries": retries,
                "prompt_trimmed": prompt_trimmed,
                "rate_limit_headers": dict(all_headers),
                "output_tokens_used": (
                    output_tokens_used if output_tokens_reported else None
                ),
                "provider_attempts": [
                    dict(attempt) for attempt in provider_attempts
                ],
                "configured_tpm_limit": limiter.configured_tpm_limit,
                "observed_tpm_limit": limiter.observed_tpm_limit,
                "observed_remaining_tokens": limiter.observed_remaining_tokens,
                "configured_otpm_limit": limiter.configured_otpm_limit,
                "observed_otpm_limit": limiter.observed_otpm_limit,
                "http_400_errors": http_400_errors,
                "http_429_errors": http_429_errors,
                "provider_errors": list(provider_errors),
                "recovery_used": recovery_used,
                "repair_retry_used": repair_retry_used,
                "truncated": truncated,
            }
            previous = metrics.get(node, {})
            previous_calls = previous.get("calls", [])
            calls = (
                list(previous_calls)
                if isinstance(previous_calls, list)
                else []
            )
            calls.append(snapshot)
            all_errors = [
                error
                for call in calls
                if isinstance(call, Mapping)
                for error in call.get("provider_errors", [])
                if isinstance(error, dict)
            ]

            def total(name: str) -> int:
                return sum(
                    int(call.get(name, 0))
                    for call in calls
                    if isinstance(call, Mapping)
                    and isinstance(call.get(name, 0), int)
                )

            output_counts = [
                call["output_tokens_used"]
                for call in calls
                if isinstance(call, Mapping)
                and isinstance(call.get("output_tokens_used"), int)
            ]
            metrics[node] = {
                **snapshot,
                "estimated_input_tokens": total("estimated_input_tokens"),
                "limiter_wait_seconds": round(
                    sum(
                        float(call.get("limiter_wait_seconds", 0))
                        for call in calls
                        if isinstance(call, Mapping)
                        and isinstance(
                            call.get("limiter_wait_seconds"), (int, float)
                        )
                    ),
                    3,
                ),
                "retries": total("retries"),
                "output_tokens_used": (
                    sum(output_counts) if output_counts else None
                ),
                "http_400_errors": total("http_400_errors"),
                "http_429_errors": total("http_429_errors"),
                "provider_errors": all_errors,
                "calls": calls,
                "call_count": len(calls),
                "recovery_used": any(
                    call.get("recovery_used") is True
                    for call in calls
                    if isinstance(call, Mapping)
                ),
                "repair_retry_used": any(
                    call.get("repair_retry_used") is True
                    for call in calls
                    if isinstance(call, Mapping)
                ),
                "truncated": any(
                    call.get("truncated") is True
                    for call in calls
                    if isinstance(call, Mapping)
                ),
            }

    prompt_trimmed = False

    while True:
        try:
            before_trim_chars = len(user_prompt)
            user_prompt, trimmed = trim_prompt(
                schema,
                call_system,
                user_prompt,
                prompt_budget,
                schema_in_prompt=schema_in_prompt,
            )
            if trimmed:
                logger.warning(
                    "LLM prompt trimmed node=%s schema=%s budget_tokens=%d "
                    "chars_before=%d chars_after=%d",
                    node,
                    schema.__name__,
                    prompt_budget,
                    before_trim_chars,
                    len(user_prompt),
                )
            prompt_trimmed = prompt_trimmed or trimmed
            estimated_tokens = estimate_input_tokens(
                schema,
                call_system,
                user_prompt,
                schema_in_prompt=schema_in_prompt,
            )
            if estimated_tokens > prompt_budget:
                raise LLMCallError(
                    "Prompt exceeds the configured input-token budget.",
                    cause_type="PromptBudgetError",
                )
            limiter = _get_limiter()
            output_tokens = min(
                output_tokens,
                int(limiter.output_capacity),
            )
            progress = _progress_callback.get()
            waited = await limiter.acquire(
                estimated_tokens + output_tokens,
                output_tokens,
                on_wait=(
                    lambda: progress(node, "waiting for model rate limit")
                    if progress else None
                ),
            )
            reserved_output_tokens = output_tokens
            total_wait += waited
            if progress:
                progress(node, None)

            bound_llm = _with_output_budget(llm, output_tokens)
            if not isinstance(bound_llm, ChatGoogleGenerativeAI) and not callable(
                getattr(bound_llm, "with_structured_output", None)
            ):
                raise TypeError("The configured model does not support structured output.")
            structured_llm = _structured_output_runnable(bound_llm, schema)
            attempt: dict[str, object] = {
                "attempt": len(provider_attempts) + 1,
                "schema": schema.__name__,
                "max_output_tokens": output_tokens,
                "output_tokens_used": None,
                "finish_reason": None,
                "validation_error": None,
                "http_status": None,
            }
            provider_attempts.append(attempt)
            raw_response = await structured_llm.ainvoke([
                ("system", call_system),
                ("human", user_prompt),
            ])
            output = (
                _google_tool_output(raw_response, schema)
                if isinstance(bound_llm, ChatGoogleGenerativeAI)
                else raw_response
            )
            raw_output = (
                output.get("raw")
                if isinstance(output, dict) and "parsed" in output
                else output
            )
            all_headers.update(_rate_limit_headers(raw_output))
            limiter.update_from_headers(all_headers)
            token_count = _output_token_count(raw_output)
            finish_reason = _finish_reason(raw_output)
            attempt["output_tokens_used"] = token_count
            attempt["finish_reason"] = finish_reason
            if token_count is not None:
                output_tokens_used += token_count
                output_tokens_reported = True
            limiter.reconcile_output(
                reserved_output_tokens,
                token_count if token_count is not None else reserved_output_tokens,
            )
            reserved_output_tokens = 0
            if finish_reason in _TRUNCATED_REASONS:
                truncated = True
                detail = f"Provider ended output with finish_reason={finish_reason}."
                attempt["validation_error"] = detail
                if repair_retries == 0:
                    repair_retries += 1
                    retries += 1
                    repair_retry_used = True
                    logger.warning(
                        "LLM output truncated node=%s schema=%s attempt=%d "
                        "finish_reason=%s output_tokens_used=%s max_output_tokens=%d "
                        "action=retrying_shorter",
                        node,
                        schema.__name__,
                        attempt["attempt"],
                        finish_reason,
                        token_count if token_count is not None else "unknown",
                        output_tokens,
                    )
                    user_prompt = add_validation_note(
                        user,
                        f"{detail} Return shorter schema-valid JSON; trim optional "
                        "verbosity so the response fits within the output limit.",
                    )
                    continue
                logger.warning(
                    "LLM output truncated node=%s schema=%s attempt=%d "
                    "finish_reason=%s output_tokens_used=%s max_output_tokens=%d "
                    "action=failing",
                    node,
                    schema.__name__,
                    attempt["attempt"],
                    finish_reason,
                    token_count if token_count is not None else "unknown",
                    output_tokens,
                )
                record_metrics(limiter)
                raise LLMCallError(
                    f"Output truncated after one shorter-output retry: {detail}",
                    cause_type="OutputTruncatedError",
                )
            if isinstance(output, dict) and "parsed" in output:
                parse_error = output.get("parsing_error")
                raw_text = _raw_content(raw_output)
                if parse_error is not None:
                    result = _recover_json(raw_text, schema)
                    if result is not None:
                        recovery_used = True
                        logger.warning(
                            "Recovered structured output from JSON completion "
                            "node=%s schema=%s output_tokens_used=%s",
                            node,
                            schema.__name__,
                            token_count if token_count is not None else "unknown",
                        )
                    else:
                        detail = _repair_detail(
                            parse_error,
                            (call_system, user_prompt),
                        )
                        attempt["validation_error"] = detail
                        raise _StructuredOutputError(detail, raw_text)
                else:
                    result = schema.model_validate(output.get("parsed"))
            else:
                result = schema.model_validate(output)
            record_metrics(limiter)
            logger.info(
                "LLM call node=%s estimated_input_tokens=%d limiter_wait_seconds=%.3f "
                "retries=%d prompt_trimmed=%s output_tokens_used=%s "
                "http_400_errors=%d http_429_errors=%d recovery_used=%s "
                "repair_retry_used=%s truncated=%s "
                "configured_tpm_limit=%d observed_tpm_limit=%s "
                "rate_limit_headers=%s",
                node, estimated_tokens, total_wait, retries,
                prompt_trimmed or payload_retries > 0,
                output_tokens_used if output_tokens_reported else "unknown",
                http_400_errors, http_429_errors, recovery_used,
                repair_retry_used, truncated, limiter.configured_tpm_limit,
                limiter.observed_tpm_limit, dict(all_headers),
            )
            return result
        except ValidationError as exc:
            detail = _repair_detail(exc, (call_system, user_prompt))
            if provider_attempts:
                provider_attempts[-1]["validation_error"] = detail
            if repair_retries == 0:
                repair_retries += 1
                retries += 1
                repair_retry_used = True
                logger.warning(
                    "LLM structured validation failed node=%s schema=%s "
                    "action=repair_retry detail=%s",
                    node,
                    schema.__name__,
                    detail,
                )
                user_prompt = add_validation_note(
                    user,
                    f"{detail} Fix the validation error and return schema-valid JSON.",
                )
                continue
            logger.warning(
                "LLM structured validation failed node=%s schema=%s "
                "action=failing detail=%s",
                node,
                schema.__name__,
                detail,
            )
            record_metrics(limiter)
            raise LLMCallError(
                "Structured output failed validation after one repair retry: "
                f"{detail}",
                cause_type="ValidationError",
            ) from exc
        except _StructuredOutputError as exc:
            detail = _repair_detail(exc, (call_system, user_prompt))
            if provider_attempts:
                provider_attempts[-1]["validation_error"] = detail
            if repair_retries == 0:
                repair_retries += 1
                retries += 1
                repair_retry_used = True
                if exc.raw_content:
                    detail += f" Previous output: {exc.raw_content[:300]}"
                logger.warning(
                    "LLM structured parse failed node=%s schema=%s "
                    "action=repair_retry detail=%s",
                    node,
                    schema.__name__,
                    detail,
                )
                user_prompt = add_validation_note(
                    user,
                    f"{detail} Fix the JSON/schema error and return schema-valid JSON.",
                )
                continue
            logger.warning(
                "LLM structured parse failed node=%s schema=%s "
                "action=failing detail=%s",
                node,
                schema.__name__,
                detail,
            )
            record_metrics(limiter)
            raise LLMCallError(
                "Structured output failed validation after one repair retry: "
                f"{detail}",
                cause_type="OutputParserException",
            ) from exc
        except Exception as exc:
            if isinstance(exc, LLMCallError):
                raise
            if provider_attempts:
                attempt = provider_attempts[-1]
                attempt["http_status"] = _status_code(exc)
                attempt["provider_error"] = _safe_error_message(
                    exc,
                    (call_system, user_prompt),
                    max_chars=(
                        None if _status_code(exc) == 429
                        else settings.LLM_REPAIR_DETAIL_CHARS
                    ),
                )
            all_headers.update(_rate_limit_headers(exc))
            limiter.update_from_headers(all_headers)
            status_code = _status_code(exc)
            provider_error: dict[str, object] | None = None
            if status_code in {400, 429}:
                provider_error = {
                    "status_code": status_code,
                    "cause_type": type(exc).__name__,
                    "message": _safe_error_message(
                        exc,
                        (call_system, user_prompt),
                        max_chars=None if status_code == 429 else 240,
                    ),
                }
                provider_errors.append(provider_error)
            if status_code == 429:
                http_429_errors += 1
                if reserved_output_tokens:
                    limiter.reconcile_output(reserved_output_tokens, 0)
                    reserved_output_tokens = 0
                rate_limit = _output_rate_limit(exc)
                if rate_limit and provider_error is not None:
                    provider_error.update(rate_limit)
                    limiter.update_from_429(
                        rate_limit.get("limit"),
                        rate_limit.get("used"),
                    )
                    limit = rate_limit.get("limit")
                    requested = rate_limit.get("requested")
                    if (
                        limit is not None
                        and requested is not None
                        and requested > limit
                    ):
                        reduced = int(output_tokens * limit / requested)
                        output_tokens = max(1, min(output_tokens - 1, reduced))
                        if rate_limit.get("used") is None:
                            limiter.output_tokens = limiter.output_capacity
                            limiter.updated_at = limiter.clock()
            if status_code == 400:
                http_400_errors += 1
                failed_generation = _failed_generation(exc)
                recovered = _recover_json(failed_generation, schema)
                if recovered is not None:
                    recovery_used = True
                    record_metrics(limiter)
                    logger.warning(
                        "Recovered structured output from failed_generation "
                        "node=%s schema=%s",
                        node,
                        schema.__name__,
                    )
                    return recovered
                if failed_generation and repair_retries == 0:
                    repair_retries += 1
                    retries += 1
                    repair_retry_used = True
                    detail = _repair_detail(exc, (call_system, user_prompt))
                    detail += f" failed_generation: {failed_generation[:300]}"
                    logger.warning(
                        "LLM HTTP 400 failed_generation repair retry "
                        "node=%s schema=%s detail=%s",
                        node,
                        schema.__name__,
                        detail,
                    )
                    user_prompt = add_validation_note(user, detail)
                    continue
            if status_code == 413 and payload_retries == 0:
                payload_retries += 1
                retries += 1
                prompt_budget = max(
                    1,
                    int(prompt_budget * settings.LLM_413_RETRY_BUDGET_RATIO),
                )
                logger.warning(
                    "LLM HTTP 413 retrying with trimmed prompt node=%s schema=%s "
                    "new_budget_tokens=%d",
                    node,
                    schema.__name__,
                    prompt_budget,
                )
                try:
                    user_prompt, _ = trim_prompt(
                        schema,
                        call_system,
                        user,
                        prompt_budget,
                        force_trim=True,
                        schema_in_prompt=schema_in_prompt,
                    )
                except ValueError as trim_error:
                    raise LLMCallError(
                        "Prompt could not be reduced after HTTP 413.",
                        cause_type=type(exc).__name__,
                        status_code=413,
                    ) from trim_error
                continue
            if (
                status_code == 429
                and rate_limit_retries < settings.LLM_429_MAX_RETRIES
            ):
                header_wait = _retry_after(exc)
                message_wait = _message_retry_after(exc)
                wait_values = [
                    value
                    for value in (header_wait, message_wait)
                    if value is not None
                ]
                wait = max(wait_values) if wait_values else None
                if wait is None:
                    wait = settings.LLM_429_RETRY_BASE_SECONDS * (
                        2 ** rate_limit_retries
                    )
                wait = min(wait, settings.LLM_RETRY_AFTER_MAX_SECONDS)
                remaining_wait = max(
                    0.0,
                    settings.LLM_429_TOTAL_WAIT_MAX_SECONDS - total_wait,
                )
                wait = min(wait, remaining_wait)
                if provider_error is not None:
                    provider_error["retry_after_seconds"] = header_wait
                    provider_error["message_wait_seconds"] = message_wait
                    provider_error["wait_applied_seconds"] = round(wait, 3)
                    provider_error["output_rate_limit"] = rate_limit
                if not remaining_wait:
                    record_metrics(limiter)
                    raise LLMCallError(
                        _safe_error_message(
                            exc,
                            (call_system, user_prompt),
                            max_chars=None,
                        ),
                        cause_type=type(exc).__name__,
                        status_code=429,
                    ) from exc
                progress = _progress_callback.get()
                if progress and wait:
                    progress(node, "waiting for model rate limit")
                await asyncio.sleep(wait)
                total_wait += wait
                rate_limit_retries += 1
                retries += 1
                continue
            if provider_error is not None and status_code == 429:
                provider_error["retry_after_seconds"] = _retry_after(exc)
                provider_error["message_wait_seconds"] = _message_retry_after(exc)
                provider_error["wait_applied_seconds"] = 0.0
                provider_error["output_rate_limit"] = _output_rate_limit(exc)
            record_metrics(limiter)
            progress = _progress_callback.get()
            if progress:
                progress(node, None)
            logger.info(
                "LLM call node=%s estimated_input_tokens=%d limiter_wait_seconds=%.3f "
                "retries=%d output_tokens_used=%s http_400_errors=%d "
                "http_429_errors=%d recovery_used=%s repair_retry_used=%s "
                "configured_tpm_limit=%d observed_tpm_limit=%s "
                "rate_limit_headers=%s",
                node, estimated_tokens, total_wait, retries,
                output_tokens_used if output_tokens_reported else "unknown",
                http_400_errors, http_429_errors, recovery_used,
                repair_retry_used, limiter.configured_tpm_limit,
                limiter.observed_tpm_limit, dict(all_headers),
            )
            raise LLMCallError(
                _safe_error_message(exc, (call_system, user_prompt)),
                cause_type=type(exc).__name__,
                status_code=_status_code(exc),
            ) from exc
