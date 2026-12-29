import asyncio
from collections.abc import Sequence
from typing import cast

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from app.core.config import Settings, settings
from app.core_logic.state import Evidence, FinanceInputs, NumericClaim
from app.graph.common import node_failure_reason
from app.graph.schemas import (
    CostResearchOutput,
    FeasibilityReportDraft,
    InvestorPitchDraft,
    MarketFindings,
    PlanOutput,
    ProductPrice,
    Risk,
    RiskRegister,
    RoadmapPhase,
)
from app.services.llm_service import LLMService
from app.llm import (
    LLMCallError,
    TokenBucketLimiter,
    _google_tool_output,
    _input_budget,
    _output_budget,
    _structured_output_runnable,
    _with_output_budget,
    get_llm,
    get_llm_chain,
    invoke_with_fallback,
    reset_llm_runtime,
    set_llm_runtime,
    structured_call,
)
from app.llm_budget import prompt_user_text


class SmallSchema(BaseModel):
    answer: str


def test_output_budgets_use_dedicated_cost_pitch_report_and_risk_caps(monkeypatch):
    monkeypatch.setattr(settings, "LLM_OTPM_LIMIT", 25_000)
    monkeypatch.setattr(settings, "LLM_MAX_INPUT_TOKENS_PER_CALL", 12_000)
    monkeypatch.setattr(settings, "LLM_MAX_INPUT_TOKENS_PITCH", 20_000)
    monkeypatch.setattr(settings, "LLM_MAX_INPUT_TOKENS_REPORT", 20_000)
    monkeypatch.setattr(settings, "LLM_MAX_OUTPUT_TOKENS_MARKET", 3_500)
    monkeypatch.setattr(settings, "LLM_MAX_OUTPUT_TOKENS_COST_RESEARCH", 6_000)
    monkeypatch.setattr(settings, "LLM_MAX_OUTPUT_TOKENS_PITCH", 8_000)
    monkeypatch.setattr(settings, "LLM_MAX_OUTPUT_TOKENS_REPORT", 12_000)
    monkeypatch.setattr(settings, "LLM_MAX_OUTPUT_TOKENS_RISK", 8_000)

    assert _output_budget(MarketFindings) == 3_500
    assert _output_budget(CostResearchOutput) == 6_000
    assert _output_budget(InvestorPitchDraft) == 8_000
    assert _output_budget(FeasibilityReportDraft) == 12_000
    assert _output_budget(RiskRegister) == 8_000
    assert _input_budget(InvestorPitchDraft) == 20_000
    assert _input_budget(FeasibilityReportDraft) == 20_000


class FakeResponse:
    status_code = 404

    def json(self):
        return {
            "error": {
                "message": (
                    "Authorization: Bearer test-secret model unavailable for user text."
                )
            }
        }


class NotFoundError(Exception):
    response = FakeResponse()


class FailingRunnable:
    async def ainvoke(self, _messages):
        raise NotFoundError("provider failure")


class FailingChat:
    def with_structured_output(self, _schema, **_kwargs):
        return FailingRunnable()


class InvalidRunnable:
    async def ainvoke(self, _messages):
        return {}


class InvalidChat:
    def with_structured_output(self, _schema, **_kwargs):
        return InvalidRunnable()


class ErrorResponse:
    def __init__(self, status_code: int, headers: dict[str, str] | None = None):
        self.status_code = status_code
        self.headers = headers or {}


class ProviderError(Exception):
    def __init__(
        self,
        status_code: int,
        headers: dict[str, str] | None = None,
        message: str | None = None,
    ):
        super().__init__(message or f"HTTP {status_code}")
        self.response = ErrorResponse(status_code, headers)


class FailedGenerationError(ProviderError):
    def __init__(self, generated: str):
        super().__init__(400)
        self.body = {"error": {"failed_generation": generated}}


class TruncatedRawMessage:
    content = '{"partial":'
    response_metadata = {"finish_reason": "length"}
    usage_metadata = {"output_tokens": 123}


class SequenceRunnable:
    def __init__(self, outcomes, prompts):
        self.outcomes = outcomes
        self.prompts = prompts
        self.bindings = []

    def bind(self, **kwargs):
        self.bindings.append(kwargs)
        return self

    async def ainvoke(self, messages):
        self.prompts.append(messages[1][1])
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class SequenceChat:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.prompts = []
        self.bindings = []
        self.runnable = SequenceRunnable(self.outcomes, self.prompts)

    def bind(self, **kwargs):
        self.bindings.append(kwargs)
        return self

    def with_structured_output(self, _schema, **_kwargs):
        return self.runnable


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps: list[float] = []

    async def sleep(self, seconds: float):
        self.sleeps.append(seconds)
        self.now += seconds


def _evidence(count: int = 8) -> list[Evidence]:
    return [
        Evidence(
            id=f"ev-{index}",
            source="fake",
            query="restaurant software",
            snippet="Restaurant software evidence. " * 10,
            status="ok",
        )
        for index in range(count)
    ]


def test_anthropic_model_is_configured_by_default():
    assert Settings.model_fields["ANTHROPIC_MODEL"].default == "claude-sonnet-4-6"
    assert (
        Settings.model_fields["GEMINI_FLASH_LITE_MODEL"].default
        == "gemini-3.5-flash-lite"
    )
    assert (
        Settings.model_fields["GEMINI_HYDROGEN_MODEL"].default
        == "gemini-4-hydrogen"
    )
    assert settings.ANTHROPIC_MODEL


def test_get_llm_requires_any_supported_provider_key(monkeypatch):
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", None)
    monkeypatch.setattr(settings, "ANTHROPIC_AUTH_TOKEN", None)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", None)
    with pytest.raises(
        LLMCallError,
        match="No LLM credentials are configured",
    ):
        get_llm(temperature=0.2)


def test_legacy_llm_service_defers_client_creation_without_api_key(monkeypatch):
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", None)
    monkeypatch.setattr(settings, "ANTHROPIC_AUTH_TOKEN", None)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", None)

    service = LLMService()

    with pytest.raises(
        LLMCallError,
        match="No LLM credentials are configured",
    ):
        service._get_llm()


def test_get_llm_uses_configured_anthropic_model(monkeypatch):
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "test-anthropic-secret")
    monkeypatch.setattr(settings, "ANTHROPIC_AUTH_TOKEN", None)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", None)
    monkeypatch.setattr(settings, "ANTHROPIC_MODEL", "claude-test-model")

    llm = get_llm(temperature=0.2)

    assert isinstance(llm, ChatAnthropic)
    assert llm.model == "claude-test-model"


def test_get_llm_uses_gateway_token_url_and_configured_temperature(monkeypatch):
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", None)
    monkeypatch.setattr(settings, "ANTHROPIC_AUTH_TOKEN", "test-gateway-secret")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", None)
    monkeypatch.setattr(settings, "ANTHROPIC_BASE_URL", "https://gateway.example")
    monkeypatch.setattr(settings, "ANTHROPIC_MODEL", "claude-test-model")
    monkeypatch.setattr(settings, "ANTHROPIC_TEMPERATURE", 1.0)

    llm = get_llm()

    assert isinstance(llm, ChatAnthropic)
    assert llm.model == "claude-test-model"
    assert llm.anthropic_api_url == "https://gateway.example"
    assert llm.temperature == 1.0
    assert llm._async_client.auth_headers == {
        "Authorization": "Bearer test-gateway-secret",
    }


def test_gemini_models_are_selected_in_declared_fallback_order(monkeypatch):
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", None)
    monkeypatch.setattr(settings, "ANTHROPIC_AUTH_TOKEN", None)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-gemini-secret")

    llms = get_llm_chain(temperature=0.2)

    assert len(llms) == 2
    assert all(isinstance(llm, ChatGoogleGenerativeAI) for llm in llms)
    assert llms[0].model.endswith("gemini-3.5-flash-lite")
    assert llms[1].model.endswith("gemini-4-hydrogen")
    assert llms[0].max_output_tokens == 2048


def test_gemini_structured_calls_require_the_declared_tool():
    gemini = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key="test-gemini-secret",
        temperature=0.2,
    )
    runnable = _structured_output_runnable(gemini, MarketFindings)

    assert runnable.kwargs["tool_choice"] is True


def test_google_tool_call_arguments_become_schema_input():
    class RawToolResponse:
        content = ""
        tool_calls = [{"args": {"summary": "Local demand is unverified."}}]
        invalid_tool_calls = []

    normalized = _google_tool_output(RawToolResponse(), MarketFindings)

    assert normalized["parsed"] == {"summary": "Local demand is unverified."}
    assert isinstance(
        MarketFindings.model_validate(normalized["parsed"]),
        MarketFindings,
    )


def test_google_missing_tool_call_retries_as_structured_parse_failure():
    class RawTextResponse:
        content = "I cannot provide a structured response."
        tool_calls = []
        invalid_tool_calls = []

    with pytest.raises(ValueError, match="required MarketFindings tool call"):
        _google_tool_output(RawTextResponse(), MarketFindings)


def test_anthropic_remains_primary_with_gemini_fallbacks(monkeypatch):
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "test-anthropic-secret")
    monkeypatch.setattr(settings, "ANTHROPIC_AUTH_TOKEN", None)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-gemini-secret")

    llms = get_llm_chain(temperature=0.2)

    assert isinstance(llms[0], ChatAnthropic)
    assert llms[1].model.endswith("gemini-3.5-flash-lite")
    assert llms[2].model.endswith("gemini-4-hydrogen")


class DirectInvokeChat:
    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = 0

    async def ainvoke(self, _messages):
        self.calls += 1
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def test_legacy_llm_calls_fall_through_to_next_provider():
    primary = DirectInvokeChat(ProviderError(403))
    fallback = DirectInvokeChat(AIMessage(content="generated"))

    result = asyncio.run(invoke_with_fallback(
        cast(Sequence[BaseChatModel], (primary, fallback)),
        [],
        operation="test generation",
        transform=lambda response: response.content,
    ))

    assert result == "generated"
    assert primary.calls == 1
    assert fallback.calls == 1


def test_legacy_agent_service_uses_gemini_after_primary_failure(monkeypatch):
    primary = DirectInvokeChat(ProviderError(403))
    fallback = DirectInvokeChat(AIMessage(content='{"ok": true}'))
    monkeypatch.setattr(
        "app.services.llm_service.get_llm_chain",
        lambda *_args, **_kwargs: (primary, fallback),
    )
    service = LLMService()

    result = asyncio.run(service.generate_structured(
        "Return JSON.",
        "Say OK.",
        {"ok": "boolean"},
    ))

    assert result == {"ok": True}
    assert primary.calls == 1
    assert fallback.calls == 1


def test_gemini_credential_is_redacted_from_provider_errors(monkeypatch):
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", None)
    monkeypatch.setattr(settings, "ANTHROPIC_AUTH_TOKEN", None)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-gemini-secret")
    primary = DirectInvokeChat(
        ProviderError(403, message="Rejected key test-gemini-secret")
    )

    with pytest.raises(LLMCallError) as caught:
        asyncio.run(invoke_with_fallback(
            cast(Sequence[BaseChatModel], (primary,)),
            [],
            operation="test generation",
            transform=lambda response: response.content,
        ))

    assert "test-gemini-secret" not in str(caught.value)
    assert "[REDACTED]" in str(caught.value)


def test_structured_error_preserves_cause_status_and_redacts_secret(monkeypatch):
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "test-secret")
    monkeypatch.setattr(settings, "ANTHROPIC_AUTH_TOKEN", None)
    with pytest.raises(LLMCallError) as caught:
        asyncio.run(structured_call(
            cast(ChatAnthropic, FailingChat()),
            SmallSchema,
            "system text",
            "user text",
        ))

    error = caught.value
    assert error.cause_type == "NotFoundError"
    assert error.status_code == 404
    assert error.detail == (
        "Authorization: Bearer [REDACTED] model unavailable for [REDACTED PROMPT]."
    )
    assert "test-secret" not in str(error)
    assert "user text" not in str(error)


def test_structured_call_falls_back_after_provider_failure(monkeypatch):
    monkeypatch.setattr(
        "app.llm._get_limiter",
        lambda: TokenBucketLimiter(10000, safety_margin=0),
    )
    primary = SequenceChat([ProviderError(403, message="model unavailable")])
    fallback = SequenceChat([{"answer": "valid result"}])

    result = asyncio.run(structured_call(
        cast(ChatAnthropic, primary),
        SmallSchema,
        "system text",
        "user text",
        fallback_llms=(cast(ChatAnthropic, fallback),),
    ))

    assert result.answer == "valid result"
    assert len(primary.prompts) == 1
    assert len(fallback.prompts) == 1


def test_structured_call_skips_provider_after_auth_failure_for_analysis(monkeypatch):
    monkeypatch.setattr(
        "app.llm._get_limiter",
        lambda: TokenBucketLimiter(10000, safety_margin=0),
    )
    primary = SequenceChat([
        ProviderError(403, message="model unavailable"),
    ])
    primary.model = "unavailable-primary"
    fallback = SequenceChat([
        {"answer": "first"},
        {"answer": "second"},
    ])
    fallback.model = "working-fallback"
    runtime_tokens = set_llm_runtime({})

    async def call_twice():
        first = await structured_call(
            cast(ChatAnthropic, primary),
            SmallSchema,
            "system",
            "prompt",
            fallback_llms=(cast(ChatAnthropic, fallback),),
        )
        second = await structured_call(
            cast(ChatAnthropic, primary),
            SmallSchema,
            "system",
            "prompt",
            fallback_llms=(cast(ChatAnthropic, fallback),),
        )
        return first, second

    try:
        first, second = asyncio.run(call_twice())
    finally:
        reset_llm_runtime(runtime_tokens)

    assert (first.answer, second.answer) == ("first", "second")
    assert len(primary.prompts) == 1
    assert len(fallback.prompts) == 2


def test_structured_call_uses_google_max_output_tokens_field():
    class GoogleStyleModel(BaseModel):
        max_output_tokens: int = 1

    bounded = _with_output_budget(GoogleStyleModel(), 1234)

    assert bounded.max_output_tokens == 1234


def test_plan_keyword_queries_from_model_are_compacted_to_three_words():
    plan = PlanOutput(
        normalized_idea="Flower shop",
        category="flower shop",
        geography="Bhawarkua, Indore",
        target_customer="Local flower buyers",
        keyword_queries=["retail florist business market demand", "flower delivery"],
    )

    assert plan.keyword_queries == ["retail florist business", "flower delivery"]
    assert all(1 <= len(query.split()) <= 3 for query in plan.keyword_queries)


def test_market_summary_list_from_model_is_joined_without_losing_text():
    findings = MarketFindings.model_validate({
        "summary": [
            "Retail flower demand rises during festivals.",
            "Local shops source from wholesale markets.",
        ],
    })

    assert findings.summary == (
        "Retail flower demand rises during festivals.\n"
        "Local shops source from wholesale markets."
    )


def test_cost_research_marks_unbased_estimates_unverified_and_keeps_valid_lines(
    caplog,
):
    result = CostResearchOutput.model_validate({
        "benchmarks": [
            {
                "category": "rent",
                "item": "shop rent",
                "low": 15000,
                "base": 25000,
                "high": 40000,
                "currency": "INR",
                "label": "estimate",
            },
            {
                "category": "equipment",
                "item": "refrigerator",
                "low": 20000,
                "base": 30000,
                "high": 50000,
                "currency": "INR",
                "label": "estimate",
                "basis": "Range reflects entry-level commercial refrigeration.",
            },
        ],
    })

    assert [item.category for item in result.benchmarks] == ["rent", "equipment"]
    assert result.benchmarks[0].label == "estimate"
    assert "Unverified planning assumption for shop rent" in (
        result.benchmarks[0].basis
    )
    assert "confirm with local quotes" in result.benchmarks[0].basis
    assert "1 cost benchmark(s) had no basis" in result.notes
    assert "Normalized 1 cost research benchmark(s)" in caplog.text


def test_product_price_downgrades_uncited_evidence_and_normalizes_unit_period(caplog):
    price = ProductPrice.model_validate({
        "amount": {
            "value": 499,
            "tag": "evidence",
            "basis": "Typical local bouquet price.",
            "currency": "INR",
        },
        "currency": "INR",
        "period": "per bouquet",
    })

    assert price.amount.tag == "assumption"
    assert price.amount.evidence_id is None
    assert "No evidence ID was supplied" in price.amount.basis
    assert price.period == "per_unit"
    assert price.unit == "per bouquet"
    assert "no evidence ID" in caplog.text

    monthly = ProductPrice.model_validate({
        "amount": {"value": 100, "tag": "assumption", "basis": "Test assumption."},
        "currency": "INR",
        "period": "per month",
    })
    assert monthly.period == "monthly"


def test_roadmap_duration_without_tag_is_an_explicit_assumption(caplog):
    phase = RoadmapPhase.model_validate({
        "name": "Launch",
        "outcome": "Open the shop.",
        "months": {"value": 2},
    })

    assert phase.months.tag == "assumption"
    assert phase.months.unit == "months"
    assert "confirm with the delivery team" in phase.months.basis
    assert "source tag was missing" in caplog.text


def test_risk_demand_category_normalizes_to_market(caplog):
    register = RiskRegister.model_validate({
        "risks": [{
            "description": "Demand may be insufficient.",
            "category": "demand",
            "likelihood": 3,
            "impact": 4,
            "mitigation": "Run a paid pilot.",
            "assumption": True,
        }],
        "regulatory_flag": False,
    })

    assert register.risks[0].category == "market"
    assert "normalized from demand to market" in caplog.text


def test_unknown_risk_categories_still_fail_validation():
    with pytest.raises(ValueError, match="Input should be"):
        Risk.model_validate({
            "description": "Unknown risk category.",
            "category": "demand-generation",
            "likelihood": 3,
            "impact": 4,
            "mitigation": "Review.",
            "assumption": True,
        })


def test_structured_validation_error_is_identifiable_after_one_retry():
    with pytest.raises(LLMCallError) as caught:
        asyncio.run(structured_call(
            cast(ChatAnthropic, InvalidChat()),
            SmallSchema,
            "system text",
            "user text",
        ))

    assert caught.value.cause_type == "ValidationError"
    assert caught.value.status_code is None
    assert caught.value.detail.startswith(
        "Structured output failed validation after one repair retry:"
    )
    assert "answer" in caught.value.detail


def test_token_bucket_waits_for_capacity_with_fake_clock():
    clock = FakeClock()
    limiter = TokenBucketLimiter(
        100,
        safety_margin=0,
        clock=lambda: clock.now,
        sleep=clock.sleep,
    )

    async def exercise():
        assert await limiter.acquire(90) == 0
        return await limiter.acquire(20)

    assert asyncio.run(exercise()) == pytest.approx(6)
    assert clock.sleeps == [pytest.approx(6)]


def test_limiter_wait_emits_progress_and_records_call_metrics(monkeypatch):
    clock = FakeClock()
    limiter = TokenBucketLimiter(
        2500,
        safety_margin=0,
        clock=lambda: clock.now,
        sleep=clock.sleep,
    )
    limiter.tokens = 0
    monkeypatch.setattr("app.llm._get_limiter", lambda: limiter)
    metrics = {}
    progress = []
    context_tokens = set_llm_runtime(
        metrics,
        lambda node, message: progress.append((node, message)),
    )
    plan = PlanOutput(
        normalized_idea="AI restaurants",
        category="software",
        geography="India",
        target_customer="Restaurants",
    )

    try:
        result = asyncio.run(structured_call(
            cast(ChatAnthropic, SequenceChat([plan])),
            PlanOutput,
            "system",
            "Say OK.",
        ))
    finally:
        reset_llm_runtime(context_tokens)

    assert result.normalized_idea == "AI restaurants"
    assert progress[0] == ("planner", "waiting for model rate limit")
    assert progress[-1] == ("planner", None)
    assert metrics["planner"]["limiter_wait_seconds"] > 0
    assert metrics["planner"]["estimated_input_tokens"] > 0


def test_http_413_retries_once_with_a_different_trimmed_prompt(monkeypatch):
    monkeypatch.setattr(settings, "LLM_MAX_INPUT_TOKENS_PER_CALL", 1000)
    monkeypatch.setattr(settings, "LLM_413_RETRY_BUDGET_RATIO", 0.5)
    monkeypatch.setattr(
        "app.llm._get_limiter",
        lambda: TokenBucketLimiter(10000, safety_margin=0),
    )
    chat = SequenceChat([ProviderError(413), {"answer": "ok"}])
    user = prompt_user_text(
        "Analyze restaurant software.",
        upstream={"idea": "restaurant operations"},
        evidence=_evidence(),
        keywords=["restaurant software"],
    )

    result = asyncio.run(structured_call(
        cast(ChatAnthropic, chat), SmallSchema, "system", user
    ))

    assert result.answer == "ok"
    assert len(chat.prompts) == 2
    assert chat.prompts[0] != chat.prompts[1]
    assert len(chat.prompts[1]) < len(chat.prompts[0])


def test_429_honors_retry_after_but_never_exceeds_configured_cap(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(settings, "LLM_RETRY_AFTER_MAX_SECONDS", 60)
    monkeypatch.setattr(settings, "LLM_MAX_INPUT_TOKENS_PER_CALL", 1000)
    monkeypatch.setattr(
        "app.llm._get_limiter",
        lambda: TokenBucketLimiter(10000, safety_margin=0),
    )
    monkeypatch.setattr("app.llm.asyncio.sleep", clock.sleep)
    chat = SequenceChat([
        ProviderError(429, {"Retry-After": "120"}),
        {"answer": "ok"},
    ])

    result = asyncio.run(structured_call(
        cast(ChatAnthropic, chat), SmallSchema, "system", "Say OK."
    ))

    assert result.answer == "ok"
    assert clock.sleeps == [60]


def test_429_retries_at_most_twice(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(settings, "LLM_RETRY_AFTER_MAX_SECONDS", 60)
    monkeypatch.setattr(settings, "LLM_429_MAX_RETRIES", 2)
    monkeypatch.setattr("app.llm.asyncio.sleep", clock.sleep)
    monkeypatch.setattr(
        "app.llm._get_limiter",
        lambda: TokenBucketLimiter(10000, safety_margin=0),
    )
    chat = SequenceChat([
        ProviderError(429),
        ProviderError(429),
        ProviderError(429),
    ])

    with pytest.raises(LLMCallError) as caught:
        asyncio.run(structured_call(
            cast(ChatAnthropic, chat), SmallSchema, "system", "Say OK."
        ))

    assert caught.value.status_code == 429
    assert len(chat.prompts) == 3
    assert clock.sleeps == [0.5, 1.0]


def test_429_parses_provider_wait_and_keeps_full_sanitized_metrics(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(settings, "LLM_RETRY_AFTER_MAX_SECONDS", 60)
    monkeypatch.setattr(settings, "LLM_429_TOTAL_WAIT_MAX_SECONDS", 90)
    monkeypatch.setattr(settings, "LLM_429_MAX_RETRIES", 4)
    monkeypatch.setattr(settings, "LLM_MAX_INPUT_TOKENS_PER_CALL", 1000)
    monkeypatch.setattr("app.llm.asyncio.sleep", clock.sleep)
    limiter = TokenBucketLimiter(
        10000,
        output_tokens_per_minute=1000,
        safety_margin=0,
        clock=lambda: clock.now,
        sleep=clock.sleep,
    )
    monkeypatch.setattr("app.llm._get_limiter", lambda: limiter)
    message = (
        "Rate limit reached on output tokens per minute (OTPM): "
        "Limit 1000, Used 100, Requested 600. Please try again in 4.5s."
    )
    chat = SequenceChat([
        ProviderError(429, {"Retry-After": "2"}, message),
        {"answer": "ok"},
    ])
    metrics = {}
    tokens = set_llm_runtime(metrics)
    try:
        result = asyncio.run(structured_call(
            cast(ChatAnthropic, chat), SmallSchema, "system", "prompt"
        ))
    finally:
        reset_llm_runtime(tokens)

    assert result.answer == "ok"
    assert clock.sleeps[0] == pytest.approx(4.5)
    error = metrics["smallschema"]["provider_errors"][0]
    assert error["message"] == message
    assert error["limit"] == 1000
    assert error["used"] == 100
    assert error["requested"] == 600
    assert error["retry_after_seconds"] == 2
    assert error["message_wait_seconds"] == pytest.approx(4.5)
    assert error["wait_applied_seconds"] == pytest.approx(4.5)


def test_429_retry_reduces_the_next_output_budget(monkeypatch):
    monkeypatch.setattr(settings, "LLM_429_MAX_RETRIES", 1)
    monkeypatch.setattr(settings, "LLM_MAX_INPUT_TOKENS_PER_CALL", 1000)
    monkeypatch.setattr(
        "app.llm._get_limiter",
        lambda: TokenBucketLimiter(
            10000,
            output_tokens_per_minute=1000,
            safety_margin=0,
        ),
    )
    chat = SequenceChat([
        ProviderError(
            429,
            message=(
                "Output tokens per minute (OTPM): Limit 1000, "
                "Requested 1165."
            ),
        ),
        {"answer": "ok"},
    ])

    asyncio.run(structured_call(
        cast(ChatAnthropic, chat), SmallSchema, "system", "prompt"
    ))

    budgets = [item["max_tokens"] for item in chat.bindings]
    assert budgets[1] < budgets[0]


def test_structured_calls_are_serialized_by_configured_semaphore(monkeypatch):
    class SlowRunnable:
        def __init__(self, active_state):
            self.active_state = active_state

        async def ainvoke(self, _messages):
            self.active_state["active"] += 1
            self.active_state["maximum"] = max(
                self.active_state["maximum"],
                self.active_state["active"],
            )
            await asyncio.sleep(0.01)
            self.active_state["active"] -= 1
            return {"answer": "ok"}

    class SlowChat:
        def __init__(self, active_state):
            self.runnable = SlowRunnable(active_state)

        def with_structured_output(self, _schema, **_kwargs):
            return self.runnable

    monkeypatch.setattr(settings, "LLM_MAX_CONCURRENCY", 1)
    monkeypatch.setattr(
        "app.llm._get_limiter",
        lambda: TokenBucketLimiter(
            100000,
            output_tokens_per_minute=10000,
            safety_margin=0,
        ),
    )
    active_state = {"active": 0, "maximum": 0}
    chat = SlowChat(active_state)

    async def run_both():
        return await asyncio.gather(
            structured_call(cast(ChatAnthropic, chat), SmallSchema, "sys", "one"),
            structured_call(cast(ChatAnthropic, chat), SmallSchema, "sys", "two"),
        )

    assert [item.answer for item in asyncio.run(run_both())] == ["ok", "ok"]
    assert active_state["maximum"] == 1


def test_429_retry_count_is_capped_at_four_by_default(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(settings, "LLM_429_MAX_RETRIES", 4)
    monkeypatch.setattr(settings, "LLM_429_TOTAL_WAIT_MAX_SECONDS", 90)
    monkeypatch.setattr("app.llm.asyncio.sleep", clock.sleep)
    monkeypatch.setattr(
        "app.llm._get_limiter",
        lambda: TokenBucketLimiter(10000, safety_margin=0),
    )
    chat = SequenceChat([
        ProviderError(429),
        ProviderError(429),
        ProviderError(429),
        ProviderError(429),
        ProviderError(429),
    ])
    metrics = {}
    tokens = set_llm_runtime(metrics)
    try:
        with pytest.raises(LLMCallError) as caught:
            asyncio.run(structured_call(
                cast(ChatAnthropic, chat), SmallSchema, "system", "prompt"
            ))
    finally:
        reset_llm_runtime(tokens)

    assert caught.value.status_code == 429
    assert len(chat.prompts) == 5
    assert metrics["smallschema"]["retries"] == 4
    assert len(metrics["smallschema"]["provider_errors"]) == 5


def test_http_400_recovers_valid_failed_generation_without_another_call(monkeypatch):
    monkeypatch.setattr(
        "app.llm._get_limiter",
        lambda: TokenBucketLimiter(10000, safety_margin=0),
    )
    chat = SequenceChat([FailedGenerationError('{"answer":"recovered"}')])
    metrics = {}
    context_tokens = set_llm_runtime(metrics)
    try:
        result = asyncio.run(structured_call(
            cast(ChatAnthropic, chat), SmallSchema, "system", "original prompt"
        ))
    finally:
        reset_llm_runtime(context_tokens)

    assert result.answer == "recovered"
    assert len(chat.prompts) == 1
    assert metrics["smallschema"]["recovery_used"] is True
    assert metrics["smallschema"]["http_400_errors"] == 1


def test_http_400_invalid_failed_generation_gets_one_changed_prompt_retry(monkeypatch):
    monkeypatch.setattr(
        "app.llm._get_limiter",
        lambda: TokenBucketLimiter(10000, safety_margin=0),
    )
    chat = SequenceChat([
        FailedGenerationError('{"wrong":"shape"}'),
        {"answer": "repaired"},
    ])

    result = asyncio.run(structured_call(
        cast(ChatAnthropic, chat), SmallSchema, "system", "original prompt"
    ))

    assert result.answer == "repaired"
    assert len(chat.prompts) == 2
    assert chat.prompts[0] != chat.prompts[1]


@pytest.mark.parametrize("status_code", [400, 500])
def test_http_errors_without_repairable_generation_are_not_retried(
    monkeypatch,
    status_code,
):
    monkeypatch.setattr(
        "app.llm._get_limiter",
        lambda: TokenBucketLimiter(10000, safety_margin=0),
    )
    chat = SequenceChat([ProviderError(status_code)])

    with pytest.raises(LLMCallError):
        asyncio.run(structured_call(
            cast(ChatAnthropic, chat), SmallSchema, "system", "prompt"
        ))

    assert len(chat.prompts) == 1


def test_provider_token_headers_adjust_limiter_and_preserve_fifteen_percent_margin():
    clock = FakeClock()
    limiter = TokenBucketLimiter(
        7000,
        safety_margin=0.15,
        clock=lambda: clock.now,
        sleep=clock.sleep,
    )

    limiter.update_from_headers({
        "anthropic-ratelimit-tokens-limit": "8000",
        "anthropic-ratelimit-tokens-remaining": "4000",
        "anthropic-ratelimit-tokens-reset": "1m",
    })

    assert limiter.observed_tpm_limit == 8000
    assert limiter.observed_remaining_tokens == 4000
    assert limiter.capacity == pytest.approx(6800)
    assert limiter.tokens == pytest.approx(3400)


@pytest.mark.parametrize(
    ("node", "schema"),
    [
        ("finance", FinanceInputs),
        ("risk", RiskRegister),
    ],
)
def test_output_truncation_retries_once_and_records_both_attempts(
    monkeypatch,
    node,
    schema,
):
    monkeypatch.setattr(
        "app.llm._get_limiter",
        lambda: TokenBucketLimiter(10000, safety_margin=0),
    )
    metrics = {}
    context_tokens = set_llm_runtime(metrics)
    truncated = {
        "parsed": None,
        "raw": TruncatedRawMessage(),
        "parsing_error": ValueError("incomplete JSON"),
    }
    chat = SequenceChat([truncated, truncated])

    try:
        with pytest.raises(LLMCallError) as caught:
            asyncio.run(structured_call(
                cast(ChatAnthropic, chat), schema, "system", "prompt"
            ))
    finally:
        reset_llm_runtime(context_tokens)

    node_reason = node_failure_reason(node, caught.value)
    assert "Output truncated after one shorter-output retry" in node_reason
    assert metrics[node]["output_tokens_used"] == 246
    attempts = metrics[node]["provider_attempts"]
    assert len(attempts) == 2
    assert [attempt["finish_reason"] for attempt in attempts] == [
        "length",
        "length",
    ]
    assert [attempt["output_tokens_used"] for attempt in attempts] == [123, 123]
    assert "Return shorter schema-valid JSON" in chat.prompts[1]
    assert metrics[node]["max_output_tokens"] == getattr(
        settings,
        f"LLM_MAX_OUTPUT_TOKENS_{node.upper()}",
    )


def test_output_truncation_retry_can_succeed(monkeypatch):
    monkeypatch.setattr(
        "app.llm._get_limiter",
        lambda: TokenBucketLimiter(10000, safety_margin=0),
    )
    metrics = {}
    context_tokens = set_llm_runtime(metrics)
    chat = SequenceChat([
        {
            "parsed": None,
            "raw": TruncatedRawMessage(),
            "parsing_error": ValueError("incomplete JSON"),
        },
        {"answer": "recovered"},
    ])
    try:
        result = asyncio.run(structured_call(
            cast(ChatAnthropic, chat), SmallSchema, "system", "prompt"
        ))
    finally:
        reset_llm_runtime(context_tokens)

    assert result.answer == "recovered"
    attempts = metrics["smallschema"]["provider_attempts"]
    assert len(attempts) == 2
    assert attempts[0]["finish_reason"] == "length"
    assert attempts[1]["finish_reason"] is None
    assert metrics["smallschema"]["repair_retry_used"] is True


def test_invalid_finance_price_triggers_one_repair(monkeypatch):
    monkeypatch.setattr(
        "app.llm._get_limiter",
        lambda: TokenBucketLimiter(10000, safety_margin=0),
    )

    def finance_claim(value: float) -> dict[str, object]:
        return {
            "value": value,
            "tag": "assumption",
            "basis": "A reasoned illustrative starting assumption.",
        }

    zero_response = {
        "price": finance_claim(0),
        "expected_customers": finance_claim(0),
        "cac": finance_claim(150),
        "monthly_churn": finance_claim(0.04),
        "gross_margin": finance_claim(0.7),
        "fixed_monthly_costs": finance_claim(2000),
        "build_months": finance_claim(4),
        "funds_available": finance_claim(10000),
        "currency": "INR",
    }
    valid_response = FinanceInputs(
        price=NumericClaim(value=49, tag="assumption", basis="Product hypothesis."),
        expected_customers=NumericClaim(
            value=20, tag="assumption", basis="Pilot capacity assumption."
        ),
        cac=NumericClaim(value=150, tag="assumption", basis="Channel test estimate."),
        monthly_churn=NumericClaim(
            value=0.04, tag="assumption", basis="Conservative monthly churn."
        ),
        gross_margin=NumericClaim(
            value=0.7, tag="assumption", basis="Software margin assumption."
        ),
        fixed_monthly_costs=NumericClaim(
            value=2000, tag="assumption", basis="Lean monthly operating budget."
        ),
        build_months=NumericClaim(
            value=4, tag="assumption", basis="MVP delivery estimate."
        ),
        funds_available=NumericClaim(
            value=10000, tag="assumption", basis="Available founder runway."
        ),
        currency="INR",
    )
    chat = SequenceChat([zero_response, valid_response])
    metrics = {}
    context_tokens = set_llm_runtime(metrics)
    try:
        result = asyncio.run(structured_call(
            cast(ChatAnthropic, chat), FinanceInputs, "system", "finance prompt"
        ))
    finally:
        reset_llm_runtime(context_tokens)

    assert result.expected_customers.value == 20
    assert len(chat.prompts) == 2
    assert "price must be greater than zero" in chat.prompts[1]
    assert metrics["finance"]["repair_retry_used"] is True


def test_phase1_default_budgets_match_gateway_capacity():
    defaults = Settings(_env_file=None)
    assert defaults.LLM_MAX_OUTPUT_TOKENS_PITCH == 8000
    assert defaults.LLM_MAX_OUTPUT_TOKENS_REPORT == 12_000
    assert defaults.LLM_MAX_OUTPUT_TOKENS_MARKET == 3500
    assert defaults.LLM_MAX_OUTPUT_TOKENS_COST_RESEARCH == 6000
    assert defaults.LLM_MAX_OUTPUT_TOKENS_COMPETITORS == 5000
    assert defaults.LLM_MAX_OUTPUT_TOKENS_FINANCE == 2500
    assert defaults.LLM_MAX_OUTPUT_TOKENS_RISK == 8000
    assert defaults.LLM_MAX_OUTPUT_TOKENS_PRODUCT_PART == 2500
    assert defaults.LLM_MAX_INPUT_TOKENS_PER_CALL == 12_000
    assert defaults.LLM_MAX_INPUT_TOKENS_PITCH == 20_000
    assert defaults.LLM_MAX_INPUT_TOKENS_REPORT == 20_000
    assert defaults.LLM_TPM_LIMIT >= 100_000
    assert defaults.LLM_OTPM_LIMIT >= 25_000
    assert defaults.LLM_EVIDENCE_TOP_N >= 20
    assert defaults.LLM_EVIDENCE_SNIPPET_CHARS >= 1000
    assert defaults.LLM_UPSTREAM_STRING_CHARS >= 800
    assert defaults.JINA_READER_PROMPT_CHARS >= 3000


def test_anthropic_max_tokens_stop_reason_is_logged_as_truncation(
    monkeypatch,
    caplog,
):
    class AnthropicTruncatedMessage:
        content = '{"partial":'
        response_metadata = {"stop_reason": "max_tokens"}
        usage_metadata = {"output_tokens": 4000}

    monkeypatch.setattr(
        "app.llm._get_limiter",
        lambda: TokenBucketLimiter(100_000, output_tokens_per_minute=25_000, safety_margin=0),
    )
    chat = SequenceChat([
        {
            "parsed": None,
            "raw": AnthropicTruncatedMessage(),
            "parsing_error": ValueError("incomplete JSON"),
        },
        {"answer": "ok"},
    ])
    metrics = {}
    tokens = set_llm_runtime(metrics)
    try:
        with caplog.at_level("WARNING", logger="app.llm"):
            result = asyncio.run(structured_call(
                cast(ChatAnthropic, chat), SmallSchema, "system", "prompt"
            ))
    finally:
        reset_llm_runtime(tokens)

    assert result.answer == "ok"
    assert metrics["smallschema"]["truncated"] is True
    assert any(
        "LLM output truncated" in rec.message and "max_tokens" in rec.message
        for rec in caplog.records
    )


def test_validation_repair_and_prompt_trim_log_warnings(monkeypatch, caplog):
    monkeypatch.setattr(settings, "LLM_MAX_INPUT_TOKENS_PER_CALL", 200)
    monkeypatch.setattr(
        "app.llm._get_limiter",
        lambda: TokenBucketLimiter(100_000, output_tokens_per_minute=25_000, safety_margin=0),
    )
    user = prompt_user_text(
        "Analyze restaurant software.",
        upstream={"idea": "restaurant operations"},
        evidence=_evidence(8),
        keywords=["restaurant software"],
    )
    chat = SequenceChat([{"wrong": "shape"}, {"answer": "fixed"}])
    with caplog.at_level("WARNING", logger="app.llm"):
        result = asyncio.run(structured_call(
            cast(ChatAnthropic, chat), SmallSchema, "system", user
        ))

    assert result.answer == "fixed"
    assert any("LLM prompt trimmed" in rec.message for rec in caplog.records)
    assert any(
        "LLM structured validation failed" in rec.message
        and "action=repair_retry" in rec.message
        for rec in caplog.records
    )
