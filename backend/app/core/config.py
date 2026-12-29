# app/core/config.py
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=True,
        extra="ignore",
    )

    """Load application configuration from environment variables."""

    # App
    APP_NAME: str = "AI Startup OS"
    DEBUG: bool = False
    API_VERSION: str = "v1"

    # Database
    DATABASE_URL: str = "postgresql+asyncpg://user:password@localhost/ai_startup_os"
    DATABASE_SYNC_URL: str = "postgresql+psycopg2://aiuser:aipass123@localhost:5432/ai_startup_os"

    # LLM providers
    ANTHROPIC_API_KEY: Optional[str] = None
    ANTHROPIC_AUTH_TOKEN: Optional[str] = None
    ANTHROPIC_BASE_URL: Optional[str] = None
    ANTHROPIC_MODEL: str = "claude-sonnet-4-6"
    ANTHROPIC_TEMPERATURE: Optional[float] = Field(default=None, ge=0, le=1)
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_FLASH_LITE_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_HYDROGEN_MODEL: str = "gemini-4-hydrogen"

    # Application-side prompt and pacing budgets; set them to fit provider quotas.
    LLM_TPM_LIMIT: int = Field(default=100_000, ge=1)
    LLM_OTPM_LIMIT: int = Field(default=25_000, ge=1)
    LLM_MAX_CONCURRENCY: int = Field(default=1, ge=1)
    LLM_MAX_INPUT_TOKENS_PER_CALL: int = Field(default=12_000, ge=1)
    LLM_MAX_INPUT_TOKENS_PITCH: int = Field(default=20_000, ge=1)
    LLM_MAX_INPUT_TOKENS_REPORT: int = Field(default=20_000, ge=1)
    LLM_RATE_LIMIT_SAFETY_MARGIN: float = Field(default=0.15, ge=0, lt=1)
    LLM_RETRY_AFTER_MAX_SECONDS: float = Field(default=60, ge=0)
    LLM_429_TOTAL_WAIT_MAX_SECONDS: float = Field(default=90, ge=0)
    LLM_429_RETRY_BASE_SECONDS: float = Field(default=0.5, ge=0)
    LLM_429_MAX_RETRIES: int = Field(default=4, ge=0)
    LLM_413_RETRY_BUDGET_RATIO: float = Field(default=0.5, gt=0, lt=1)
    LLM_REPAIR_DETAIL_CHARS: int = Field(default=600, ge=1)
    LLM_EVIDENCE_TOP_N: int = Field(default=20, ge=1)
    LLM_EVIDENCE_SNIPPET_CHARS: int = Field(default=1000, ge=1)
    LLM_EVIDENCE_QUERY_CHARS: int = Field(default=300, ge=1)
    JINA_READER_PROMPT_CHARS: int = Field(default=3000, ge=1)
    LLM_UPSTREAM_STRING_CHARS: int = Field(default=800, ge=1)
    LLM_UPSTREAM_LIST_ITEMS: int = Field(default=20, ge=1)
    LLM_UPSTREAM_TRIM_STEPS: int = Field(default=5, ge=1)
    LLM_MAX_OUTPUT_TOKENS_PLANNER: int = Field(default=2000, ge=1)
    LLM_MAX_OUTPUT_TOKENS_MARKET: int = Field(default=3500, ge=1)
    LLM_MAX_OUTPUT_TOKENS_COST_RESEARCH: int = Field(default=6000, ge=1)
    LLM_MAX_OUTPUT_TOKENS_COMPETITORS: int = Field(default=5000, ge=1)
    LLM_MAX_OUTPUT_TOKENS_PRODUCT: int = Field(default=2500, ge=1)
    LLM_MAX_OUTPUT_TOKENS_PRODUCT_PART: int = Field(default=2500, ge=1)
    LLM_MAX_OUTPUT_TOKENS_FINANCE: int = Field(default=2500, ge=1)
    LLM_MAX_OUTPUT_TOKENS_RISK: int = Field(default=8000, ge=1)
    LLM_MAX_OUTPUT_TOKENS_PITCH: int = Field(default=8000, ge=1)
    LLM_MAX_OUTPUT_TOKENS_REPORT: int = Field(default=12_000, ge=1)
    COMPETITOR_SEARCH_CALL_LIMIT: int = Field(default=12, ge=5)
    COMPETITOR_READ_URL_LIMIT: int = Field(default=10, ge=1)
    COMPETITOR_ROUND2_READ_URL_LIMIT: int = Field(default=5, ge=1)
    COMPETITOR_DIRECT_TARGET: int = Field(default=5, ge=1)
    COMPETITOR_MAX_DIRECT: int = Field(default=8, ge=1)
    COMPETITOR_MAX_OTHER: int = Field(default=4, ge=0)
    COMPETITOR_RELEVANCE_MIN_SHARED_TERMS: int = Field(default=2, ge=1)
    MARKET_SIZE_CEILING_INR_PER_YEAR: float = Field(
        default=10_000_000_000_000,
        gt=0,
    )

    # Search
    TAVILY_API_KEY: Optional[str] = None

    # Phase 4 run persistence and request limits
    RUNS_DB_PATH: str = "runs.sqlite3"
    MAX_CONCURRENT_RUNS: int = Field(default=2, ge=1)

    # Free APIs
    PRODUCTHUNT_TOKEN: Optional[str] = None

    # Redis (for caching - optional, falls back to in-memory)
    REDIS_URL: Optional[str] = "redis://localhost:6379"

    @property
    def anthropic_credential(self) -> Optional[str]:
        for credential in (self.ANTHROPIC_AUTH_TOKEN, self.ANTHROPIC_API_KEY):
            if credential and credential.strip():
                return credential.strip()
        return None

    @property
    def gemini_credential(self) -> Optional[str]:
        return self.GEMINI_API_KEY.strip() if self.GEMINI_API_KEY else None

    @property
    def llm_configured(self) -> bool:
        return bool(self.anthropic_credential or self.gemini_credential)


# Singleton pattern - import this everywhere
settings = Settings()
