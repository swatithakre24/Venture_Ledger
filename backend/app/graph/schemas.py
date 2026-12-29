import ast
import json
import logging
from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from app.core_logic.state import (
    Evidence,
    FinanceInputs,
    FounderIntake,
    Issue,
    NodeStatus,
    NumericClaim,
    RevenueModel,
    RestaurantFinanceInputs,
    Scorecard,
    UnitEconomicsFinanceInputs,
    VentureType,
)

logger = logging.getLogger(__name__)


class Assumption(BaseModel):
    id: str
    text: str


class PlanOutput(BaseModel):
    normalized_idea: str
    category: str
    geography: str
    city: str | None = None
    locality: str | None = None
    country: str | None = None
    venture_type: VentureType | None = None
    cost_categories_to_research: list[str] = Field(default_factory=list)
    target_customer: str
    revenue_model: RevenueModel = "other"
    revenue_unit: str = "unit"
    revenue_streams: list[str] = Field(default_factory=list)
    currency: str = Field(
        default="INR",
        min_length=3,
        max_length=3,
        pattern=r"^[A-Z]{3}$",
    )
    assumptions: list[Assumption] = Field(default_factory=list)
    web_queries: list[str] = Field(default_factory=list)
    keyword_queries: list[str] = Field(
        default_factory=list,
        description="Each keyword query must contain one to three words.",
    )
    competitor_queries: list[str] = Field(default_factory=list)

    @field_validator("keyword_queries", mode="before")
    @classmethod
    def compact_keyword_phrases(cls, queries: object) -> object:
        if not isinstance(queries, list):
            return queries
        return [
            " ".join(query.split()[:3]) if isinstance(query, str) else query
            for query in queries
        ]

    @field_validator("keyword_queries")
    @classmethod
    def validate_keyword_phrases(cls, queries: list[str]) -> list[str]:
        if any(not 1 <= len(query.split()) <= 3 for query in queries):
            raise ValueError("keyword queries must contain one to three words")
        return queries


class CitedInsight(BaseModel):
    text: str
    evidence_ids: list[str] = Field(default_factory=list)


BenchmarkLabel = Literal["sourced", "estimate", "founder_input"]
CostFrequency = Literal["one_time", "monthly", "per_unit", "rate"]


class CostBenchmark(BaseModel):
    category: str
    item: str = ""
    frequency: CostFrequency = "monthly"
    unit: str = ""
    low: float = Field(ge=0)
    base: float = Field(ge=0)
    high: float = Field(ge=0)
    currency: str = "INR"
    label: BenchmarkLabel = "estimate"
    basis: str = ""
    evidence_id: str | None = None
    url: str | None = None

    @model_validator(mode="after")
    def require_estimate_basis(self) -> "CostBenchmark":
        if self.label in {"estimate", "founder_input"} and not self.basis.strip():
            raise ValueError(
                f"{self.label} cost benchmark requires a basis."
            )
        return self


class CustomerProfile(BaseModel):
    segment: str = ""
    age_range: str = ""
    income_band: str = ""
    location_radius: str = ""
    buying_frequency: str = ""
    willingness_to_pay: str = ""
    reachable_customers: str = ""
    reachable_method: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    basis: str = ""


class CostResearchOutput(BaseModel):
    benchmarks: list[CostBenchmark] = Field(default_factory=list)
    industry_benchmarks: list[CostBenchmark] = Field(default_factory=list)
    customer_profile: CustomerProfile = Field(default_factory=CustomerProfile)
    estimated_monthly_volume_conservative: float | None = Field(default=None, ge=0)
    estimated_monthly_volume_base: float | None = Field(default=None, ge=0)
    estimated_monthly_volume_optimistic: float | None = Field(default=None, ge=0)
    estimated_monthly_volume_basis: str = ""
    reachable_monthly_demand_conservative: float | None = Field(default=None, ge=0)
    reachable_monthly_demand_base: float | None = Field(default=None, ge=0)
    reachable_monthly_demand_optimistic: float | None = Field(default=None, ge=0)
    monthly_capacity_conservative: float | None = Field(default=None, ge=0)
    monthly_capacity_base: float | None = Field(default=None, ge=0)
    monthly_capacity_optimistic: float | None = Field(default=None, ge=0)
    reachable_monthly_demand_basis: str = ""
    monthly_capacity_basis: str = ""
    notes: str = ""

    @model_validator(mode="before")
    @classmethod
    def normalize_cost_research_output(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        unbased_estimates = 0
        for field_name in ("benchmarks", "industry_benchmarks"):
            entries = normalized.get(field_name)
            if not isinstance(entries, list):
                continue
            kept_entries = []
            for entry in entries:
                if not isinstance(entry, dict):
                    kept_entries.append(entry)
                    continue
                label = entry.get("label", "estimate")
                if (
                    label == "estimate"
                    and not str(entry.get("basis") or "").strip()
                ):
                    normalized_entry = dict(entry)
                    category = str(
                        normalized_entry.get("item")
                        or normalized_entry.get("category")
                        or "cost"
                    ).strip()
                    normalized_entry["basis"] = (
                        f"Unverified planning assumption for {category}: the "
                        "model supplied a range without a source or calculation "
                        "details. Use only as an initial allowance and confirm "
                        "with local quotes."
                    )
                    kept_entries.append(normalized_entry)
                    unbased_estimates += 1
                    continue
                if (
                    label == "founder_input"
                    and not str(entry.get("basis") or "").strip()
                ):
                    unbased_estimates += 1
                    continue
                kept_entries.append(entry)
            normalized[field_name] = kept_entries
        if unbased_estimates:
            logger.warning(
                "Normalized %d cost research benchmark(s) with no basis; "
                "unsupported founder inputs were omitted.",
                unbased_estimates,
            )
            note = (
                f"{unbased_estimates} cost benchmark(s) had no basis; estimates "
                "were marked unverified and founder inputs were omitted."
            )
            existing_notes = str(normalized.get("notes") or "").strip()
            normalized["notes"] = (
                f"{existing_notes} {note}".strip()
            )
        if "estimated_monthly_volume_conservative" not in normalized:
            normalized["estimated_monthly_volume_conservative"] = normalized.get(
                "estimated_monthly_volume_low",
            )
        if "estimated_monthly_volume_optimistic" not in normalized:
            normalized["estimated_monthly_volume_optimistic"] = normalized.get(
                "estimated_monthly_volume_high",
            )
        customer_profile = normalized.get("customer_profile")
        if isinstance(customer_profile, str):
            try:
                parsed = json.loads(customer_profile)
            except json.JSONDecodeError:
                try:
                    parsed = ast.literal_eval(customer_profile)
                except (ValueError, SyntaxError) as exc:
                    raise ValueError(
                        "customer_profile string must contain a mapping."
                    ) from exc
            if not isinstance(parsed, dict):
                raise ValueError("customer_profile string must contain a mapping.")
            normalized["customer_profile"] = parsed
        return normalized


class MarketFindings(BaseModel):
    summary: str = Field(
        default="",
        description="A plain-text summary string; do not return a list of strings.",
    )
    summary_evidence_ids: list[str] = Field(default_factory=list)
    demand_signals: list[CitedInsight] = Field(default_factory=list)
    pain_points: list[CitedInsight] = Field(default_factory=list)
    market_size_estimate: NumericClaim | None = None
    market_size_methodology: str | None = None
    trend_direction: Literal["rising", "flat", "falling"] | None = None
    relative_index: int | None = None

    @field_validator("summary", mode="before")
    @classmethod
    def join_summary_bullets(cls, summary: object) -> object:
        if isinstance(summary, list) and all(
            isinstance(item, str) for item in summary
        ):
            return "\n".join(item.strip() for item in summary if item.strip())
        return summary


CompetitorType = Literal["direct", "substitute", "adjacent"]


class Competitor(BaseModel):
    name: str
    competitor_type: CompetitorType = "direct"
    url: str | None = None
    location: str | None = None
    region_note: str | None = None
    support_class: Literal[
        "official_or_product_page",
        "third_party_list",
        "article",
        "other",
    ] = "other"
    supporting_url: str | None = None
    price_range: str | None = None
    pricing_text: str | None = None
    positioning: str | None = None
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    gap: str = ""
    is_relevant: bool = True
    relevance_reason: str = ""
    evidence_ids: list[str] = Field(default_factory=list)


class CompetitorsOutput(BaseModel):
    competitors: list[Competitor] = Field(default_factory=list)
    winning_comparison: str = ""
    where_to_win: list[str] = Field(default_factory=list)
    searched_queries: list[str] = Field(default_factory=list)
    search_summary: str = ""


class ProductPrice(BaseModel):
    amount: NumericClaim
    currency: str = Field(min_length=3, max_length=3, pattern=r"^[A-Z]{3}$")
    period: Literal["monthly", "per_unit", "one_time"] = "monthly"
    unit: str = "unspecified"
    source_period: Literal["monthly", "annual", "one_time", "unknown"] = "unknown"
    reference_note: str | None = None

    @model_validator(mode="before")
    @classmethod
    def normalize_product_price_claim(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        period = normalized.get("period")
        if isinstance(period, str):
            normalized_period = period.strip().casefold()
            if normalized_period in {"monthly", "per month", "a month"}:
                normalized["period"] = "monthly"
            elif normalized_period.startswith("per "):
                normalized["period"] = "per_unit"
                if not normalized.get("unit") or normalized["unit"] == "unspecified":
                    normalized["unit"] = period.strip()
            elif normalized_period in {"one-time", "one time", "one-off", "one off"}:
                normalized["period"] = "one_time"

        amount = normalized.get("amount")
        if (
            isinstance(amount, dict)
            and amount.get("tag") == "evidence"
            and not amount.get("evidence_id")
        ):
            normalized_amount = dict(amount)
            normalized_amount["tag"] = "assumption"
            normalized_amount["evidence_id"] = None
            existing_basis = str(normalized_amount.get("basis") or "").strip()
            caveat = (
                "No evidence ID was supplied; treat as an unverified "
                "planning assumption."
            )
            normalized_amount["basis"] = (
                f"{existing_basis} {caveat}".strip()
            )
            normalized["amount"] = normalized_amount
            logger.warning(
                "Product price marked as an assumption because its evidence "
                "claim had no evidence ID."
            )
        return normalized

    @field_validator("amount")
    @classmethod
    def require_nonnegative_amount(cls, amount: NumericClaim) -> NumericClaim:
        if amount.value < 0:
            raise ValueError("product price cannot be negative")
        return amount


class MVPFeatures(BaseModel):
    must_have: list[str] = Field(default_factory=list)
    later: list[str] = Field(default_factory=list)


class RoadmapPhase(BaseModel):
    name: str
    outcome: str
    months: NumericClaim

    @model_validator(mode="before")
    @classmethod
    def default_missing_duration_provenance(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        months = normalized.get("months")
        if isinstance(months, dict) and "tag" not in months:
            normalized_months = dict(months)
            normalized_months.update({
                "tag": "assumption",
                "unit": normalized_months.get("unit") or "months",
                "basis": (
                    "Model-proposed roadmap duration with no source tag; "
                    "confirm with the delivery team."
                ),
            })
            normalized["months"] = normalized_months
            logger.warning(
                "Roadmap duration marked as an assumption because its source "
                "tag was missing."
            )
        return normalized


class TechStackItem(BaseModel):
    name: str
    reason: str


class MarketingChannel(BaseModel):
    name: str
    target_segment: str
    activity: str
    success_measure: str


MarketingPeriod = Literal["days_1_30", "days_31_60", "days_61_90"]


class MarketingLaunchPhase(BaseModel):
    period: MarketingPeriod
    objective: str
    activities: list[str] = Field(default_factory=list)


class MarketingBudget(BaseModel):
    amount: float | None = Field(default=None, ge=0)
    currency: str | None = None
    label: Literal[
        "founder_input",
        "sourced",
        "estimate",
        "calculated",
        "not_estimated",
    ] = "not_estimated"
    basis: str = ""
    formula: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    source_urls: list[str] = Field(default_factory=list)


class MarketingStrategy(BaseModel):
    target_segments: list[str] = Field(default_factory=list)
    positioning: str = ""
    channels: list[MarketingChannel] = Field(default_factory=list)
    launch_plan_90_days: list[MarketingLaunchPhase] = Field(default_factory=list)
    monthly_budget: MarketingBudget = Field(default_factory=MarketingBudget)
    expected_acquisition_cost: NumericClaim | None = None
    expected_acquisition_cost_basis: str = ""
    retention_plan: list[str] = Field(default_factory=list)
    kpis: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)


class CompetitorGap(BaseModel):
    competitor_name: str
    gap: str
    evidence_ids: list[str] = Field(default_factory=list)


class ProductPlan(BaseModel):
    positioning: str
    ideal_customer: str
    pricing_hypothesis: ProductPrice
    mvp_features: MVPFeatures
    roadmap: list[RoadmapPhase] = Field(default_factory=list)
    build_months: NumericClaim
    tech_stack: list[TechStackItem] = Field(default_factory=list)
    competitor_gaps: list[CompetitorGap] = Field(default_factory=list)
    marketing_strategy: MarketingStrategy = Field(default_factory=MarketingStrategy)

    @field_validator("build_months")
    @classmethod
    def require_nonnegative_build_months(
        cls, build_months: NumericClaim
    ) -> NumericClaim:
        if build_months.value < 0:
            raise ValueError("build months cannot be negative")
        return build_months


class ProductCoreOutput(BaseModel):
    positioning: str
    ideal_customer: str
    pricing_hypothesis: ProductPrice
    mvp_features: MVPFeatures
    build_months: NumericClaim
    marketing_strategy: MarketingStrategy = Field(default_factory=MarketingStrategy)


class ProductRoadmapOutput(BaseModel):
    roadmap: list[RoadmapPhase] = Field(default_factory=list)


class ProductTechStackOutput(BaseModel):
    tech_stack: list[TechStackItem] = Field(default_factory=list)


RiskCategory = Literal[
    "location",
    "market",
    "competition",
    "regulatory",
    "technical",
    "financial",
    "operational",
    "customer",
]


class Risk(BaseModel):
    description: str
    category: RiskCategory
    likelihood: int = Field(ge=1, le=5)
    impact: int = Field(ge=1, le=5)
    mitigation: str
    local_reason: str = ""
    early_warning_sign: str = ""
    mitigation_cost: CostBenchmark | None = None
    mitigation_cost_note: str = "Not estimated; validate with a local quote."
    rating_basis: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    assumption: bool

    @field_validator("category", mode="before")
    @classmethod
    def normalize_risk_category_synonyms(cls, category: object) -> object:
        if not isinstance(category, str):
            return category
        normalized = category.strip().casefold()
        if normalized == "demand":
            logger.warning(
                "Risk category synonym normalized from demand to market."
            )
            return "market"
        return category


class RiskRegister(BaseModel):
    risks: list[Risk] = Field(default_factory=list)
    regulatory_flag: bool
    regulatory_notes: str = ""


class RiskExposure(BaseModel):
    description: str
    category: RiskCategory
    likelihood: int
    impact: int
    exposure: int


class PitchSummary(BaseModel):
    one_liner: str
    problem: str
    solution: str
    why_now: str
    market: str
    traction_plan: str
    ask_note: str


class ReportStatement(BaseModel):
    text: str
    evidence_ids: list[str] = Field(default_factory=list)
    basis: str | None = None


class ReportSection(BaseModel):
    user_inputs: list[ReportStatement] = Field(default_factory=list)
    verified_evidence: list[ReportStatement] = Field(default_factory=list)
    estimates: list[ReportStatement] = Field(default_factory=list)
    assumptions: list[ReportStatement] = Field(default_factory=list)
    recommendations: list[ReportStatement] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)


class InvestorPitch(BaseModel):
    readiness: Literal["incomplete", "draft_for_review"] = "incomplete"
    before_you_present: list[str] = Field(default_factory=list)
    withheld_claims: list[dict[str, str]] = Field(default_factory=list)
    venture_overview: ReportSection = Field(default_factory=ReportSection)
    problem_and_customers: ReportSection = Field(default_factory=ReportSection)
    solution_and_value: ReportSection = Field(default_factory=ReportSection)
    product_or_service: ReportSection = Field(default_factory=ReportSection)
    market_opportunity: ReportSection = Field(default_factory=ReportSection)
    business_model: ReportSection = Field(default_factory=ReportSection)
    competition_and_differentiation: ReportSection = Field(default_factory=ReportSection)
    go_to_market: ReportSection = Field(default_factory=ReportSection)
    traction_and_validation: ReportSection = Field(default_factory=ReportSection)
    financials_and_assumptions: ReportSection = Field(default_factory=ReportSection)
    funding_requirement_and_use: ReportSection = Field(default_factory=ReportSection)
    funding_milestones: ReportSection = Field(default_factory=ReportSection)
    team_and_capability: ReportSection = Field(default_factory=ReportSection)
    risks: ReportSection = Field(default_factory=ReportSection)
    investment_proposition: ReportSection = Field(default_factory=ReportSection)
    closing_statement: ReportSection = Field(default_factory=ReportSection)

    @model_validator(mode="before")
    @classmethod
    def consolidate_open_questions(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        checklist = normalized.get("before_you_present", [])
        questions = list(checklist) if isinstance(checklist, list) else []
        section_names = (
            "venture_overview",
            "problem_and_customers",
            "solution_and_value",
            "product_or_service",
            "market_opportunity",
            "business_model",
            "competition_and_differentiation",
            "go_to_market",
            "traction_and_validation",
            "financials_and_assumptions",
            "funding_requirement_and_use",
            "funding_milestones",
            "team_and_capability",
            "risks",
            "investment_proposition",
            "closing_statement",
        )
        for name in section_names:
            section = normalized.get(name)
            if isinstance(section, ReportSection):
                section_data = section.model_dump()
            elif isinstance(section, dict):
                section_data = dict(section)
            else:
                continue
            section_questions = section_data.get("open_questions", [])
            if isinstance(section_questions, list):
                questions.extend(section_questions)
                section_data["open_questions"] = []
                normalized[name] = section_data
        normalized["before_you_present"] = list(dict.fromkeys(
            question.strip()
            for question in questions
            if isinstance(question, str) and question.strip()
        ))
        return normalized


class ScenarioRange(BaseModel):
    conservative: float | None = None
    base: float | None = None
    optimistic: float | None = None

    @model_validator(mode="before")
    @classmethod
    def normalize_legacy_scenario_names(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        if "conservative" not in normalized and "low" in normalized:
            normalized["conservative"] = normalized["low"]
        if "optimistic" not in normalized and "high" in normalized:
            normalized["optimistic"] = normalized["high"]
        normalized.pop("low", None)
        normalized.pop("high", None)
        return normalized


class ReportDecisionSummary(BaseModel):
    verdict: str = "Validate first"
    data_confidence: float | None = Field(default=None, ge=0, le=1)
    currency: str = "INR"
    unit: str = "unit"
    investment_required: ScenarioRange = Field(default_factory=ScenarioRange)
    break_even_monthly_units: ScenarioRange = Field(default_factory=ScenarioRange)
    break_even_units_per_day: ScenarioRange = Field(default_factory=ScenarioRange)
    payback_months: ScenarioRange = Field(default_factory=ScenarioRange)
    payback_method: str = "24-month ramped cash-flow recovery"
    payback_explanations: dict[str, str] = Field(default_factory=dict)
    top_risks: list[str] = Field(default_factory=list)
    next_actions: list[str] = Field(default_factory=list)


class StartupFeasibilityReport(BaseModel):
    decision_summary: ReportDecisionSummary = Field(
        default_factory=ReportDecisionSummary,
    )
    withheld_claims: list[dict[str, str]] = Field(default_factory=list)
    executive_summary: ReportSection = Field(default_factory=ReportSection)
    problem_validation: ReportSection = Field(default_factory=ReportSection)
    customer_analysis: ReportSection = Field(default_factory=ReportSection)
    operational_requirements: ReportSection = Field(default_factory=ReportSection)
    market_opportunity: ReportSection = Field(default_factory=ReportSection)
    competitor_intelligence: ReportSection = Field(default_factory=ReportSection)
    differentiation: ReportSection = Field(default_factory=ReportSection)
    business_model: ReportSection = Field(default_factory=ReportSection)
    financial_feasibility: ReportSection = Field(default_factory=ReportSection)
    go_to_market: ReportSection = Field(default_factory=ReportSection)
    mvp_roadmap: ReportSection = Field(default_factory=ReportSection)
    risks: ReportSection = Field(default_factory=ReportSection)
    validation_experiments: ReportSection = Field(default_factory=ReportSection)
    prioritized_next_steps: ReportSection = Field(default_factory=ReportSection)
    final_recommendation: ReportSection = Field(default_factory=ReportSection)
    validation_required: bool = False
    validation_items: list[str] = Field(default_factory=list)


ReportStatementKind = Literal[
    "user_inputs",
    "verified_evidence",
    "estimates",
    "assumptions",
    "recommendations",
]


class DraftReportStatement(BaseModel):
    kind: ReportStatementKind
    text: str
    evidence_ids: list[str] = Field(default_factory=list)
    basis: str | None = None


class DraftReportSection(BaseModel):
    statements: list[DraftReportStatement] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def isolate_invalid_statements(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        raw_statements = value.get("statements")
        if not isinstance(raw_statements, list):
            return value
        raw_questions = value.get("open_questions", [])
        if not isinstance(raw_questions, list):
            return value

        section_name = value.get("section", cls.__name__)
        statements: list[object] = []
        open_questions = list(raw_questions)
        for statement in raw_statements:
            if (
                isinstance(statement, dict)
                and statement.get("kind") == "open_questions"
            ):
                question = statement.get("text")
                if isinstance(question, str) and question.strip():
                    open_questions.append(question)
                else:
                    logger.warning(
                        "Dropped malformed draft statement section=%s "
                        "reason=open_question_text_missing text=%r",
                        section_name,
                        str(question or "")[:500],
                    )
                continue

            try:
                DraftReportStatement.model_validate(statement)
            except ValidationError as exc:
                reasons = "; ".join(
                    f"{'.'.join(str(part) for part in error['loc'])}: "
                    f"{error['type']}"
                    for error in exc.errors()
                )
                text = (
                    statement.get("text", "")
                    if isinstance(statement, dict)
                    else ""
                )
                logger.warning(
                    "Dropped malformed draft statement section=%s "
                    "reason=%s text=%r",
                    section_name,
                    reasons,
                    str(text)[:500],
                )
                continue
            statements.append(statement)

        normalized = dict(value)
        normalized["statements"] = statements
        normalized["open_questions"] = open_questions
        return normalized


class InvestorPitchSectionDraft(DraftReportSection):
    section: Literal[
        "venture_overview",
        "problem_and_customers",
        "solution_and_value",
        "product_or_service",
        "market_opportunity",
        "business_model",
        "competition_and_differentiation",
        "go_to_market",
        "traction_and_validation",
        "financials_and_assumptions",
        "funding_requirement_and_use",
        "funding_milestones",
        "team_and_capability",
        "risks",
        "investment_proposition",
        "closing_statement",
    ]


def _normalize_draft_section_list(value: object) -> object:
    if not isinstance(value, dict) or not isinstance(value.get("sections"), str):
        return value
    sections: object = value["sections"]
    for _ in range(8):
        if not isinstance(sections, str):
            break
        try:
            sections = json.loads(sections)
        except json.JSONDecodeError:
            return value
    if not isinstance(sections, list):
        return value
    normalized = dict(value)
    normalized["sections"] = sections
    return normalized


class InvestorPitchDraft(BaseModel):
    sections: list[InvestorPitchSectionDraft] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def normalize_string_sections(cls, value: object) -> object:
        return _normalize_draft_section_list(value)


class FeasibilitySectionDraft(DraftReportSection):
    section: Literal[
        "executive_summary",
        "problem_validation",
        "customer_analysis",
        "operational_requirements",
        "market_opportunity",
        "competitor_intelligence",
        "differentiation",
        "business_model",
        "financial_feasibility",
        "go_to_market",
        "mvp_roadmap",
        "risks",
        "validation_experiments",
        "prioritized_next_steps",
        "final_recommendation",
    ]


class FeasibilityReportDraft(BaseModel):
    sections: list[FeasibilitySectionDraft] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def normalize_string_sections(cls, value: object) -> object:
        return _normalize_draft_section_list(value)


class Report(BaseModel):
    intake: FounderIntake | None = None
    plan: PlanOutput | None = None
    market: MarketFindings | None = None
    competitors: list[Competitor] = Field(default_factory=list)
    competitor_comparison: str = ""
    competitor_where_to_win: list[str] = Field(default_factory=list)
    competitor_search_summary: str = ""
    competitor_searched_queries: list[str] = Field(default_factory=list)
    product: ProductPlan | None = None
    risk_register: RiskRegister | None = None
    risk_exposure: list[RiskExposure] | None = None
    finance_inputs: (
        FinanceInputs
        | UnitEconomicsFinanceInputs
        | RestaurantFinanceInputs
        | None
    ) = None
    finance_placeholders: dict[str, NumericClaim] = Field(default_factory=dict)
    finance_placeholder_fields: list[str] = Field(default_factory=list)
    finance_model: dict[str, object] = Field(default_factory=dict)
    cost_benchmarks: list[CostBenchmark] = Field(default_factory=list)
    customer_profile: CustomerProfile | None = None
    owner_decision: dict[str, object] = Field(default_factory=dict)
    scorecard: Scorecard | None = None
    pitch: PitchSummary | None = None
    investor_pitch: InvestorPitch | None = None
    feasibility_report: StartupFeasibilityReport | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    node_status: dict[str, NodeStatus] = Field(default_factory=dict)
    node_reasons: dict[str, str] = Field(default_factory=dict)
    known_limitations: list[str] = Field(default_factory=list)
    pipeline_warnings: list[str] = Field(default_factory=list)
    issue_history: list[Issue] = Field(default_factory=list)
    llm_metrics: dict[str, dict[str, object]] = Field(default_factory=dict)
    node_durations_seconds: dict[str, float] = Field(default_factory=dict)
    total_duration_seconds: float | None = None

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_finance_placeholders(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value

        migrated = dict(value)
        raw_finance = migrated.get("finance_inputs")
        finance_values = (
            raw_finance.model_dump()
            if isinstance(
                raw_finance,
                (FinanceInputs, UnitEconomicsFinanceInputs, RestaurantFinanceInputs),
            )
            else raw_finance
        )
        legacy_names = migrated.get("finance_placeholders")
        if finance_values is not None:
            try:
                TypeAdapter(
                    FinanceInputs
                    | UnitEconomicsFinanceInputs
                    | RestaurantFinanceInputs,
                ).validate_python(finance_values)
            except ValidationError:
                if not isinstance(finance_values, dict):
                    raise
                field_names = (
                    "price",
                    "expected_customers",
                    "cac",
                    "monthly_churn",
                    "gross_margin",
                    "fixed_monthly_costs",
                    "build_months",
                    "funds_available",
                )
                if not all(name in finance_values for name in field_names):
                    raise
                if not isinstance(legacy_names, list) or not any(
                    isinstance(name, str) and name in field_names
                    for name in legacy_names
                ):
                    raise
                placeholders = {
                    name: NumericClaim.model_validate(finance_values[name])
                    for name in field_names
                }
                migrated["finance_inputs"] = None
                migrated["finance_placeholders"] = placeholders
                migrated["finance_placeholder_fields"] = [
                    name
                    for name in legacy_names
                    if isinstance(name, str) and name in field_names
                ]
                migrated["finance_model"] = {}
                limitations = list(migrated.get("known_limitations") or [])
                note = "Legacy finance values were migrated as placeholders."
                if note not in limitations:
                    limitations.append(note)
                migrated["known_limitations"] = limitations
        if isinstance(legacy_names, list):
            names = [
                name for name in legacy_names
                if isinstance(name, str) and name in {
                    "price",
                    "expected_customers",
                    "cac",
                    "monthly_churn",
                    "gross_margin",
                    "fixed_monthly_costs",
                    "build_months",
                    "funds_available",
                }
            ]
            if isinstance(finance_values, dict):
                placeholder_values = {
                    name: NumericClaim.model_validate(finance_values[name])
                    for name in (
                        "price",
                        "expected_customers",
                        "cac",
                        "monthly_churn",
                        "gross_margin",
                        "fixed_monthly_costs",
                        "build_months",
                        "funds_available",
                    )
                    if name in finance_values
                }
            else:
                placeholder_values = {
                    name: NumericClaim(
                        value=0,
                        tag="assumption",
                        basis="Legacy placeholder value was not preserved.",
                    )
                    for name in names
                }
            migrated["finance_inputs"] = None
            migrated["finance_placeholders"] = placeholder_values
            migrated["finance_placeholder_fields"] = names
            migrated["finance_model"] = {}
        return migrated
