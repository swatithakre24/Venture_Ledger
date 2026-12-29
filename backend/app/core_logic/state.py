from datetime import datetime
from math import isfinite
from typing import Literal, TypeAlias

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


EvidenceStatus = Literal["ok", "empty", "error"]
EvidenceType = Literal["secondary_research", "market_indicator", "customer_validation"]
ClaimTag = Literal["user_input", "founder_input", "evidence", "assumption"]
IssueSeverity = Literal["blocker", "warning"]
Verdict = Literal["GO", "NEEDS WORK", "PIVOT", "INSUFFICIENT DATA"]
NodeStatus: TypeAlias = Literal["ok", "degraded", "failed"]
RevenueModel = Literal["subscription", "transactional", "services", "other"]
VentureType = Literal["online", "offline", "hybrid"]


class FounderIntake(BaseModel):
    city: str | None = Field(default=None, max_length=120)
    area: str | None = Field(default=None, max_length=120)
    budget: float | None = Field(default=None, ge=0)
    funds_available: float | None = Field(default=None, ge=0)
    funding_ask: float | None = Field(default=None, gt=0)
    venture_type: VentureType | None = None
    target_customer: str | None = Field(default=None, max_length=300)
    expected_price: float | None = Field(default=None, gt=0)
    founder_background: str | None = Field(default=None, max_length=500)
    traction: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def validate_finite_numbers(self) -> "FounderIntake":
        for name in (
            "budget",
            "funds_available",
            "funding_ask",
            "expected_price",
        ):
            value = getattr(self, name)
            if value is not None and not isfinite(value):
                raise ValueError(f"{name} must be finite")
        return self


class Evidence(BaseModel):
    id: str
    source: str
    query: str
    url: str | None = None
    snippet: str = ""
    status: EvidenceStatus
    fetched_at: datetime | None = None
    evidence_type: EvidenceType = "secondary_research"


class NumericClaim(BaseModel):
    value: float
    tag: ClaimTag
    evidence_id: str | None = None
    basis: str | None = None
    unit: str | None = None
    currency: str | None = None

    @model_validator(mode="after")
    def validate_tag_reference(self) -> "NumericClaim":
        if not isfinite(self.value):
            raise ValueError("numeric claim value must be finite")
        if self.tag == "evidence" and not self.evidence_id:
            raise ValueError("evidence-tagged claims require evidence_id")
        if self.tag != "evidence" and self.evidence_id is not None:
            raise ValueError("only evidence-tagged claims can have evidence_id")
        if self.tag in {"user_input", "founder_input"} and not (
            self.basis and self.basis.strip()
        ):
            raise ValueError(f"{self.tag}-tagged claims require a basis")
        return self


class RestaurantFinanceInputs(BaseModel):
    price: NumericClaim | None = None
    monthly_orders: NumericClaim | None = None
    variable_cost_per_order: NumericClaim | None = None
    operating_days_per_month: NumericClaim | None = None
    fixed_monthly_costs: NumericClaim | None = None
    initial_investment: NumericClaim | None = None
    funds_available: NumericClaim | None = None
    currency: str = Field(
        default="INR",
        min_length=3,
        max_length=3,
        pattern=r"^[A-Z]{3}$",
    )

    @model_validator(mode="after")
    def require_restaurant_claim_basis(self) -> "RestaurantFinanceInputs":
        for name in (
            "price",
            "monthly_orders",
            "variable_cost_per_order",
            "operating_days_per_month",
            "fixed_monthly_costs",
            "initial_investment",
            "funds_available",
        ):
            claim = getattr(self, name)
            if claim is not None and claim.tag in {"user_input", "founder_input", "assumption"} and not (
                claim.basis and claim.basis.strip()
            ):
                raise ValueError(f"{name} requires a source basis.")
        return self


class FinanceInputs(BaseModel):
    price: NumericClaim | None = None
    expected_customers: NumericClaim | None = None
    cac: NumericClaim | None = None
    monthly_churn: NumericClaim | None = None
    gross_margin: NumericClaim | None = None
    fixed_monthly_costs: NumericClaim | None = None
    build_months: NumericClaim | None = None
    initial_investment: NumericClaim | None = None
    funds_available: NumericClaim | None = None
    currency: str = Field(default="INR", min_length=3, max_length=3, pattern=r"^[A-Z]{3}$")

    @model_validator(mode="after")
    def validate_required_values(self) -> "FinanceInputs":
        nonnegative = (
            "expected_customers",
            "cac",
            "monthly_churn",
            "gross_margin",
            "fixed_monthly_costs",
            "build_months",
            "initial_investment",
            "funds_available",
        )
        for name in (
            "price",
            *nonnegative,
        ):
            claim = getattr(self, name)
            if claim is None:
                continue
            if name == "price" and claim.value <= 0:
                raise ValueError(
                    "price must be greater than zero when supplied."
                )
            if name in nonnegative and claim.value < 0:
                raise ValueError(f"{name} cannot be negative.")
            if (
                claim.tag == "assumption"
                and not (claim.basis and claim.basis.strip())
            ):
                raise ValueError(
                    f"{name} assumption needs a one-line basis; "
                    "propose a reasoned assumption, not zero."
                )

        if self.monthly_churn is not None and self.monthly_churn.value > 1:
            raise ValueError("monthly_churn cannot exceed 1.")
        if self.gross_margin is not None and self.gross_margin.value > 1:
            raise ValueError("gross_margin cannot exceed 1.")
        return self


class UnitEconomicsFinanceInputs(BaseModel):
    price_per_unit: NumericClaim | None = None
    monthly_units: NumericClaim | None = None
    variable_cost_per_unit: NumericClaim | None = None
    operating_days_per_month: NumericClaim | None = None
    fixed_monthly_costs: NumericClaim | None = None
    initial_investment: NumericClaim | None = None
    funds_available: NumericClaim | None = None
    unit: str = Field(default="unit", min_length=1, max_length=80)
    currency: str = Field(default="INR", min_length=3, max_length=3, pattern=r"^[A-Z]{3}$")

    @model_validator(mode="after")
    def validate_unit_claims(self) -> "UnitEconomicsFinanceInputs":
        for name in (
            "price_per_unit",
            "monthly_units",
            "variable_cost_per_unit",
            "operating_days_per_month",
            "fixed_monthly_costs",
            "initial_investment",
            "funds_available",
        ):
            claim = getattr(self, name)
            if claim is None:
                continue
            if claim.value < 0:
                raise ValueError(f"{name} cannot be negative.")
            if claim.tag in {"user_input", "founder_input", "assumption"} and not (
                claim.basis and claim.basis.strip()
            ):
                raise ValueError(f"{name} requires a source basis.")
        if self.price_per_unit is not None and self.price_per_unit.value == 0:
            raise ValueError("price_per_unit must be greater than zero when supplied.")
        if self.operating_days_per_month is not None and (
            self.operating_days_per_month.value < 1
            or self.operating_days_per_month.value > 31
            or not self.operating_days_per_month.value.is_integer()
        ):
            raise ValueError(
                "operating_days_per_month must be a whole number from 1 to 31."
            )
        return self


class Issue(BaseModel):
    target_node: str
    severity: IssueSeverity
    message: str


class CriterionScore(BaseModel):
    value: float = Field(ge=0, le=5)
    weight: float = Field(default=1, ge=0, le=1)
    rule: str
    inputs: dict[str, object]


class Scorecard(BaseModel):
    criteria: dict[str, CriterionScore]
    total: float = Field(ge=0, le=5)
    verdict: Verdict
    data_confidence: float = Field(ge=0, le=1)
    confidence_inputs: dict[str, object] = Field(default_factory=dict)
    insufficient_data: bool = False

    model_config = ConfigDict(extra="forbid")
