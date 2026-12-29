import operator
from typing import Annotated, TypedDict

from app.core_logic.state import (
    Evidence,
    FinanceInputs,
    FounderIntake,
    Issue,
    NodeStatus,
    NumericClaim,
    RestaurantFinanceInputs,
    Scorecard,
    UnitEconomicsFinanceInputs,
)
from app.graph.schemas import (
    Competitor,
    CostBenchmark,
    CustomerProfile,
    MarketFindings,
    InvestorPitch,
    PitchSummary,
    PlanOutput,
    ProductPlan,
    Report,
    RiskExposure,
    RiskRegister,
)


def merge_node_status(
    left: dict[str, NodeStatus] | None,
    right: dict[str, NodeStatus] | None,
) -> dict[str, NodeStatus]:
    return {**(left or {}), **(right or {})}


def merge_node_reasons(
    left: dict[str, str] | None,
    right: dict[str, str] | None,
) -> dict[str, str]:
    return {**(left or {}), **(right or {})}


class GraphState(TypedDict, total=False):
    idea: str
    intake: FounderIntake | None
    plan: PlanOutput
    evidence: Annotated[list[Evidence], operator.add]
    market: MarketFindings
    competitors: list[Competitor]
    competitor_comparison: str
    competitor_where_to_win: list[str]
    competitor_search_summary: str
    competitor_searched_queries: list[str]
    product: ProductPlan | None
    risk_register: RiskRegister | None
    risk_exposure: list[RiskExposure] | None
    finance_inputs: (
        FinanceInputs
        | UnitEconomicsFinanceInputs
        | RestaurantFinanceInputs
        | None
    )
    finance_model: dict[str, object]
    cost_benchmarks: list[CostBenchmark]
    customer_profile: CustomerProfile | None
    cost_volume_estimate: dict[str, object]
    owner_decision: dict[str, object]
    finance_placeholders: dict[str, NumericClaim]
    finance_placeholder_fields: list[str]
    llm_metrics: dict[str, dict[str, object]]
    issues: Annotated[list[Issue], operator.add]
    current_issues: list[Issue]
    node_status: Annotated[dict[str, NodeStatus], merge_node_status]
    node_reasons: Annotated[dict[str, str], merge_node_reasons]
    retry_count: int
    retry_nodes: list[str]
    scorecard: Scorecard
    pitch: InvestorPitch | PitchSummary
    report: Report
