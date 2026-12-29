import json

import pytest
from pydantic import BaseModel

from app.core.config import settings
from app.core_logic.state import Evidence
from app.graph.schemas import (
    CompetitorsOutput,
    FeasibilityReportDraft,
    InvestorPitchDraft,
    MarketFindings,
    PlanOutput,
    ProductPlan,
    RiskRegister,
)
from app.core_logic.state import FinanceInputs
from app.llm_budget import (
    _EVIDENCE_MARKER,
    _UPSTREAM_MARKER,
    compact_evidence,
    estimate_input_tokens,
    prompt_user_text,
    reader_excerpt,
    trim_prompt,
)


SCHEMAS: tuple[type[BaseModel], ...] = (
    PlanOutput,
    MarketFindings,
    CompetitorsOutput,
    ProductPlan,
    FinanceInputs,
    RiskRegister,
    InvestorPitchDraft,
    FeasibilityReportDraft,
)


def fake_evidence(count: int = 50) -> list[Evidence]:
    return [
        Evidence(
            id=f"evidence-{index}",
            source="source",
            query=f"restaurant software query {index}",
            snippet=(f"restaurant software market evidence {index} " * 100),
            status="ok",
        )
        for index in range(count)
    ]


@pytest.mark.parametrize("schema", SCHEMAS)
def test_fifty_long_evidence_records_fit_each_node_budget(schema):
    evidence = fake_evidence()
    user = prompt_user_text(
        "Analyze an AI product for restaurants.",
        upstream={"idea": "restaurant operations", "summary": "market context"},
        evidence=evidence,
        keywords=["restaurant software market"],
    )
    fitted, _trimmed = trim_prompt(
        schema,
        "Use only supplied context.",
        user,
        settings.LLM_MAX_INPUT_TOKENS_PER_CALL,
    )

    assert estimate_input_tokens(schema, "Use only supplied context.", fitted) <= (
        settings.LLM_MAX_INPUT_TOKENS_PER_CALL
    )
    evidence_json = fitted.split(_EVIDENCE_MARKER, 1)[1]
    retained = json.loads(evidence_json)
    source_ids = {item.id for item in evidence}
    assert retained
    assert all(item["id"] in source_ids for item in retained)
    assert all(len(item["snippet"]) <= settings.LLM_EVIDENCE_SNIPPET_CHARS for item in retained)


def test_compaction_ranks_by_overlap_and_keeps_stable_ties():
    items = [
        Evidence(
            id=f"e{index}",
            source="source",
            query=f"query {index}",
            snippet="unrelated result",
            status="ok",
        )
        for index in range(3)
    ]
    items[2] = items[2].model_copy(update={
        "snippet": "Restaurant software operators need better reporting.",
    })
    compacted = compact_evidence(items, ["restaurant software reporting"], top_n=3)
    assert [item["id"] for item in compacted] == ["e2", "e0", "e1"]


def test_upstream_evidence_references_are_never_compacted_away():
    evidence_ids = [f"e{index}" for index in range(50)]
    prompt = prompt_user_text(
        "Keep all references.",
        upstream={"evidence_ids": evidence_ids},
    )
    upstream = json.loads(prompt.split(_UPSTREAM_MARKER, 1)[1])
    assert upstream["evidence_ids"] == evidence_ids


def test_budget_trim_drops_evidence_before_upstream_and_is_deterministic():
    evidence = fake_evidence(8)
    user = prompt_user_text(
        "Analyze this.",
        upstream={"detail": "upstream context " * 25},
        evidence=evidence,
        keywords=["restaurant software"],
    )
    first, trimmed = trim_prompt(PlanOutput, "system", user, 800)
    second, _ = trim_prompt(PlanOutput, "system", user, 800)
    assert trimmed is True
    assert first == second
    upstream = json.loads(first.split(_UPSTREAM_MARKER, 1)[1].split(
        _EVIDENCE_MARKER, 1
    )[0])
    retained = json.loads(first.split(_EVIDENCE_MARKER, 1)[1])
    assert upstream["detail"] == "upstream context " * 25
    assert len(retained) < len(evidence)
    assert estimate_input_tokens(PlanOutput, "system", first) <= 800


def test_budget_trim_shrinks_upstream_only_after_evidence_is_exhausted():
    user = prompt_user_text(
        "Analyze this.",
        upstream={"detail": "x" * 8000},
        evidence=fake_evidence(8),
        keywords=["restaurant software"],
    )
    fitted, trimmed = trim_prompt(PlanOutput, "system", user, 500)
    retained = (
        json.loads(fitted.split(_EVIDENCE_MARKER, 1)[1])
        if _EVIDENCE_MARKER in fitted
        else []
    )
    upstream = json.loads(fitted.split(_UPSTREAM_MARKER, 1)[1].split(
        _EVIDENCE_MARKER, 1
    )[0])
    assert trimmed is True
    assert retained == []
    assert len(upstream["detail"]) < 8000
    assert estimate_input_tokens(PlanOutput, "system", fitted) <= 500


def test_budget_trim_preserves_finance_verdict_and_top_risks():
    critical = {
        "business_verdict": "VALIDATE FIRST",
        "finance_summary": {
            "scenarios": {
                "base": {
                    "startup_investment": {
                        "total_investment_required": 2_654_400,
                    },
                    "break_even_monthly_units": 945,
                }
            }
        },
        "top_risks": [
            {"description": "Demand may not support rent.", "impact": 5},
            {"description": "Required permits are not confirmed.", "impact": 4},
        ],
    }
    user = prompt_user_text(
        "Prepare a decision report.",
        upstream={
            "decision_critical": critical,
            "supporting_context": "supporting detail " * 1000,
        },
        evidence=fake_evidence(20),
        keywords=["restaurant cafe"],
    )

    fitted, trimmed = trim_prompt(PlanOutput, "system", user, 1_200)
    upstream_text = fitted.split(_UPSTREAM_MARKER, 1)[1].split(
        _EVIDENCE_MARKER, 1
    )[0]
    retained = json.loads(upstream_text)

    assert trimmed is True
    assert retained["decision_critical"] == critical
    assert estimate_input_tokens(PlanOutput, "system", fitted) <= 1_200


def test_budget_trim_fails_instead_of_dropping_oversized_critical_context():
    user = prompt_user_text(
        "Prepare a decision report.",
        upstream={
            "decision_critical": {
                "finance_summary": "Required amount 2654400. " * 500,
                "business_verdict": "VALIDATE FIRST",
                "top_risks": ["Demand", "Cash"],
            }
        },
    )

    with pytest.raises(ValueError, match="Decision-critical"):
        trim_prompt(PlanOutput, "system", user, 1_200)


def test_reader_excerpt_centers_on_query_match():
    text = "opening " + ("unrelated " * 300) + "restaurant operations details " + (
        "closing " * 300
    )
    excerpt = reader_excerpt(text, "restaurant operations", limit=800)
    assert len(excerpt) <= 800
    assert "restaurant operations" in excerpt
