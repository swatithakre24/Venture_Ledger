"""Run the four approved evaluation ideas manually; live calls require approval."""

import asyncio
import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
import time

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import settings
from app.main import app
from app.api.v2.persistence import (
    create_run,
    finish_run,
    initialize_runs_database,
)
from app.graph.schemas import ProductPrice, Report
from app.core_logic.checks import evidence_supports_claim
from app.core_logic.state import (
    FinanceInputs,
    NumericClaim,
    RestaurantFinanceInputs,
    UnitEconomicsFinanceInputs,
)
import scripts.live_run as live_run


IDEAS = [
    "Low-cost wearable air quality monitor for school children in Delhi",
    "UPI-based credit line for small kirana store owners",
    "Invoice reconciliation tool for mid-size Indian manufacturing companies",
    "Language-learning app that teaches English through Bollywood scenes",
]


def _slug(idea: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", idea.casefold()).strip("-")


def _node_ok_count(report: Report) -> int:
    return sum(status == "ok" for status in report.node_status.values())


def _price_label(price: ProductPrice | None) -> str:
    if price is None:
        return "n/a"
    unit = price.unit.strip()
    return f"{price.amount.value:g} {price.currency} {unit}".strip()


def _numeric_claim_count(report: Report) -> tuple[int, int]:
    counts = {"evidence": 0, "assumption": 0}

    finance = report.finance_inputs
    placeholders = report.finance_placeholders
    if isinstance(finance, RestaurantFinanceInputs):
        finance_fields = (
            "monthly_orders", "variable_cost_per_order",
            "operating_days_per_month", "fixed_monthly_costs",
            "initial_investment", "funds_available",
        )
        finance_price = finance.price
        finance_build_months = None
    elif isinstance(finance, UnitEconomicsFinanceInputs):
        finance_fields = (
            "monthly_units", "variable_cost_per_unit",
            "operating_days_per_month", "fixed_monthly_costs",
            "initial_investment", "funds_available",
        )
        finance_price = finance.price_per_unit
        finance_build_months = None
    elif isinstance(finance, FinanceInputs):
        finance_fields = (
            "expected_customers", "cac", "monthly_churn", "gross_margin",
            "fixed_monthly_costs", "funds_available",
        )
        finance_price = finance.price
        finance_build_months = finance.build_months
    else:
        finance_fields = ()
        finance_price = None
        finance_build_months = None
    claims = [
        report.product.pricing_hypothesis.amount
        if report.product is not None
        else finance_price if finance_price is not None
        else placeholders.get("price"),
        report.market.market_size_estimate if report.market is not None else None,
        report.product.build_months
        if report.product is not None
        else finance_build_months if finance_build_months is not None
        else placeholders.get("build_months"),
    ]
    if finance is not None:
        claims.extend(getattr(finance, name) for name in finance_fields)
    else:
        claims.extend(
            placeholders.get(name)
            for name in (
                "expected_customers",
                "cac",
                "monthly_churn",
                "gross_margin",
                "fixed_monthly_costs",
                "funds_available",
            )
        )
    for claim in claims:
        if claim is not None:
            counts[claim.tag] += 1
    return counts["evidence"], counts["assumption"]


def _invariants(report: Report) -> dict[str, bool]:
    evidence_ok = {item.id for item in report.evidence if item.status == "ok"}
    cited_ids: list[str] = []
    tagged_claims: list[NumericClaim] = []

    def collect(value: object) -> None:
        if isinstance(value, dict):
            if value.get("tag") == "evidence" and isinstance(value.get("value"), (int, float)):
                tagged_claims.append(NumericClaim.model_validate(value))
            for key, child in value.items():
                if key == "evidence_id" and isinstance(child, str):
                    cited_ids.append(child)
                elif key == "evidence_ids" and isinstance(child, list):
                    cited_ids.extend(item for item in child if isinstance(item, str))
                collect(child)
        elif isinstance(value, list):
            for child in value:
                collect(child)

    collect(report.model_dump(mode="json"))
    cited_ok = all(evidence_id in evidence_ok for evidence_id in cited_ids)
    evidence_numbers_ok = all(
        evidence_supports_claim(claim, report.evidence)
        for claim in tagged_claims
    )
    evidence_backed_claim_exists = any(
        claim.tag == "evidence"
        and evidence_supports_claim(claim, report.evidence)
        for claim in tagged_claims
    )
    evidence_text = "\n".join(
        f"{item.source} {item.url or ''} {item.snippet}"
        for item in report.evidence
        if item.status == "ok"
    )

    competitors_ok = all(
        competitor.name.casefold()
        in evidence_text.casefold()
        for competitor in report.competitors
    )
    unhealthy = sum(
        report.node_status.get(name) != "ok"
        for name in ("planner", "market", "competitors", "product", "finance", "risk")
    )
    verdict_ok = not (unhealthy >= 2) or (
        report.scorecard is not None
        and report.scorecard.verdict == "INSUFFICIENT DATA"
    )
    plan_currency = report.plan.currency if report.plan else None
    price_currency_ok = (
        report.product is None
        or report.product.pricing_hypothesis.currency == plan_currency
    )
    finance_fields_by_model = (
        (
            RestaurantFinanceInputs,
            (
                "price", "monthly_orders", "variable_cost_per_order",
                "operating_days_per_month", "fixed_monthly_costs",
                "initial_investment", "funds_available",
            ),
        ),
        (
            UnitEconomicsFinanceInputs,
            (
                "price_per_unit", "monthly_units", "variable_cost_per_unit",
                "operating_days_per_month", "fixed_monthly_costs",
                "initial_investment", "funds_available",
            ),
        ),
        (
            FinanceInputs,
            (
                "price", "expected_customers", "cac", "monthly_churn",
                "gross_margin", "fixed_monthly_costs", "build_months",
                "funds_available",
            ),
        ),
    )
    finance_fields = next(
        (
            fields
            for model_type, fields in finance_fields_by_model
            if isinstance(report.finance_inputs, model_type)
        ),
        (),
    )
    finance_positive = bool(finance_fields) and all(
        (claim := getattr(report.finance_inputs, name)) is not None
        and claim.value > 0
        for name in finance_fields
    )
    return {
        "cited_ids_exist_ok": cited_ok,
        "evidence_numbers_appear": evidence_numbers_ok,
        "competitors_in_successful_evidence": competitors_ok,
        "insufficient_verdict_rule": verdict_ok,
        "price_currency_matches_plan": price_currency_ok,
        "finance_inputs_positive": finance_positive,
        "warning_at_least_one_evidence_backed_numeric_claim": (
            evidence_backed_claim_exists
        ),
    }


async def _reload_via_api(run_id: str) -> bool:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.get(f"/api/v2/runs/{run_id}")
    if response.status_code != 200:
        return False
    Report.model_validate(response.json()["report"])
    return True


async def _run_one(idea: str) -> dict[str, object]:
    live_run.IDEA = idea
    result = await live_run._run(idea=idea)
    run_id = await create_run(idea)
    await finish_run(run_id, "completed", report=result["report"])
    result["run_id"] = run_id
    result["url"] = f"http://localhost:3000/runs/{run_id}"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(__file__).resolve().parents[1] / "runs_eval"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{timestamp}_{_slug(idea)}.json"
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    result["saved_path"] = str(output_path)
    return result


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume-first-report",
        type=Path,
        help="Reuse a previously saved first-idea report and run only ideas 2-4.",
    )
    args = parser.parse_args()
    await initialize_runs_database()
    rows: list[dict[str, object]] = []
    total_started = time.monotonic()
    work = list(enumerate(IDEAS))
    if args.resume_first_report is not None:
        saved = json.loads(args.resume_first_report.read_text(encoding="utf-8"))
        if saved.get("idea") != IDEAS[0]:
            raise ValueError("Resume report does not match the first evaluation idea.")
        work = [(0, IDEAS[0]), *work[1:]]
    for index, idea in work:
        result = (
            json.loads(args.resume_first_report.read_text(encoding="utf-8"))
            if index == 0 and args.resume_first_report is not None
            else await _run_one(idea)
        )
        report = Report.model_validate(result["report"])
        backed, assumptions = _numeric_claim_count(report)
        invariants = _invariants(report)
        run_id = str(result["run_id"])
        reload_ok = await _reload_via_api(run_id)
        regulatory = bool(
            report.risk_register
            and report.risk_register.regulatory_flag
        )
        row = {
            "idea": idea,
            "nodes_ok": _node_ok_count(report),
            "total_time": result["total_duration_seconds"],
            "competitors": len(report.competitors),
            "claims": f"{backed}/{assumptions}",
            "price": _price_label(
                report.product.pricing_hypothesis if report.product else None
            ),
            "score": (
                report.scorecard.total
                if report.scorecard
                else "n/a"
            ),
            "confidence": (
                report.scorecard.data_confidence
                if report.scorecard
                else "n/a"
            ),
            "verdict": (
                report.scorecard.verdict
                if report.scorecard
                else "n/a"
            ),
            "insufficient": (
                report.scorecard.insufficient_data
                if report.scorecard
                else "n/a"
            ),
            "regulatory": regulatory,
            "reload": reload_ok,
            "run_id": run_id,
            "url": result["url"],
        }
        rows.append(row)
        print(
            json.dumps(
                {
                    **row,
                    "invariants": {
                        **{
                            name: (
                                "PASS" if passed else "WARN"
                            ) if name == "warning_at_least_one_evidence_backed_numeric_claim"
                            else "PASS" if passed else "FAIL"
                            for name, passed in invariants.items()
                        },
                        "saved_run_reload_api": "PASS" if reload_ok else "FAIL",
                    },
                },
                ensure_ascii=False,
            )
        )

    print(
        "\n"
        "idea | nodes ok | total time | competitors | evidence/assumption | "
        "price | score | confidence | verdict | insufficient | regulatory"
    )
    for row in rows:
        print(
            f"{row['idea']} | {row['nodes_ok']} | {row['total_time']}s | "
            f"{row['competitors']} | {row['claims']} | {row['price']} | "
            f"{row['score']} | {row['confidence']} | {row['verdict']} | "
            f"{row['insufficient']} | {row['regulatory']}"
        )
    total_run_seconds = sum(
        float(row["total_time"])
        for row in rows
        if isinstance(row["total_time"], (int, float))
    )
    print(
        f"Total evaluation time: {time.monotonic() - total_started:.1f} seconds "
        f"(sum of per-idea run times: {total_run_seconds:.1f} seconds)"
    )


if __name__ == "__main__":
    if not settings.llm_configured:
        raise SystemExit(
            "No Anthropic or Gemini API credential is configured; "
            "no live calls were made."
        )
    asyncio.run(main())
