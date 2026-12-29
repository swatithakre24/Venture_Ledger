import asyncio

from app.core_logic.state import (
    FinanceInputs,
    NumericClaim,
    RestaurantFinanceInputs,
    UnitEconomicsFinanceInputs,
)
from app.graph.schemas import ProductPrice, Report
import scripts.eval_ideas as evaluation


def test_evaluation_invariants_mark_missing_finance_inputs_without_crashing():
    report = Report(finance_inputs=FinanceInputs(
        fixed_monthly_costs=NumericClaim(
            value=100,
            tag="user_input",
            basis="Founder supplied monthly fixed costs.",
        ),
    ))

    assert evaluation._invariants(report)["finance_inputs_positive"] is False


def test_evaluation_invariants_use_business_model_finance_fields():
    basis = "Test scenario input."
    positive_claims = {
        "price": NumericClaim(value=1, tag="assumption", basis=basis),
        "monthly_orders": NumericClaim(value=1, tag="assumption", basis=basis),
        "variable_cost_per_order": NumericClaim(
            value=1, tag="assumption", basis=basis
        ),
        "operating_days_per_month": NumericClaim(
            value=1, tag="assumption", basis=basis
        ),
        "fixed_monthly_costs": NumericClaim(value=1, tag="assumption", basis=basis),
        "initial_investment": NumericClaim(value=1, tag="assumption", basis=basis),
        "funds_available": NumericClaim(value=1, tag="assumption", basis=basis),
    }
    restaurant = Report(finance_inputs=RestaurantFinanceInputs(**positive_claims))
    unit_economics = Report(finance_inputs=UnitEconomicsFinanceInputs(
        price_per_unit=positive_claims["price"],
        monthly_units=positive_claims["monthly_orders"],
        variable_cost_per_unit=positive_claims["variable_cost_per_order"],
        operating_days_per_month=positive_claims["operating_days_per_month"],
        fixed_monthly_costs=positive_claims["fixed_monthly_costs"],
        initial_investment=positive_claims["initial_investment"],
        funds_available=positive_claims["funds_available"],
    ))

    assert evaluation._invariants(restaurant)["finance_inputs_positive"] is True
    assert evaluation._invariants(unit_economics)["finance_inputs_positive"] is True


def test_numeric_claim_count_supports_unit_economics_finance_inputs():
    basis = "Test scenario input."
    finance = UnitEconomicsFinanceInputs(
        price_per_unit=NumericClaim(value=1, tag="assumption", basis=basis),
        monthly_units=NumericClaim(value=1, tag="assumption", basis=basis),
        variable_cost_per_unit=NumericClaim(
            value=1, tag="assumption", basis=basis
        ),
        operating_days_per_month=NumericClaim(
            value=1, tag="assumption", basis=basis
        ),
        fixed_monthly_costs=NumericClaim(value=1, tag="assumption", basis=basis),
        initial_investment=NumericClaim(value=1, tag="assumption", basis=basis),
        funds_available=NumericClaim(value=1, tag="assumption", basis=basis),
    )

    assert evaluation._numeric_claim_count(Report(finance_inputs=finance)) == (0, 7)


def test_evaluation_price_label_uses_the_revenue_unit():
    price = ProductPrice(
        amount=NumericClaim(
            value=200,
            tag="assumption",
            basis="Test per-drink ticket assumption.",
        ),
        currency="INR",
        unit="per drink (average ticket)",
    )

    assert evaluation._price_label(price) == "200 INR per drink (average ticket)"


def test_evaluation_run_passes_each_idea_to_live_runner(monkeypatch, tmp_path):
    captured_ideas: list[str] = []

    async def fake_run(*, idea: str) -> dict[str, object]:
        captured_ideas.append(idea)
        return {"idea": idea, "report": {}}

    async def fake_create_run(idea: str) -> str:
        return "test-run"

    async def fake_finish_run(*args, **kwargs) -> None:
        return None

    monkeypatch.setattr(evaluation.live_run, "_run", fake_run)
    monkeypatch.setattr(evaluation, "create_run", fake_create_run)
    monkeypatch.setattr(evaluation, "finish_run", fake_finish_run)
    monkeypatch.setattr(
        evaluation,
        "__file__",
        str(tmp_path / "backend" / "scripts" / "eval_ideas.py"),
    )

    result = asyncio.run(evaluation._run_one("Different test idea"))

    assert captured_ideas == ["Different test idea"]
    assert result["idea"] == "Different test idea"
