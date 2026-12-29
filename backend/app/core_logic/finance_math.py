import re
from math import ceil, isfinite

from app.core_logic.state import (
    FinanceInputs,
    RestaurantFinanceInputs,
    UnitEconomicsFinanceInputs,
)


def _value(inputs: FinanceInputs, field: str) -> float | None:
    claim = getattr(inputs, field)
    return max(0.0, claim.value) if claim is not None else None


def _fraction(inputs: FinanceInputs, field: str) -> float:
    value = _value(inputs, field)
    return min(1.0, value) if value is not None else 0.0


def monthly_revenue(inputs: FinanceInputs) -> float | None:
    """Revenue at the expected active-customer count."""
    price = _value(inputs, "price")
    customers = _value(inputs, "expected_customers")
    if price is None or customers is None:
        return None
    return price * customers


def lifetime_value(inputs: FinanceInputs) -> float | None:
    """Gross-margin-adjusted LTV; zero churn has no finite estimate."""
    price = _value(inputs, "price")
    margin = _value(inputs, "gross_margin")
    churn = _value(inputs, "monthly_churn")
    if price is None or margin is None or churn is None or churn == 0:
        return None
    return price * margin / churn


def ltv_to_cac(inputs: FinanceInputs) -> float | None:
    ltv = lifetime_value(inputs)
    cac = _value(inputs, "cac")
    if ltv is None or cac is None or cac == 0:
        return None
    return ltv / cac


def payback_months(inputs: FinanceInputs) -> float | None:
    cac = _value(inputs, "cac")
    price = _value(inputs, "price")
    margin = _value(inputs, "gross_margin")
    if cac is None or price is None or margin is None:
        return None
    if cac == 0:
        return 0.0
    monthly_contribution = price * margin
    if monthly_contribution == 0:
        return None
    return cac / monthly_contribution


def break_even_customers(inputs: FinanceInputs) -> int | None:
    fixed_costs = _value(inputs, "fixed_monthly_costs")
    price = _value(inputs, "price")
    margin = _value(inputs, "gross_margin")
    cac = _value(inputs, "cac")
    churn = _value(inputs, "monthly_churn")
    if any(value is None for value in (fixed_costs, price, margin, cac, churn)):
        return None
    contribution_per_customer = price * margin - cac * churn
    if fixed_costs == 0:
        return 0
    if contribution_per_customer <= 0:
        return None
    return ceil(fixed_costs / contribution_per_customer)


def runway_months(inputs: FinanceInputs) -> float | None:
    """Runway after launch investment using the modeled monthly cash burn."""
    revenue = monthly_revenue(inputs)
    customers = _value(inputs, "expected_customers")
    margin = _value(inputs, "gross_margin")
    fixed_costs = _value(inputs, "fixed_monthly_costs")
    cac = _value(inputs, "cac")
    churn = _value(inputs, "monthly_churn")
    funds = _value(inputs, "funds_available")
    investment = _value(inputs, "initial_investment")
    if (
        revenue is None
        or customers is None
        or margin is None
        or fixed_costs is None
        or cac is None
        or churn is None
        or funds is None
        or investment is None
    ):
        return None
    capital_after_investment = funds - investment
    monthly_acquisition_spend = cac * customers * churn
    monthly_burn = max(
        0.0,
        fixed_costs + monthly_acquisition_spend - revenue * margin,
    )
    if capital_after_investment < 0 or monthly_burn == 0:
        return None
    return capital_after_investment / monthly_burn


def three_year_projection(inputs: FinanceInputs) -> list[dict[str, float | int]]:
    """Flat run-rate scenarios, not a forecast of growth."""
    revenue = monthly_revenue(inputs)
    customers = _value(inputs, "expected_customers")
    if revenue is None or customers is None:
        return []
    annual_revenue = revenue * 12
    return [
        {"year": year, "customers": customers, "revenue": annual_revenue}
        for year in range(1, 4)
    ]


def calculate_financials(inputs: FinanceInputs) -> dict[str, object]:
    """Calculate subscription economics without filling missing founder inputs."""
    required = (
        "price",
        "expected_customers",
        "cac",
        "monthly_churn",
        "gross_margin",
        "fixed_monthly_costs",
        "initial_investment",
        "funds_available",
    )
    missing = [name for name in required if getattr(inputs, name) is None]
    if missing:
        return {
            "model_type": "subscription",
            "status": "insufficient_data",
            "missing_inputs": missing,
            "validation_issues": [],
        }

    price = _value(inputs, "price")
    customers = _value(inputs, "expected_customers")
    margin = _value(inputs, "gross_margin")
    cac = _value(inputs, "cac")
    churn = _value(inputs, "monthly_churn")
    fixed_costs = _value(inputs, "fixed_monthly_costs")
    funds = _value(inputs, "funds_available")
    investment = _value(inputs, "initial_investment")
    if None in (price, customers, margin, fixed_costs, funds, investment):
        raise ValueError("Required subscription inputs were not available.")
    if (
        price <= 0
        or customers < 0
        or cac is None
        or churn is None
        or cac < 0
        or not 0 <= churn <= 1
        or not 0 <= margin <= 1
        or fixed_costs < 0
        or funds < 0
        or investment < 0
    ):
        return {
            "model_type": "subscription",
            "status": "invalid_inputs",
            "missing_inputs": [],
            "validation_issues": ["Subscription inputs must be non-negative and price positive."],
        }

    revenue = price * customers
    gross_profit = revenue * margin
    variable_costs = revenue - gross_profit
    monthly_customer_acquisitions = customers * churn
    monthly_acquisition_spend = monthly_customer_acquisitions * cac
    operating_profit_loss = (
        gross_profit - fixed_costs - monthly_acquisition_spend
    )
    contribution = price * margin - cac * churn
    break_even = (
        0 if fixed_costs == 0
        else ceil(fixed_costs / contribution) if contribution > 0
        else None
    )
    remaining = funds - investment
    capital_shortfall = max(0.0, -remaining)
    monthly_burn = max(0.0, -operating_profit_loss)
    status = "underfunded" if capital_shortfall > 0 else "ready"
    runway = (
        remaining / monthly_burn
        if status == "ready" and monthly_burn > 0
        else None
    )
    projection = three_year_projection(inputs)
    input_provenance = {
        name: {
            "tag": claim.tag,
            "basis": claim.basis,
            "evidence_id": claim.evidence_id,
        }
        for name in required
        if (claim := getattr(inputs, name)) is not None
    }
    return {
        "model_type": "subscription",
        "status": status,
        "missing_inputs": [],
        "missing_optional_inputs": [],
        "validation_issues": [],
        "monthly_revenue": revenue,
        "monthly_variable_costs": variable_costs,
        "monthly_gross_profit": gross_profit,
        "monthly_customer_acquisitions": monthly_customer_acquisitions,
        "monthly_acquisition_spend": monthly_acquisition_spend,
        "acquisition_cost_method": (
            "Steady-state replacement scenario: monthly acquisitions equal active "
            "customers multiplied by monthly churn; growth acquisition spend is excluded."
        ),
        "gross_margin": margin,
        "fixed_monthly_costs": fixed_costs,
        "monthly_operating_profit_loss": operating_profit_loss,
        "operating_profit_loss": operating_profit_loss,
        "monthly_cash_burn": monthly_burn,
        "break_even_customers": break_even,
        "initial_investment": investment,
        "funds_available": funds,
        "capital_after_initial_investment": max(0.0, remaining),
        "capital_shortfall": capital_shortfall,
        "runway_months": runway,
        "ltv": lifetime_value(inputs),
        "ltv_cac": ltv_to_cac(inputs),
        "payback_months": payback_months(inputs),
        "projection": projection,
        "projection_basis": "Flat run-rate scenario; not a growth forecast.",
        "input_provenance": input_provenance,
    }


_RESTAURANT_REQUIRED_INPUTS = (
    "price",
    "monthly_orders",
    "variable_cost_per_order",
    "operating_days_per_month",
    "fixed_monthly_costs",
    "initial_investment",
    "funds_available",
)


def calculate_restaurant_financials(
    inputs: RestaurantFinanceInputs,
) -> dict[str, object]:
    """Calculate legacy restaurant order economics with the shared unit model."""
    return _calculate_unit_financials(
        inputs,
        model_type="restaurant",
        require_operating_days=True,
    )


_UNIT_REQUIRED_INPUTS = (
    "price_per_unit",
    "monthly_units",
    "variable_cost_per_unit",
    "fixed_monthly_costs",
    "initial_investment",
    "funds_available",
)


def calculate_unit_financials(
    inputs: UnitEconomicsFinanceInputs,
    *,
    model_type: str,
    require_operating_days: bool = False,
) -> dict[str, object]:
    """Calculate transactional or service unit economics from complete inputs."""
    return _calculate_unit_financials(
        inputs,
        model_type=model_type,
        require_operating_days=require_operating_days,
    )


def _calculate_unit_financials(
    inputs: UnitEconomicsFinanceInputs | RestaurantFinanceInputs,
    *,
    model_type: str,
    require_operating_days: bool = False,
) -> dict[str, object]:
    is_legacy_restaurant = isinstance(inputs, RestaurantFinanceInputs)
    required = (
        _RESTAURANT_REQUIRED_INPUTS
        if is_legacy_restaurant
        else (
            (*_UNIT_REQUIRED_INPUTS, "operating_days_per_month")
            if require_operating_days
            else _UNIT_REQUIRED_INPUTS
        )
    )
    missing = [name for name in required if getattr(inputs, name) is None]
    if missing:
        return {
            "model_type": model_type,
            "status": "insufficient_data",
            "missing_inputs": missing,
            "validation_issues": [],
        }

    if is_legacy_restaurant:
        field_map = {
            "price_per_unit": "price",
            "monthly_units": "monthly_orders",
            "variable_cost_per_unit": "variable_cost_per_order",
            "operating_days_per_month": "operating_days_per_month",
            "fixed_monthly_costs": "fixed_monthly_costs",
            "initial_investment": "initial_investment",
            "funds_available": "funds_available",
        }
        unit = "order"
    else:
        field_map = {name: name for name in (
            "price_per_unit",
            "monthly_units",
            "variable_cost_per_unit",
            "operating_days_per_month",
            "fixed_monthly_costs",
            "initial_investment",
            "funds_available",
        )}
        unit = inputs.unit
    values = {
        name: (
            getattr(inputs, field_map[name]).value
            if getattr(inputs, field_map[name]) is not None
            else None
        )
        for name in field_map
    }
    issues: list[str] = []
    if values["price_per_unit"] is None or values["price_per_unit"] <= 0:
        issues.append("Price per unit must be greater than zero.")
    for name in (
        "monthly_units",
        "variable_cost_per_unit",
        "fixed_monthly_costs",
        "initial_investment",
        "funds_available",
    ):
        if values[name] is not None and values[name] < 0:
            issues.append(f"{name.replace('_', ' ').capitalize()} cannot be negative.")
    operating_days = values["operating_days_per_month"]
    if operating_days is not None and (
        operating_days < 1 or operating_days > 31 or not operating_days.is_integer()
    ):
        issues.append("Operating days per month must be a whole number from 1 to 31.")
    contribution_per_unit = (
        values["price_per_unit"] - values["variable_cost_per_unit"]
        if values["price_per_unit"] is not None
        and values["variable_cost_per_unit"] is not None
        else None
    )
    if contribution_per_unit is not None and contribution_per_unit <= 0:
        issues.append(
            "Variable cost per unit must be lower than price for positive contribution."
        )
    if issues:
        return {
            "model_type": model_type,
            "status": "invalid_inputs",
            "missing_inputs": [],
            "validation_issues": issues,
        }

    if any(values[name] is None for name in _UNIT_REQUIRED_INPUTS):
        raise ValueError("Required unit-economics inputs were not available.")
    price = values["price_per_unit"]
    monthly_units = values["monthly_units"]
    variable_cost = values["variable_cost_per_unit"]
    fixed_costs = values["fixed_monthly_costs"]
    initial_investment = values["initial_investment"]
    funds_available = values["funds_available"]
    revenue = price * monthly_units
    monthly_variable_costs = variable_cost * monthly_units
    gross_profit = revenue - monthly_variable_costs
    contribution_margin = contribution_per_unit / price
    operating_profit_loss = (
        gross_profit - fixed_costs
    )
    break_even_units = (
        0 if fixed_costs == 0
        else ceil(fixed_costs / contribution_per_unit)
        if contribution_per_unit > 0
        else None
    )
    break_even_units_per_day = (
        ceil(break_even_units / operating_days)
        if break_even_units is not None and operating_days is not None
        else None
    )
    monthly_cash_burn = max(0.0, -operating_profit_loss)
    remaining_capital = funds_available - initial_investment
    capital_shortfall = max(0.0, -remaining_capital)
    status = "underfunded" if capital_shortfall > 0 else "ready"
    runway = (
        remaining_capital / monthly_cash_burn
        if status == "ready" and monthly_cash_burn > 0
        else None
    )

    return {
        "model_type": model_type,
        "status": status,
        "missing_inputs": [],
        "validation_issues": [],
        "monthly_revenue": revenue,
        "monthly_variable_costs": monthly_variable_costs,
        "monthly_gross_profit": gross_profit,
        "contribution_margin_per_unit": contribution_per_unit,
        "contribution_margin_percent": contribution_margin * 100,
        "fixed_monthly_costs": fixed_costs,
        "operating_profit_loss": operating_profit_loss,
        "break_even_monthly_units": break_even_units,
        "unit": unit,
        "initial_investment": initial_investment,
        "funds_available": funds_available,
        "capital_after_initial_investment": max(0.0, remaining_capital),
        "capital_shortfall": capital_shortfall,
        "monthly_cash_burn": monthly_cash_burn,
        "runway_months": runway,
        **(
            {
                "break_even_units_per_operating_day": break_even_units_per_day,
                "operating_days_per_month": int(operating_days),
            }
            if operating_days is not None
            else {}
        ),
        "input_provenance": {
            name: {
                "tag": getattr(inputs, field_map[name]).tag,
                "basis": getattr(inputs, field_map[name]).basis,
                "evidence_id": getattr(inputs, field_map[name]).evidence_id,
            }
            for name in field_map
            if getattr(inputs, field_map[name]) is not None
        },
        **(
            {
                "contribution_margin_per_order": contribution_per_unit,
                "break_even_monthly_orders": break_even_units,
                **(
                    {"break_even_orders_per_operating_day": break_even_units_per_day}
                    if break_even_units_per_day is not None
                    else {}
                ),
            }
            if is_legacy_restaurant
            else {}
        ),
    }


DEFAULT_RAMP_UP_24M: tuple[float, ...] = (
    0.35, 0.45, 0.55, 0.65, 0.75, 0.85,
    0.90, 0.95, 1.00, 1.00, 1.00, 1.00,
    1.00, 1.00, 1.00, 1.00, 1.00, 1.00,
    1.00, 1.00, 1.00, 1.00, 1.00, 1.00,
)


def calculate_loan_emi(
    principal: float,
    annual_rate_percent: float = 11.5,
    tenure_months: int = 48,
) -> dict[str, object]:
    """Reducing-balance loan EMI calculation."""
    p = max(0.0, float(principal))
    n = max(1, int(tenure_months))
    annual_rate = max(0.0, float(annual_rate_percent))
    if p == 0:
        return {
            "principal": 0.0,
            "annual_rate_percent": annual_rate,
            "tenure_months": n,
            "monthly_emi": 0.0,
            "total_payment": 0.0,
            "total_interest": 0.0,
            "label": "calculated",
            "formula": "EMI = P * r * (1+r)^n / ((1+r)^n - 1)",
        }
    r = annual_rate / 12.0 / 100.0
    if r == 0:
        emi = p / n
    else:
        factor = (1.0 + r) ** n
        emi = p * r * factor / (factor - 1.0)
    total_payment = emi * n
    total_interest = total_payment - p
    return {
        "principal": round(p, 2),
        "annual_rate_percent": annual_rate,
        "tenure_months": n,
        "monthly_emi": round(emi, 2),
        "total_payment": round(total_payment, 2),
        "total_interest": round(total_interest, 2),
        "label": "calculated",
        "formula": "EMI = P * r * (1+r)^n / ((1+r)^n - 1)",
    }


def _benchmark_value(item: dict[str, object], scenario: str) -> float:
    raw = item.get(scenario, item.get("base", 0.0))
    return max(0.0, float(raw)) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else 0.0


def _scenario_cost_key(scenario: str) -> str:
    return {
        "conservative": "high",
        "base": "base",
        "optimistic": "low",
    }[scenario]


def _scenario_revenue_key(scenario: str) -> str:
    return {
        "conservative": "low",
        "base": "base",
        "optimistic": "high",
    }[scenario]


def _benchmark_text(item: dict[str, object]) -> str:
    text = " ".join(
        str(item.get(key, ""))
        for key in ("category", "item", "unit")
    ).casefold()
    return re.sub(r"[_-]+", " ", text)


def _cost_provenance(item: dict[str, object]) -> dict[str, object]:
    label = item.get("label")
    evidence_id = item.get("evidence_id")
    url = item.get("url")
    sourced = (
        label == "sourced"
        and isinstance(evidence_id, str)
        and bool(evidence_id.strip())
        and isinstance(url, str)
        and bool(url.strip())
    )
    basis = str(item.get("basis") or "").strip()
    if not basis:
        basis = "Unverified estimate; no basis was supplied. Obtain a local quote."
    return {
        "label": (
            "sourced"
            if sourced
            else "founder_input"
            if label == "founder_input"
            else "estimate"
        ),
        "basis": basis,
        "evidence_id": evidence_id if sourced else None,
        "url": url if sourced else None,
    }


def _is_acquisition_cost(item: dict[str, object]) -> bool:
    text = _benchmark_text(item)
    return bool(re.search(
        r"\b(?:cac|customer acquisition cost|acquisition cost per "
        r"(?:paying )?customer|cost per acquired customer)\b",
        text,
    ))


def _is_price_benchmark(item: dict[str, object]) -> bool:
    category = re.sub(
        r"[_-]+",
        " ",
        str(item.get("category", "")).casefold(),
    )
    text = _benchmark_text(item)
    if re.search(
        r"\b(?:selling price|average ticket|average order value|subscription "
        r"price|subscription fee|pricing|price point|revenue price)\b",
        category,
    ):
        return True
    return bool(re.search(
        r"\b(?:selling price|average ticket|average order value|subscription "
        r"price|monthly subscription fee|price per (?:paying )?"
        r"(?:customer|account|user|seat|order|unit|booking|visit))\b",
        text,
    ))


def _is_industry_margin_benchmark(item: dict[str, object]) -> bool:
    text = _benchmark_text(item)
    return (
        item.get("label") == "sourced"
        and bool(item.get("evidence_id"))
        and bool(item.get("url"))
        and bool(re.search(r"\bindustry (?:gross )?margin\b", text))
    )


def _is_industry_payback_benchmark(item: dict[str, object]) -> bool:
    text = _benchmark_text(item)
    return (
        item.get("label") == "sourced"
        and bool(item.get("evidence_id"))
        and bool(item.get("url"))
        and bool(re.search(r"\bindustry payback\b", text))
    )


def _sourced_industry_range(
    benchmarks: list[dict[str, object]],
    *,
    kind: str,
) -> dict[str, object] | None:
    matcher = (
        _is_industry_margin_benchmark
        if kind == "margin"
        else _is_industry_payback_benchmark
    )
    item = next((candidate for candidate in benchmarks if matcher(candidate)), None)
    if item is None:
        return None
    low = _benchmark_value(item, "low")
    high = _benchmark_value(item, "high")
    unit = str(item.get("unit", "")).casefold()
    if kind == "margin" and "%" not in unit and "percent" not in unit:
        if high <= 1:
            low *= 100
            high *= 100
        else:
            return None
    if kind == "payback" and not re.search(r"\bmonths?\b", unit):
        return None
    return {
        "low": low,
        "high": high,
        "unit": item.get("unit"),
        "basis": item.get("basis"),
        "evidence_id": item.get("evidence_id"),
        "url": item.get("url"),
    }


def _benchmark_comparison(
    value: float | None,
    benchmark: dict[str, object] | None,
    *,
    not_reached: bool = False,
    horizon_months: int = 24,
) -> dict[str, object]:
    if benchmark is None:
        return {
            "status": "benchmark_unavailable",
            "reason": "No source-backed comparable industry range was found.",
        }
    low = float(benchmark["low"])
    high = float(benchmark["high"])
    if value is None:
        outside = not_reached and high <= horizon_months
        return {
            **benchmark,
            "status": "outside_sourced_range" if outside else "not_comparable",
            "reason": (
                "Payback was not reached within the 24-month modeled horizon."
                if not_reached
                else "A comparable scenario value could not be calculated."
            ),
        }
    within = low <= value <= high
    return {
        **benchmark,
        "status": (
            "within_sourced_range" if within else "outside_sourced_range"
        ),
        "reason": (
            "The scenario value falls inside the cited range."
            if within
            else "The scenario value falls outside the cited range."
        ),
    }


def _is_area_rate_benchmark(item: dict[str, object]) -> bool:
    text = _benchmark_text(item)
    unit = str(item.get("unit", "")).casefold()
    area = (
        r"(?:sq\.?\s*(?:ft|feet|foot|m|meter|metre)|sqft|"
        r"square\s*(?:feet|foot|meters?|metres?)|acres?|hectares?)"
    )
    return bool(re.search(
        rf"\b{area}\b",
        unit,
    ) or re.search(
        rf"\b(?:per\s+|/)\s*{area}\b",
        text,
    ))


def _unresolved_monthly_cost_input(item: dict[str, object]) -> str | None:
    unit = str(item.get("unit", "")).casefold()
    if _is_area_rate_benchmark(item) and not re.search(
        r"\b(?:whole premises|monthly total|total per month)\b",
        unit,
    ):
        return "leased_area"
    text = " ".join((
        _benchmark_text(item),
        str(item.get("basis", "")).casefold(),
    ))
    is_per_person = re.search(
        r"(?:\bper\s+|/)\s*(?:staff(?:\s+member)?|employee|person|worker|"
        r"fte|barista|cleaner|developer|engineer|operator)\b",
        text,
    )
    has_explicit_headcount = re.search(
        r"\b\d+(?:\.\d+)?\s*(?:fte|staff|employees?|people|persons?|workers?|"
        r"baristas?|cleaners?|developers?|engineers?|operators?)\b",
        text,
    )
    if is_per_person and not has_explicit_headcount:
        return "staff_headcount"
    return None


def _calc_sensitivity_point(
    *,
    price: float,
    volume: float,
    variable_cost_per_unit: float,
    fixed_monthly_costs: float,
    operating_days: int,
) -> dict[str, object]:
    revenue = price * volume
    variable_costs = variable_cost_per_unit * volume
    contribution_per_unit = price - variable_cost_per_unit
    monthly_profit = revenue - variable_costs - fixed_monthly_costs
    be_monthly = (
        0 if fixed_monthly_costs == 0
        else ceil(fixed_monthly_costs / contribution_per_unit)
        if contribution_per_unit > 0
        else None
    )
    be_per_day = (
        ceil(be_monthly / operating_days)
        if be_monthly is not None and operating_days > 0
        else None
    )
    return {
        "monthly_revenue": round(revenue, 2),
        "monthly_fixed_costs": round(fixed_monthly_costs, 2),
        "monthly_variable_costs": round(variable_costs, 2),
        "monthly_profit": round(monthly_profit, 2),
        "break_even_monthly_units": be_monthly,
        "break_even_units_per_day": be_per_day,
        "label": "calculated",
    }


def calculate_scenario_model(
    benchmarks: list[dict[str, object]],
    *,
    revenue_model: str = "other",
    currency: str = "INR",
    unit: str = "unit",
    price_override: float | None = None,
    price_label: str = "estimate",
    price_basis: str = "",
    price_evidence_id: str | None = None,
    price_url: str | None = None,
    monthly_volume_override: float | None = None,
    monthly_volume_conservative: float | None = None,
    monthly_volume_base: float | None = None,
    monthly_volume_optimistic: float | None = None,
    volume_basis: str = "",
    reachable_demand_conservative: float | None = None,
    reachable_demand_base: float | None = None,
    reachable_demand_optimistic: float | None = None,
    capacity_conservative: float | None = None,
    capacity_base: float | None = None,
    capacity_optimistic: float | None = None,
    require_reachable_capacity: bool = False,
    require_evidence_based_price: bool = False,
    reachable_demand_basis: str = "",
    capacity_basis: str = "",
    required_variable_cost_components: tuple[str, ...] = (),
    owner_pay_included: bool | None = None,
    owner_pay_basis: str = "",
    operating_days_per_month: int = 26,
    operating_days_basis: str = (
        "Planning assumption of 26 operating days per month; confirm the actual schedule."
    ),
    contingency_rate: float = 0.12,
    working_capital_months: int = 6,
    ramp_up_factors: tuple[float, ...] = DEFAULT_RAMP_UP_24M,
) -> dict[str, object]:
    """Build conservative/base/optimistic scenarios from cost benchmarks."""
    if (
        isinstance(contingency_rate, bool)
        or not isinstance(contingency_rate, (int, float))
        or not isfinite(float(contingency_rate))
        or not 0.10 <= contingency_rate <= 0.15
    ):
        raise ValueError("contingency_rate must be between 10% and 15%.")
    if (
        isinstance(working_capital_months, bool)
        or not isinstance(working_capital_months, int)
        or working_capital_months < 1
    ):
        raise ValueError("working_capital_months must be at least one.")
    if (
        isinstance(operating_days_per_month, bool)
        or not isinstance(operating_days_per_month, int)
        or not 1 <= operating_days_per_month <= 31
    ):
        raise ValueError("operating_days_per_month must be between 1 and 31.")
    for name, value in (
        ("price_override", price_override),
        ("monthly_volume_override", monthly_volume_override),
        ("monthly_volume_conservative", monthly_volume_conservative),
        ("monthly_volume_base", monthly_volume_base),
        ("monthly_volume_optimistic", monthly_volume_optimistic),
        ("reachable_demand_conservative", reachable_demand_conservative),
        ("reachable_demand_base", reachable_demand_base),
        ("reachable_demand_optimistic", reachable_demand_optimistic),
        ("capacity_conservative", capacity_conservative),
        ("capacity_base", capacity_base),
        ("capacity_optimistic", capacity_optimistic),
    ):
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(float(value))
            or value < 0
        ):
            raise ValueError(f"{name} must be a finite nonnegative number.")
    if price_override is not None and price_override == 0:
        raise ValueError("price_override must be greater than zero when supplied.")
    if monthly_volume_override is not None and monthly_volume_override == 0:
        raise ValueError(
            "monthly_volume_override must be greater than zero when supplied."
        )
    for index, benchmark in enumerate(benchmarks):
        bounds: dict[str, float] = {}
        for bound in ("low", "base", "high"):
            raw = benchmark.get(bound)
            if (
                isinstance(raw, bool)
                or not isinstance(raw, (int, float))
                or not isfinite(float(raw))
                or raw < 0
            ):
                raise ValueError(
                    f"benchmark {index} {bound} must be finite and nonnegative."
                )
            bounds[bound] = float(raw)
        if not bounds["low"] <= bounds["base"] <= bounds["high"]:
            raise ValueError(
                f"benchmark {index} bounds must satisfy low <= base <= high."
            )
    operating_days = operating_days_per_month
    ramp = list(ramp_up_factors[:24])
    if len(ramp) < 24:
        ramp.extend([ramp[-1] if ramp else 1.0] * (24 - len(ramp)))

    acquisition_items = [b for b in benchmarks if _is_acquisition_cost(b)]
    price_items = [b for b in benchmarks if _is_price_benchmark(b)]
    one_time_items = [
        b for b in benchmarks
        if b.get("frequency") == "one_time"
        and not _is_acquisition_cost(b)
        and not _is_price_benchmark(b)
    ]
    monthly_items = [
        b for b in benchmarks
        if b.get("frequency") == "monthly"
        and not _is_acquisition_cost(b)
        and not _is_price_benchmark(b)
    ]
    per_unit_items = [
        b for b in benchmarks
        if b.get("frequency") == "per_unit"
        and not _is_acquisition_cost(b)
        and not _is_price_benchmark(b)
        and not _is_area_rate_benchmark(b)
    ]
    owner_pay_items = [
        item
        for item in monthly_items
        if re.search(
            r"\b(?:owner|founder|proprietor)\b.*\b(?:pay|salary|compensation|draw)\b"
            r"|\b(?:pay|salary|compensation|draw)\b.*\b(?:owner|founder|proprietor)\b",
            _benchmark_text(item),
        )
    ]
    if owner_pay_included is None:
        owner_pay_included = bool(owner_pay_items)
    if not owner_pay_basis:
        owner_pay_basis = (
            "An owner/founder compensation item is included in monthly fixed costs."
            if owner_pay_included
            else "No owner/founder compensation item was supplied; owner pay is excluded."
        )
    required_component_patterns = {
        "flowers": r"\b(?:flower|floral|stem|bouquet)\w*\b",
        "wastage": r"\b(?:wastage|spoilage|shrinkage|damaged)\w*\b",
        "packaging": r"\b(?:packaging|wrap|ribbon|box|sleeve)\w*\b",
        "delivery": r"\b(?:delivery|fulfilment|fulfillment|courier)\w*\b",
        "payment fees": r"\b(?:payment|merchant|processing|transaction)\s*(?:fee|fees|charge|charges)?\b",
    }
    missing_variable_components = [
        component
        for component in required_variable_cost_components
        if not any(
            re.search(
                required_component_patterns.get(
                    component,
                    re.escape(component),
                ),
                _benchmark_text(item),
            )
            for item in per_unit_items
        )
    ]
    unresolved_fixed_inputs = list(dict.fromkeys(
        required_input
        for item in monthly_items
        if (required_input := _unresolved_monthly_cost_input(item)) is not None
    ))
    has_fixed_costs = bool(monthly_items) and not unresolved_fixed_inputs
    has_capex_benchmarks = bool(one_time_items)
    has_monthly_volume = (
        monthly_volume_override is not None and monthly_volume_override > 0
    ) or (
        monthly_volume_base is not None and monthly_volume_base > 0
    )
    has_selling_price = (
        price_override is not None and price_override > 0
    ) or any(
        _benchmark_value(item, "base") > 0
        for item in price_items
    )
    base_price_evidence_id: str | None = (
        price_evidence_id
        if (
            price_override is not None
            and price_override > 0
            and price_label == "sourced"
            and isinstance(price_evidence_id, str)
            and bool(price_evidence_id.strip())
            and isinstance(price_url, str)
            and bool(price_url.strip())
        )
        else None
    )
    base_price_url: str | None = (
        price_url
        if base_price_evidence_id is not None
        else None
    )
    missing_inputs: list[str] = []
    if not has_capex_benchmarks:
        missing_inputs.append("startup_investment_benchmarks")
    if not monthly_items:
        missing_inputs.append("monthly_fixed_cost_benchmarks")
    else:
        missing_inputs.extend(unresolved_fixed_inputs)
    if not has_selling_price:
        missing_inputs.append("selling_price")
    price_source_is_acceptable = (
        price_override is not None
        and price_label == "sourced"
        and base_price_evidence_id is not None
        and base_price_url is not None
    ) or any(
        _cost_provenance(item)["label"] == "sourced"
        for item in price_items
    )
    if require_evidence_based_price and not price_source_is_acceptable:
        missing_inputs.append("evidence_based_selling_price")
    if not has_monthly_volume:
        missing_inputs.append("monthly_sales_volume_base")
    if not per_unit_items:
        missing_inputs.append("variable_cost_per_unit")
    missing_inputs.extend(
        f"variable_cost_component_{re.sub(r'[^a-z0-9]+', '_', component.casefold()).strip('_')}"
        for component in missing_variable_components
    )
    if require_reachable_capacity:
        for scenario, reachable, capacity in (
            (
                "conservative",
                reachable_demand_conservative,
                capacity_conservative,
            ),
            ("base", reachable_demand_base, capacity_base),
            (
                "optimistic",
                reachable_demand_optimistic,
                capacity_optimistic,
            ),
        ):
            scenario_volume = {
                "conservative": monthly_volume_conservative,
                "base": monthly_volume_base,
                "optimistic": monthly_volume_optimistic,
            }[scenario]
            if scenario_volume is None and monthly_volume_override is None:
                missing_inputs.append(f"monthly_sales_volume_{scenario}")
            if reachable is None:
                missing_inputs.append(f"reachable_monthly_demand_{scenario}")
            if capacity is None:
                missing_inputs.append(f"monthly_capacity_{scenario}")

    sourced_count = sum(b.get("label") == "sourced" for b in benchmarks)
    estimate_count = sum(b.get("label") == "estimate" for b in benchmarks)
    total_benchmarks = len(benchmarks)
    sourced_ratio = (
        round(sourced_count / total_benchmarks, 3)
        if total_benchmarks > 0
        else 0.0
    )

    scenarios: dict[str, dict[str, object]] = {}
    base_price_item = price_items[0] if price_items else None
    if price_override is not None and price_override > 0:
        base_selling_price = float(price_override)
        base_price_label = price_label
        base_price_basis = (
            price_basis or "Price supplied to this model; provenance not provided."
        )
        source_backed_price = (
            price_label == "sourced"
            and isinstance(price_evidence_id, str)
            and bool(price_evidence_id.strip())
            and isinstance(price_url, str)
            and bool(price_url.strip())
        )
        base_price_evidence_id = price_evidence_id if source_backed_price else None
        base_price_url = price_url if source_backed_price else None
    elif base_price_item is not None:
        base_selling_price = _benchmark_value(base_price_item, "base")
        provenance = _cost_provenance(base_price_item)
        base_price_label = str(provenance["label"])
        base_price_basis = str(provenance["basis"])
        base_price_evidence_id = provenance["evidence_id"]
        base_price_url = provenance["url"]
    else:
        base_selling_price = 0.0
        base_price_label = "estimate"
        base_price_basis = "No selling-price benchmark available."
        base_price_evidence_id = None
        base_price_url = None
    industry_margin_range = _sourced_industry_range(
        benchmarks,
        kind="margin",
    )
    industry_payback_range = _sourced_industry_range(
        benchmarks,
        kind="payback",
    )
    validation_issues: list[str] = []
    for scenario in ("conservative", "base", "optimistic"):
        cost_key = _scenario_cost_key(scenario)
        price_factor = {
            "conservative": 0.95,
            "base": 1.0,
            "optimistic": 1.05,
        }[scenario]

        # Itemised startup capex
        capex_items: list[dict[str, object]] = []
        capex_subtotal = 0.0
        for item in one_time_items:
            amt = _benchmark_value(item, cost_key)
            capex_subtotal += amt
            provenance = _cost_provenance(item)
            capex_items.append({
                "category": item.get("category", "other"),
                "item": item.get("item") or item.get("category", "other"),
                "amount": round(amt, 2),
                **provenance,
            })

        # Itemised monthly fixed costs
        fixed_cost_items: list[dict[str, object]] = []
        monthly_fixed = 0.0
        monthly_rent = 0.0
        for item in monthly_items:
            amt = _benchmark_value(item, cost_key)
            unresolved_input = _unresolved_monthly_cost_input(item)
            included_in_total = unresolved_input is None
            if included_in_total:
                monthly_fixed += amt
            if (
                included_in_total
                and "rent" in str(item.get("category", "")).casefold()
            ):
                monthly_rent += amt
            provenance = _cost_provenance(item)
            fixed_cost_items.append({
                "category": item.get("category", "other"),
                "item": item.get("item") or item.get("category", "other"),
                "unit": item.get("unit", ""),
                "amount": round(amt, 2),
                **provenance,
                "included_in_total": included_in_total,
                "requires_input": unresolved_input,
            })

        working_capital_6m = (
            monthly_fixed * working_capital_months
            if has_fixed_costs
            else None
        )
        contingency = (
            (capex_subtotal + working_capital_6m) * contingency_rate
            if has_capex_benchmarks and working_capital_6m is not None
            else None
        )
        total_investment = (
            capex_subtotal + working_capital_6m + contingency
            if has_capex_benchmarks
            and working_capital_6m is not None
            and contingency is not None
            else None
        )

        # All cases start from one price anchor; only a modest sensitivity changes it.
        selling_price = base_selling_price * price_factor
        effective_price_label = base_price_label
        effective_price_basis = (
            f"{base_price_basis} Scenario sensitivity: "
            f"{(price_factor - 1) * 100:+.0f}% from one shared base price."
        )
        scenario_has_price = selling_price > 0
        acquisition_cost_item = acquisition_items[0] if acquisition_items else None
        acquisition_provenance = (
            _cost_provenance(acquisition_cost_item)
            if acquisition_cost_item is not None
            else None
        )
        acquisition_cost = (
            _benchmark_value(acquisition_cost_item, cost_key)
            if acquisition_cost_item is not None
            else None
        )

        # Volume
        vol_map = {
            "conservative": monthly_volume_conservative,
            "base": monthly_volume_base,
            "optimistic": monthly_volume_optimistic,
        }
        if monthly_volume_override is not None and monthly_volume_override > 0:
            scale = {"conservative": 0.75, "base": 1.0, "optimistic": 1.25}[scenario]
            monthly_volume = monthly_volume_override * scale
        elif vol_map[scenario] is not None and vol_map[scenario] >= 0:
            monthly_volume = float(vol_map[scenario])
        elif require_reachable_capacity:
            monthly_volume = None
        elif vol_map["base"] is not None and vol_map["base"] > 0:
            scale = {"conservative": 0.75, "base": 1.0, "optimistic": 1.25}[scenario]
            monthly_volume = float(vol_map["base"]) * scale
        else:
            monthly_volume = None
        # Variable cost per unit
        if per_unit_items:
            cost_components = [
                _benchmark_value(item, cost_key)
                for item in per_unit_items
            ]
            component_amounts = (
                [
                    selling_price * amount / base_selling_price
                    for amount in cost_components
                ]
                if base_selling_price > 0
                else []
            )
            component_data = (
                [
                    {
                        "category": item.get("category", "other"),
                        "item": item.get("item") or item.get("category", "other"),
                        "amount": round(amount, 2),
                        "percent_of_price": (
                            round(amount / selling_price * 100, 2)
                            if selling_price > 0
                            else None
                        ),
                        **_cost_provenance(item),
                    }
                    for item, amount in zip(
                        per_unit_items,
                        component_amounts,
                        strict=False,
                    )
                ]
                if len(per_unit_items) == len(component_amounts)
                else []
            )
            variable_cost_complete = (
                bool(component_amounts)
                and not missing_variable_components
                and base_selling_price > 0
            )
            var_cost_unit = (
                sum(component_amounts)
                if variable_cost_complete
                else None
            )
            var_cost_percent = (
                (var_cost_unit / selling_price * 100)
                if var_cost_unit is not None and selling_price > 0
                else None
            )
            var_cost_label = (
                "sourced"
                if all(
                    _cost_provenance(item)["label"] == "sourced"
                    for item in per_unit_items
                )
                else "estimate"
            )
            var_cost_basis = (
                "Per-unit components are expressed as a percentage of the shared "
                "base selling price and applied to each scenario's price."
                if variable_cost_complete
                else (
                    "Incomplete variable-cost inputs; missing components: "
                    + ", ".join(missing_variable_components)
                    if missing_variable_components
                    else "A positive shared base price is required to calculate variable-cost percentages."
                )
            )
            variable_cost_items = component_data
        else:
            var_cost_unit = None
            var_cost_percent = None
            var_cost_label = "not_estimated"
            var_cost_basis = (
                "Not estimated: no per-unit variable-cost benchmark was supplied; "
                "profit, contribution margin, break-even, and payback require it."
            )
            variable_cost_items = []

        reach_map = {
            "conservative": reachable_demand_conservative,
            "base": reachable_demand_base,
            "optimistic": reachable_demand_optimistic,
        }
        capacity_map = {
            "conservative": capacity_conservative,
            "base": capacity_base,
            "optimistic": capacity_optimistic,
        }
        reachable_demand = reach_map[scenario]
        monthly_capacity = capacity_map[scenario]
        within_reach_and_capacity = (
            not require_reachable_capacity
            or (
                reachable_demand is not None
                and monthly_capacity is not None
                and monthly_volume is not None
                and monthly_volume <= min(reachable_demand, monthly_capacity)
            )
        )
        volume_validation_status = "not_required"
        if require_reachable_capacity:
            if (
                reachable_demand is not None
                and monthly_capacity is not None
                and monthly_volume is not None
                and monthly_volume > min(reachable_demand, monthly_capacity)
            ):
                validation_issues.append(
                    f"{scenario.capitalize()} monthly volume exceeds reachable demand "
                    "or operating capacity."
                )
                volume_validation_status = "exceeds_reachable_demand_or_capacity"
            elif (
                reachable_demand is not None
                and monthly_capacity is not None
                and monthly_volume is not None
            ):
                volume_validation_status = "within_reachable_demand_and_capacity"
            else:
                volume_validation_status = "missing_demand_capacity_or_volume"
        scenario_has_volume = has_monthly_volume and within_reach_and_capacity
        monthly_revenue_val = (
            selling_price * monthly_volume
            if scenario_has_price and scenario_has_volume
            else None
        )
        monthly_var_costs = (
            var_cost_unit * monthly_volume
            if scenario_has_price
            and scenario_has_volume
            and var_cost_unit is not None
            else None
        )
        monthly_gross_profit = (
            monthly_revenue_val - monthly_var_costs
            if monthly_revenue_val is not None and monthly_var_costs is not None
            else None
        )
        contribution_per_unit = (
            selling_price - var_cost_unit
            if scenario_has_price and var_cost_unit is not None
            else None
        )
        gross_margin_pct = (
            (monthly_gross_profit / monthly_revenue_val) * 100.0
            if monthly_revenue_val is not None and monthly_revenue_val > 0
            and monthly_gross_profit is not None
            else None
        )
        monthly_profit = (
            monthly_gross_profit - monthly_fixed
            if monthly_gross_profit is not None and has_fixed_costs
            else None
        )
        monthly_margin_pct = (
            (monthly_profit / monthly_revenue_val) * 100.0
            if monthly_revenue_val is not None and monthly_revenue_val > 0
            and monthly_profit is not None
            else None
        )
        break_even_monthly = (
            0 if has_fixed_costs and monthly_fixed == 0
            else ceil(monthly_fixed / contribution_per_unit)
            if has_fixed_costs
            and contribution_per_unit is not None
            and contribution_per_unit > 0
            else None
        )
        break_even_daily = (
            ceil(break_even_monthly / operating_days)
            if break_even_monthly is not None
            and revenue_model != "subscription"
            else None
        )
        break_even_revenue = (
            round(break_even_monthly * selling_price, 2)
            if break_even_monthly is not None and scenario_has_price
            else None
        )

        # 24-month cash flow is only meaningful with complete scenario inputs.
        cash_flow_24m: list[dict[str, object]] = []
        cumulative: float | None = None
        min_cumulative: float | None = None
        payback_month: int | None = None
        if (
            monthly_volume is not None
            and monthly_revenue_val is not None
            and monthly_fixed is not None
            and total_investment is not None
            and var_cost_unit is not None
        ):
            cumulative = -total_investment
            min_cumulative = cumulative
            for month_idx, ramp_factor in enumerate(ramp, start=1):
                m_units = monthly_volume * ramp_factor
                m_rev = selling_price * m_units
                m_var = var_cost_unit * m_units
                m_net = m_rev - m_var - monthly_fixed
                cumulative += m_net
                if cumulative < min_cumulative:
                    min_cumulative = cumulative
                if payback_month is None and cumulative >= 0:
                    payback_month = month_idx
                cash_flow_24m.append({
                    "month": month_idx,
                    "ramp_factor": ramp_factor,
                    "units": round(m_units, 1),
                    "revenue": round(m_rev, 2),
                    "variable_costs": round(m_var, 2),
                    "fixed_costs": round(monthly_fixed, 2),
                    "net_cash_flow": round(m_net, 2),
                    "cumulative_cash_flow": round(cumulative, 2),
                })

        if payback_month is not None:
            payback_reason = (
                f"Recovered the initial investment in month {payback_month} using the "
                "24-month ramped cash-flow method."
            )
        elif not cash_flow_24m:
            payback_reason = (
                "Not calculated: complete selling-price, volume, cost, and "
                "startup-investment inputs are required."
            )
        elif monthly_profit is not None and monthly_profit <= 0:
            payback_reason = (
                "Not reached: monthly operating profit is not positive in this scenario."
            )
        else:
            payback_reason = (
                "Not reached within the modeled 24-month ramp-up and cash-flow horizon."
            )

        sensitivity: dict[str, object] = {
            "status": "unavailable",
            "reason": "Complete price, volume, fixed-cost, and investment inputs are required.",
        }
        if (
            monthly_volume is not None
            and var_cost_unit is not None
            and total_investment is not None
            and has_fixed_costs
            and scenario_has_price
        ):
            sensitivity = {
                "price_down_20": _calc_sensitivity_point(
                    price=selling_price * 0.8,
                    volume=monthly_volume,
                    variable_cost_per_unit=var_cost_unit,
                    fixed_monthly_costs=monthly_fixed,
                    operating_days=operating_days,
                ),
                "volume_down_20": _calc_sensitivity_point(
                    price=selling_price,
                    volume=monthly_volume * 0.8,
                    variable_cost_per_unit=var_cost_unit,
                    fixed_monthly_costs=monthly_fixed,
                    operating_days=operating_days,
                ),
                "rent_up_20": (
                    _calc_sensitivity_point(
                        price=selling_price,
                        volume=monthly_volume,
                        variable_cost_per_unit=var_cost_unit,
                        fixed_monthly_costs=monthly_fixed + (monthly_rent * 0.2),
                        operating_days=operating_days,
                    )
                    if any(
                        "rent" in str(item.get("category", "")).casefold()
                        for item in monthly_items
                    )
                    else {
                        "status": "unavailable",
                        "reason": "No monthly rent benchmark is available.",
                    }
                ),
            }

        margin_comparison = _benchmark_comparison(
            gross_margin_pct,
            industry_margin_range,
        )
        payback_comparison = _benchmark_comparison(
            float(payback_month) if payback_month is not None else None,
            industry_payback_range,
            not_reached=payback_month is None and bool(cash_flow_24m),
        )
        scenarios[scenario] = {
            "currency": currency,
            "unit": unit,
            "status": (
                "invalid_inputs"
                if validation_issues
                else "ready"
                if not missing_inputs
                else "insufficient_data"
            ),
            "missing_inputs": missing_inputs,
            "selling_price_base": (
                round(base_selling_price, 2) if base_selling_price > 0 else None
            ),
            "selling_price_scenario_change_percent": round(
                (price_factor - 1) * 100,
                2,
            ),
            "selling_price_evidence_id": base_price_evidence_id,
            "selling_price_url": base_price_url,
            "startup_investment": {
                "items": capex_items,
                "capex_subtotal": (
                    round(capex_subtotal, 2) if has_capex_benchmarks else None
                ),
                "working_capital_months": working_capital_months,
                "working_capital_6m": (
                    round(working_capital_6m, 2)
                    if working_capital_6m is not None
                    else None
                ),
                "contingency_rate": contingency_rate,
                "contingency": (
                    round(contingency, 2) if contingency is not None else None
                ),
                "total_investment_required": (
                    round(total_investment, 2)
                    if total_investment is not None
                    else None
                ),
                "label": "calculated" if total_investment is not None else "insufficient_data",
                "formula": (
                    f"capex_subtotal + ({working_capital_months} * monthly_fixed_costs) "
                    f"+ {contingency_rate * 100:.0f}% contingency"
                ),
            },
            "fixed_cost_items": fixed_cost_items,
            "monthly_fixed_costs": (
                round(monthly_fixed, 2) if has_fixed_costs else None
            ),
            "monthly_rent": (
                round(monthly_rent, 2)
                if any(
                    _unresolved_monthly_cost_input(item) is None
                    and "rent" in str(item.get("category", "")).casefold()
                    for item in monthly_items
                )
                else None
            ),
            "selling_price": round(selling_price, 2) if scenario_has_price else None,
            "selling_price_label": effective_price_label,
            "selling_price_basis": effective_price_basis,
            "monthly_volume": (
                round(monthly_volume, 1) if monthly_volume is not None else None
            ),
            "reachable_monthly_demand": (
                round(reachable_demand, 1)
                if reachable_demand is not None
                else None
            ),
            "monthly_capacity": (
                round(monthly_capacity, 1)
                if monthly_capacity is not None
                else None
            ),
            "volume_validation_status": volume_validation_status,
            "reachable_demand_basis": reachable_demand_basis,
            "capacity_basis": capacity_basis,
            "ramp_up_factors": list(ramp),
            "ramp_up_basis": (
                "Planning assumption: mature monthly volume ramps from 35% in month 1 "
                "to 100% in month 9; validate against launch capacity and demand."
            ),
            "monthly_volume_label": "estimate" if scenario_has_volume else "missing",
            "monthly_volume_basis": (
                volume_basis
                or (
                    "Unvalidated planning estimate; no monthly volume basis was "
                    "provided. Not customer evidence or a forecast."
                )
                if scenario_has_volume
                else "No monthly sales-volume input was provided."
            ),
            "variable_cost_per_unit": (
                round(var_cost_unit, 2) if var_cost_unit is not None else None
            ),
            "variable_cost_percent": (
                round(var_cost_percent, 2)
                if var_cost_percent is not None
                else None
            ),
            "variable_cost_label": var_cost_label,
            "variable_cost_basis": var_cost_basis,
            "variable_cost_items": variable_cost_items,
            "expected_acquisition_cost_per_new_customer": (
                round(acquisition_cost, 2)
                if acquisition_cost is not None
                else None
            ),
            "acquisition_cost_label": (
                acquisition_provenance["label"]
                if acquisition_provenance is not None
                else "not_estimated"
            ),
            "acquisition_cost_basis": (
                acquisition_provenance["basis"]
                if acquisition_provenance is not None
                else "No separate customer-acquisition-cost benchmark was supplied."
            ),
            "acquisition_cost_evidence_id": (
                acquisition_provenance["evidence_id"]
                if acquisition_provenance is not None
                else None
            ),
            "acquisition_cost_url": (
                acquisition_provenance["url"]
                if acquisition_provenance is not None
                else None
            ),
            "monthly_variable_costs": (
                round(monthly_var_costs, 2)
                if monthly_var_costs is not None
                else None
            ),
            "monthly_revenue": (
                round(monthly_revenue_val, 2)
                if monthly_revenue_val is not None
                else None
            ),
            "monthly_gross_profit": (
                round(monthly_gross_profit, 2)
                if monthly_gross_profit is not None
                else None
            ),
            "contribution_per_unit": (
                round(contribution_per_unit, 2)
                if contribution_per_unit is not None
                else None
            ),
            "gross_margin_percent": (
                round(gross_margin_pct, 2) if gross_margin_pct is not None else None
            ),
            "industry_margin_comparison": margin_comparison,
            "monthly_profit": (
                round(monthly_profit, 2) if monthly_profit is not None else None
            ),
            "monthly_margin_percent": (
                round(monthly_margin_pct, 2)
                if monthly_margin_pct is not None
                else None
            ),
            "break_even_monthly_units": break_even_monthly,
            "break_even_units_per_day": break_even_daily,
            "break_even_revenue": break_even_revenue,
            "payback_months_ramped": payback_month,
            "payback_method": "24-month ramped cash-flow recovery",
            "operating_days_per_month": operating_days,
            "operating_days_basis": operating_days_basis,
            "payback_status": "reached" if payback_month is not None else "not_reached",
            "payback_reason": payback_reason,
            "industry_payback_comparison": payback_comparison,
            "owner_pay_included": bool(owner_pay_included),
            "owner_pay_status": (
                "included" if owner_pay_included else "excluded"
            ),
            "owner_pay_basis": owner_pay_basis,
            "cash_flow_24m": cash_flow_24m,
            "peak_funding_deficit": (
                round(min(0.0, min_cumulative), 2)
                if min_cumulative is not None
                else None
            ),
            "month_24_cumulative_cash_flow": (
                round(cumulative, 2) if cumulative is not None else None
            ),
            "sensitivity": sensitivity,
        }

    return {
        "status": (
            "invalid_inputs"
            if validation_issues
            else "ready"
            if not missing_inputs
            else "insufficient_data"
        ),
        "missing_inputs": missing_inputs,
        "validation_issues": list(dict.fromkeys(validation_issues)),
        "ramp_up_basis": (
            "Planning assumption: mature monthly volume ramps from 35% in month 1 "
            "to 100% in month 9; validate against launch capacity and demand."
        ),
        "industry_benchmarks": {
            "margin": industry_margin_range,
            "payback": industry_payback_range,
        },
        "model_type": "mixed_or_other" if revenue_model in {"other", "mixed"} else revenue_model,
        "currency": currency,
        "unit": unit,
        "payback_method": "24-month ramped cash-flow recovery",
        "scenario_definitions": {
            "conservative": "Conservative: higher benchmark costs and lower price/volume.",
            "base": "Base: central benchmark costs, price, and volume.",
            "optimistic": "Optimistic: lower benchmark costs and higher price/volume.",
        },
        "benchmark_summary": {
            "total_benchmarks": total_benchmarks,
            "sourced_count": sourced_count,
            "estimate_count": estimate_count,
            "sourced_ratio": sourced_ratio,
        },
        "scenarios": scenarios,
    }


def build_owner_decision(
    scenario_model: dict[str, object],
    *,
    funds_available: float | None = None,
    founder_budget: float | None = None,
    currency: str = "INR",
    loan_annual_rate_percent: float = 11.5,
    loan_tenure_months: int = 48,
) -> dict[str, object]:
    """Rule-based GO / VALIDATE FIRST / DO NOT INVEST YET decision block."""
    scenarios = scenario_model.get("scenarios", {})
    base = scenarios.get("base", {}) if isinstance(scenarios, dict) else {}
    conservative = (
        scenarios.get("conservative", {})
        if isinstance(scenarios, dict)
        else {}
    )
    optimistic = (
        scenarios.get("optimistic", {})
        if isinstance(scenarios, dict)
        else {}
    )
    summary = scenario_model.get("benchmark_summary", {})
    sourced_ratio = float(summary.get("sourced_ratio", 0.0)) if isinstance(summary, dict) else 0.0
    missing_inputs = scenario_model.get("missing_inputs", [])
    if scenario_model.get("status") != "ready":
        missing_labels = {
            "startup_investment_benchmarks": "startup investment benchmarks",
            "monthly_fixed_cost_benchmarks": "monthly fixed-cost benchmarks",
            "selling_price": "selling price",
            "evidence_based_selling_price": "source-backed product price",
            "monthly_sales_volume_base": "monthly sales volume",
            "variable_cost_per_unit": "variable cost per unit",
        }
        reasons = [
            f"Missing required input: {missing_labels.get(str(item), str(item).replace('_', ' '))}."
            for item in missing_inputs
        ]
        reasons.extend(
            str(issue)
            for issue in scenario_model.get("validation_issues", [])
            if isinstance(issue, str)
        )
        if not reasons:
            reasons.append(
                "The financial scenario is incomplete; validate its required inputs before committing."
            )
        return {
            "status": str(scenario_model.get("status") or "insufficient_data"),
            "verdict": "VALIDATE FIRST",
            "reasons": reasons,
            "missing_inputs": missing_inputs,
            "max_commit_now": None,
            "budget_comparison": {
                "founder_budget": founder_budget,
                "funds_available": funds_available,
                "base_investment_required": None,
                "conservative_investment_required": None,
                "optimistic_investment_required": None,
                "budget_vs_base_gap": None,
                "funds_vs_base_gap": None,
                "note": "Investment comparisons require complete cost and revenue inputs.",
            },
            "staged_spending": [],
            "funding_options": {},
        }

    base_inv = float(base.get("startup_investment", {}).get("total_investment_required", 0.0))
    conservative_inv = float(
        conservative.get("startup_investment", {}).get(
            "total_investment_required",
            0.0,
        )
    )
    optimistic_inv = float(
        optimistic.get("startup_investment", {}).get(
            "total_investment_required",
            0.0,
        )
    )
    base_profit = float(base.get("monthly_profit", 0.0))
    conservative_profit = float(conservative.get("monthly_profit", 0.0))
    base_fixed = float(base.get("monthly_fixed_costs", 0.0))
    base_contrib = float(base.get("contribution_per_unit", 0.0))
    base_payback = base.get("payback_months_ramped")

    reasons: list[str] = []
    verdict = "VALIDATE FIRST"
    if base_inv <= 0 or (base_contrib <= 0 and base.get("selling_price", 0) > 0):
        verdict = "DO NOT INVEST YET"
        reasons.append("Unit contribution is non-positive or setup cost data is missing.")
    elif base_profit <= 0:
        verdict = "DO NOT INVEST YET"
        reasons.append("Base scenario shows a monthly operating loss.")
    elif funds_available is not None and funds_available < 0.5 * base_inv:
        verdict = "DO NOT INVEST YET"
        reasons.append(
            f"Available funds ({currency} {funds_available:,.0f}) cover under 50% "
            f"of base investment ({currency} {base_inv:,.0f})."
        )
    elif founder_budget is not None and founder_budget < 0.6 * base_inv:
        verdict = "DO NOT INVEST YET"
        reasons.append(
            f"Founder spending budget ({currency} {founder_budget:,.0f}) is below 60% "
            f"of base investment ({currency} {base_inv:,.0f})."
        )
    elif (
        base_profit > 0
        and isinstance(base_payback, (int, float))
        and base_payback <= 24
        and conservative_profit >= -0.15 * base_fixed
        and sourced_ratio >= 0.4
        and (funds_available is None or funds_available >= base_inv)
        and (founder_budget is None or founder_budget >= base_inv)
    ):
        verdict = "GO"
        reasons.append(
            f"Base scenario is profitable with ~{base_payback} month ramped payback, "
            f"manageable downside, and {sourced_ratio * 100:.0f}% sourced benchmarks."
        )
    else:
        verdict = "VALIDATE FIRST"
        if sourced_ratio < 0.4:
            reasons.append(
                f"Only {sourced_ratio * 100:.0f}% of cost benchmarks are sourced; verify quotes before committing."
            )
        if not isinstance(base_payback, (int, float)) or base_payback > 24:
            reasons.append(
                "Ramped payback is not reached within 24 months or is not calculable."
            )
        if conservative_profit < -0.15 * base_fixed:
            reasons.append("The conservative scenario incurs steep monthly losses.")
        if funds_available is not None and funds_available < base_inv:
            reasons.append(
                f"Available funds ({currency} {funds_available:,.0f}) fall short of "
                f"base investment ({currency} {base_inv:,.0f})."
            )
        if founder_budget is not None and founder_budget < base_inv:
            reasons.append(
                f"Founder spending budget ({currency} {founder_budget:,.0f}) is below "
                f"base investment ({currency} {base_inv:,.0f})."
            )

    # Max amount to commit now
    commit_pct = {"GO": 0.40, "VALIDATE FIRST": 0.15, "DO NOT INVEST YET": 0.05}[verdict]
    raw_commit = base_inv * commit_pct
    caps = [raw_commit]
    if funds_available is not None:
        caps.append(funds_available)
    if founder_budget is not None:
        caps.append(founder_budget)
    max_commit_now = round(max(0.0, min(caps)), 2)

    budget_comparison = {
        "founder_budget": founder_budget,
        "funds_available": funds_available,
        "base_investment_required": round(base_inv, 2),
        "conservative_investment_required": round(conservative_inv, 2),
        "optimistic_investment_required": round(optimistic_inv, 2),
        "budget_vs_base_gap": (
            round(founder_budget - base_inv, 2)
            if founder_budget is not None
            else None
        ),
        "funds_vs_base_gap": (
            round(funds_available - base_inv, 2)
            if funds_available is not None
            else None
        ),
        "note": "Founder budget is a spending limit only; not treated as initial investment.",
    }

    staged_spending = [
        {
            "stage": 1,
            "name": "Validation & Pre-Commitment",
            "share_percent": 10,
            "amount": round(base_inv * 0.10, 2),
            "purpose": "Collect vendor quotes, test offer/pricing with real target buyers, verify licences.",
            "go_test": "Written quotes within base cost range + early paid interest/LOIs.",
            "stop_test": "Actual quotes exceed the conservative cost scenario or target buyers reject the price.",
        },
        {
            "stage": 2,
            "name": "Pilot / Soft Launch",
            "share_percent": 30,
            "amount": round(base_inv * 0.30, 2),
            "purpose": "Commit core deposit/MVP build, minimum equipment, and initial marketing test.",
            "go_test": "Achieve at least 60% of break-even daily volume within 90 days.",
            "stop_test": "Volume stuck below 40% of break-even or unit margin negative after 90 days.",
        },
        {
            "stage": 3,
            "name": "Full Scale & Buffer",
            "share_percent": 60,
            "amount": round(base_inv * 0.60, 2),
            "purpose": "Complete rollout, full inventory/hiring, and hold 6-month working capital reserve.",
            "go_test": "Operating cash flow trends positive by month 6-9.",
            "stop_test": "Working capital buffer drops below 2 months of fixed costs with flat sales.",
        },
    ]

    own_amount = (
        round(min(funds_available, base_inv), 2)
        if funds_available is not None
        else None
    )
    funding_gap = (
        round(max(0.0, base_inv - own_amount), 2)
        if own_amount is not None
        else None
    )
    emi_details = (
        calculate_loan_emi(
            funding_gap,
            annual_rate_percent=loan_annual_rate_percent,
            tenure_months=loan_tenure_months,
        )
        if funding_gap is not None
        else {"principal": None, "monthly_emi": None}
    )
    funding_options = {
        "own_funds": {
            "amount": own_amount,
            "remaining_gap": funding_gap,
            "basis": (
                "Based on founder funds_available."
                if funds_available is not None
                else "Not estimated because available founder funds were not supplied."
            ),
        },
        "loan": {
            **emi_details,
            "rate_label": "estimate",
            "rate_basis": (
                f"Illustrative {loan_annual_rate_percent}% p.a. reducing-balance commercial/MSME "
                f"loan over {loan_tenure_months} months; confirm actual bank quote."
                if funding_gap is not None
                else "Loan amount and EMI not estimated because available founder funds were not supplied."
            ),
        },
        "investor": {
            "amount_needed": funding_gap,
            "basis": (
                "External equity needed to cover remaining base investment gap."
                if funding_gap is not None and funding_gap > 0
                else "No external equity required for base investment based on supplied funds."
                if funding_gap is not None
                else "Funding gap not estimated because available founder funds were not supplied."
            ),
        },
    }

    return {
        "status": "ready",
        "verdict": verdict,
        "reasons": reasons,
        "currency": currency,
        "max_commit_now": max_commit_now,
        "max_commit_rule": f"{int(commit_pct * 100)}% of base investment, capped by available funds and budget.",
        "budget_comparison": budget_comparison,
        "staged_spending": staged_spending,
        "funding_options": funding_options,
    }
