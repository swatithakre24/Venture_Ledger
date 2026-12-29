import json
import re

from app.core_logic.state import FounderIntake, Issue
from app.core_logic.checks import country_for_geography, currency_for_geography
from app.graph.common import LLMCall, call_model, node_failure_reason
from app.graph.schemas import Assumption, PlanOutput
from app.graph.state import GraphState


DEFAULT_COST_CATEGORIES_OFFLINE = [
    "rent",
    "fit-out",
    "equipment",
    "salaries",
    "licences",
    "inventory",
    "marketing",
]
DEFAULT_COST_CATEGORIES_ONLINE = [
    "salaries",
    "marketing",
    "licences",
    "equipment",
]
_COST_CATEGORY_ALIASES = {
    "fit_out": "fit-out",
    "fitout": "fit-out",
    "fit out": "fit-out",
    "licenses": "licences",
    "license": "licences",
    "licence": "licences",
    "salary": "salaries",
    "staff": "salaries",
    "staffing": "salaries",
    "ads": "marketing",
    "advertising": "marketing",
    "stock": "inventory",
    "ingredients": "inventory",
}

SYSTEM = (
    "Return a compact plan: normalized idea, concise category (2-4 plain words, "
    "no slashes or parentheses, e.g. 'specialty coffee cafe', 'restaurant POS "
    "software', 'interior design studio'), geography, city, locality, "
    "country, venture_type (online, offline, or hybrid), cost_categories_to_research "
    "(relevant items from: rent, fit-out, equipment, salaries, licences, inventory, "
    "marketing), target customer, up to three short assumptions, the primary revenue "
    "model, the unit sold, likely revenue streams, and separate query types. Classify "
    "the revenue model as subscription, transactional, services, or other; do not "
    "infer a subscription model just because the business uses software. Use other "
    "when the model is unclear or multiple models cannot be represented by one "
    "unit-economics model. Use at most three web queries, five competitor queries, "
    "and three trend keywords (each STRICTLY 1-3 words max, no city names). Do not "
    "estimate market size."
)


def _default_cost_categories(venture_type: str | None) -> list[str]:
    if venture_type == "online":
        return list(DEFAULT_COST_CATEGORIES_ONLINE)
    return list(DEFAULT_COST_CATEGORIES_OFFLINE)


def _normalize_cost_categories(
    categories: list[str],
    venture_type: str | None,
) -> list[str]:
    normalized: list[str] = []
    for raw in categories:
        item = " ".join(raw.strip().casefold().split())
        if not item:
            continue
        item = _COST_CATEGORY_ALIASES.get(item, item)
        if item not in normalized:
            normalized.append(item)
    return normalized or _default_cost_categories(venture_type)


def _apply_intake_and_location(
    plan: PlanOutput,
    intake: FounderIntake | None,
) -> PlanOutput:
    city = (intake.city.strip() if intake and intake.city else None) or plan.city
    locality = (intake.area.strip() if intake and intake.area else None) or plan.locality
    venture_type = (intake.venture_type if intake else None) or plan.venture_type
    target_customer = (
        intake.target_customer.strip()
        if intake and intake.target_customer and intake.target_customer.strip()
        else plan.target_customer
    )
    country = (
        plan.country
        or country_for_geography(plan.geography, city=city)
    )
    geography = plan.geography
    if city and city.casefold() not in geography.casefold():
        location_parts = [part for part in (locality, city, country) if part]
        geography = ", ".join(location_parts)
    currency = currency_for_geography(
        geography,
        plan.currency,
        city=city,
        country=country,
    )
    cost_categories = _normalize_cost_categories(
        plan.cost_categories_to_research,
        venture_type,
    )
    return plan.model_copy(update={
        "city": city,
        "locality": locality,
        "country": country,
        "venture_type": venture_type,
        "target_customer": target_customer,
        "geography": geography,
        "currency": currency,
        "cost_categories_to_research": cost_categories,
    })


def minimal_plan(idea: str, intake: FounderIntake | None = None) -> PlanOutput:
    normalized = " ".join(idea.split()) or "Unspecified startup idea"
    keyword = " ".join(normalized.split()[:2])
    city = intake.city.strip() if intake and intake.city else None
    locality = intake.area.strip() if intake and intake.area else None
    country = country_for_geography(city or "", city=city) or "India"
    location_parts = [part for part in (locality, city, country) if part]
    geography = ", ".join(location_parts) or "India"
    venture_type = intake.venture_type if intake else None
    return PlanOutput(
        normalized_idea=normalized,
        category="Uncategorized",
        geography=geography,
        city=city,
        locality=locality,
        country=country,
        venture_type=venture_type,
        cost_categories_to_research=_default_cost_categories(venture_type),
        currency=currency_for_geography(geography, city=city, country=country),
        target_customer=(
            intake.target_customer.strip()
            if intake and intake.target_customer and intake.target_customer.strip()
            else "Not specified"
        ),
        assumptions=[Assumption(
            id="assumption_001",
            text="The supplied idea is the intended startup concept.",
        )],
        web_queries=[f"{normalized} market demand"],
        keyword_queries=[keyword],
        competitor_queries=[
            f"{normalized} pricing",
            f"{normalized} alternatives",
        ],
    )


_SOFTWARE_SIGNAL = re.compile(
    r"\b(?:software|saas|platform|app|erp|crm|pos|api|plugin|automation|cloud|ai)\b",
    re.IGNORECASE,
)


def _is_software_venture(plan: PlanOutput) -> bool:
    if plan.venture_type in {"offline", "hybrid"}:
        return False
    combined = f"{plan.category} {plan.normalized_idea}"
    if plan.venture_type == "online":
        return bool(_SOFTWARE_SIGNAL.search(combined) or plan.revenue_model == "subscription")
    return bool(_SOFTWARE_SIGNAL.search(combined))


def _dedupe_queries(queries: list[str], limit: int = 6) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for query in queries:
        cleaned = " ".join(query.split()).strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
        if len(result) >= limit:
            break
    return result


def ensure_geography_queries(plan: PlanOutput) -> PlanOutput:
    city = (plan.city or "").strip()
    locality = (plan.locality or "").strip()
    term = plan.geography.split("(", 1)[0].split(",", 1)[0].strip()
    broad_place = city or term
    place = (
        f"{locality} {city}".strip()
        if locality and city
        else broad_place
    )

    def include_term(queries: list[str]) -> list[str]:
        if not broad_place or any(
            broad_place.casefold() in query.casefold() for query in queries
        ):
            return queries
        if not queries:
            return [broad_place]
        return [f"{queries[0]} {broad_place}", *queries[1:]]

    web_queries = include_term(plan.web_queries)
    raw_category = plan.category.strip() or " ".join(
        plan.normalized_idea.split()[:3]
    )
    # Strip parentheticals and take the cleanest slash-free phrase for search queries.
    product_term = re.sub(r"\([^)]*\)", "", raw_category).split("/", 1)[0].strip()
    if len(product_term.split()) > 5:
        product_term = " ".join(product_term.split()[:4])
    if not product_term:
        product_term = " ".join(plan.normalized_idea.split()[:3])

    if plan.venture_type == "offline":
        seed_queries = []
        for query in plan.competitor_queries[:5]:
            if broad_place and broad_place.casefold() not in query.casefold():
                query = f"{query} {broad_place}"
            seed_queries.append(query)
        defaults = [
            f"{product_term} in {place}".strip(),
            f"best {product_term} {broad_place}".strip(),
            f"{product_term} price menu {broad_place}".strip()
            if re.search(r"\b(?:cafe|coffee|restaurant|bakery|bar|food|dining|bistro)\b", product_term, re.I)
            else f"{product_term} prices {broad_place}".strip(),
            f"{product_term} reviews {broad_place}".strip(),
            f"top {product_term} near {place}".strip(),
        ]
        competitor_queries = _dedupe_queries([*defaults, *seed_queries], limit=6)
    elif plan.venture_type == "hybrid" or (
        plan.revenue_model == "services" and not _is_software_venture(plan)
    ):
        seed_queries = []
        for query in plan.competitor_queries[:5]:
            if broad_place and broad_place.casefold() not in query.casefold():
                query = f"{query} {broad_place}"
            seed_queries.append(query)
        defaults = [
            f"{product_term} in {place}".strip(),
            f"best {product_term} {broad_place}".strip(),
            f"{product_term} pricing {broad_place}".strip(),
            f"{product_term} reviews {broad_place}".strip(),
            f"{product_term} alternatives {broad_place}".strip(),
        ]
        competitor_queries = _dedupe_queries([*seed_queries, *defaults], limit=6)
    elif not _is_software_venture(plan):
        seed_queries = []
        for query in plan.competitor_queries[:5]:
            if broad_place and broad_place.casefold() not in query.casefold():
                query = f"{query} {broad_place}"
            seed_queries.append(query)
        defaults = [
            f"{product_term} in {place}".strip(),
            f"best {product_term} {broad_place}".strip(),
            f"{product_term} pricing {broad_place}".strip(),
            f"{product_term} reviews {broad_place}".strip(),
            f"{product_term} alternatives {broad_place}".strip(),
        ]
        competitor_queries = _dedupe_queries([*seed_queries, *defaults], limit=6)
    else:
        category_words = {
            word.casefold()
            for word in re.findall(r"[A-Za-z0-9]+", product_term)
            if word.casefold() not in {"and", "for", "of", "the"}
        }

        def has_search_signal(query: str) -> bool:
            return bool(re.search(r"\b(?:software|saas|platform|app|pricing)\b", query, re.I))

        def is_alternatives_query(query: str) -> bool:
            return bool(re.search(r"\balternatives?\b", query, re.I))

        competitor_queries = []
        alternatives_added = False
        for query in plan.competitor_queries[:5] or [product_term]:
            if is_alternatives_query(query):
                if alternatives_added:
                    query = re.sub(r"\balternatives?\b", "software", query, flags=re.I)
                else:
                    alternatives_added = True
            if term and term.casefold() not in query.casefold():
                query = f"{query} {term}"
            query_words = {
                word.casefold() for word in re.findall(r"[A-Za-z0-9]+", query)
            }
            missing_product_words = [
                word for word in re.findall(r"[A-Za-z0-9]+", product_term)
                if word.casefold() in category_words
                and word.casefold() not in query_words
            ]
            if missing_product_words:
                query = f"{' '.join(missing_product_words)} {query}"
            if not is_alternatives_query(query) and not has_search_signal(query):
                query = f"{query} software"
            competitor_queries.append(query.strip())

        def qualified(query: str) -> bool:
            words = {
                word.casefold() for word in re.findall(r"[A-Za-z0-9]+", query)
            }
            return (
                category_words.issubset(words)
                and (not term or term.casefold() in query.casefold())
                and has_search_signal(query)
            )

        if len(competitor_queries) < 5 and not any(
            "local vendor" in query.casefold()
            for query in competitor_queries
        ):
            local_vendor_query = (
                f"{product_term} local vendors {term}"
                if has_search_signal(product_term)
                else f"{product_term} software local vendors {term}"
            )
            competitor_queries.append(local_vendor_query.strip())

        signal_order = (
            ("pricing", "platform", "software")
            if has_search_signal(product_term)
            else ("software", "pricing", "platform")
        )
        for signal in signal_order:
            if sum(qualified(query) for query in competitor_queries) >= 2:
                break
            query = f"{product_term} {signal} {term}".strip()
            if query.casefold() not in {item.casefold() for item in competitor_queries}:
                competitor_queries.append(query)

        while sum(qualified(query) for query in competitor_queries) < 2:
            signal = "pricing" if any(
                "software" in query.casefold() for query in competitor_queries
            ) else "software"
            competitor_queries.append(f"{product_term} {signal} {term}".strip())
        competitor_queries = competitor_queries[:5]

    resolved_country = plan.country or country_for_geography(
        plan.geography,
        city=plan.city,
    )
    return plan.model_copy(update={
        "country": resolved_country,
        "currency": currency_for_geography(
            plan.geography,
            plan.currency,
            city=plan.city,
            country=resolved_country,
        ),
        "web_queries": web_queries,
        "competitor_queries": competitor_queries,
    })


async def planner_node(state: GraphState, llm_call: LLMCall) -> dict[str, object]:
    idea = state.get("idea", "")
    intake = state.get("intake")
    try:
        user_prompt = f"Create a plan for this startup idea:\n{idea}"
        if intake is not None:
            intake_data = intake.model_dump(exclude_none=True)
            if intake_data:
                user_prompt += (
                    "\nFounder-provided intake JSON:\n"
                    + json.dumps(intake_data, ensure_ascii=False)
                )
        plan = await call_model(
            llm_call,
            PlanOutput,
            SYSTEM,
            user_prompt,
        )
        plan = _apply_intake_and_location(plan, intake)
        if not plan.web_queries:
            plan = plan.model_copy(update={"web_queries": [plan.normalized_idea]})
        if not plan.keyword_queries:
            keyword = " ".join(plan.normalized_idea.split()[:2]) or "startup"
            plan = plan.model_copy(update={"keyword_queries": [keyword]})
        if not plan.competitor_queries:
            plan = plan.model_copy(update={
                "competitor_queries": [f"{plan.category} alternatives"]
            })
        plan = ensure_geography_queries(plan)
        plan = plan.model_copy(update={
            "assumptions": plan.assumptions[:3],
            "web_queries": plan.web_queries[:3],
            "keyword_queries": plan.keyword_queries[:3],
            "competitor_queries": plan.competitor_queries[:5],
        })
        return {"plan": plan, "node_status": {"planner": "ok"}}
    except Exception as exc:
        reason = node_failure_reason("planner", exc)
        plan = ensure_geography_queries(minimal_plan(idea, intake))
        return {
            "plan": plan,
            "node_status": {"planner": "degraded"},
            "node_reasons": {"planner": reason},
            "issues": [Issue(
                target_node="planner",
                severity="warning",
                message=f"Minimal plan used ({reason}).",
            )],
        }
