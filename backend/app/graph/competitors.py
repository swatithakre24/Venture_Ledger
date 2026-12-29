from collections.abc import Awaitable, Callable
import re
from urllib.parse import urlparse

from app.core.config import settings
from app.core_logic.checks import country_for_geography, evidence_supports_text
from app.core_logic.state import Evidence, Issue
from app.graph.common import (
    LLMCall,
    ToolSet,
    call_model,
    node_failure_reason,
    tool_failure_issues,
)
from app.graph.schemas import Competitor, CompetitorsOutput, PlanOutput
from app.graph.state import GraphState
from app.llm_budget import prompt_user_text
from app.tools import gather_evidence


SYSTEM = (
    "Extract EVERY real named business competing for this target customer from the "
    "supplied successful evidence, including list articles, directories, reviews, "
    "comparison pages, and official sites. Do not invent names, URLs, locations, "
    "prices, strengths, weaknesses, or gaps. Cite exact evidence_ids for every "
    "entry. A direct competitor must serve the same customer with a similar "
    "product. Classify each business with competitor_type: "
    "'direct' (offers the same core product/service to the same customer), "
    "'substitute' (different format solving the same customer need, e.g. delivery "
    "aggregators, coworking passes, spreadsheets, agencies), or "
    "'adjacent' (related platform, marketplace, or overlapping player). "
    "and marketplaces are not direct competitors for a different core product. "
    "Keep and label substitutes and adjacent players instead of dropping them. "
    "Set is_relevant=false ONLY for completely unrelated industries, and explain "
    "why in relevance_reason citing evidence. "
    "Target 5 to 8 direct competitors plus 2 to 4 substitute/adjacent players "
    "(at most 12 entries total); never pad with invented names. Keep every text "
    "field concise (1 short sentence/phrase). For each competitor, provide location, "
    "price_range, positioning, 1-2 short strengths, 1-2 short weaknesses, gap, and "
    "supporting evidence_ids when stated in the evidence. Also return "
    "winning_comparison (1-2 sentences on where this venture can win) and 2-4 "
    "short where_to_win bullets grounded in the evidence. Leave searched_queries "
    "and search_summary empty (populated in code)."
)

_DELIVERY_MARKETPLACE = re.compile(
    r"\b(?:food|meal|restaurant)\s+(?:delivery|ordering)\s+"
    r"(?:marketplace|platform|app|aggregator)\b"
    r"|\b(?:delivery|food delivery)\s+(?:marketplace|platform|app|aggregator)\b"
    r"|\bmarketplace\s+(?:for|connecting)\s+(?:restaurants|diners|consumers)\b",
    re.IGNORECASE,
)
_WORKSPACE_ALTERNATIVE = re.compile(
    r"\b(?:cowork(?:ing)?|workspace|day pass|study space|work space)\b",
    re.IGNORECASE,
)
_SOFTWARE_AGENCY = re.compile(
    r"\b(?:software|web|app|it)\s+development\s+"
    r"(?:company|agency|service|services|firm)\b"
    r"|\b(?:software|it)\s+(?:consultancy|consulting firm)\b",
    re.IGNORECASE,
)
_GENERIC_PRODUCT_TERMS = {
    "ai", "and", "app", "apps", "business", "businesses", "company",
    "companies", "customer", "customers", "digital", "for", "india",
    "indian", "local", "market", "online", "platform", "product",
    "products", "service", "services", "solution", "solutions", "startup",
    "startups", "system", "systems", "technology", "tool", "tools",
    "software", "saas", "the", "to",
}
_LIST_TITLE = re.compile(
    r"\b(?:best|top(?:\s+\d+)?|list(?:-of)?|comparison|compare|alternatives|guide|reviews?)\b"
    r"|\bvs\.?\b",
    re.IGNORECASE,
)
_ARTICLE_PATH = re.compile(
    r"/(?:blog|blogs|article|articles|news|stories|guide|guides|insights)(?:/|[-.]|$)",
    re.IGNORECASE,
)
_PRODUCT_PATH = re.compile(
    r"/(?:pricing|product|products|features|menu|services)(?:/|[-.]|$)",
    re.IGNORECASE,
)
_DIRECTORY_HOST = re.compile(
    r"(?:zomato|swiggy|tripadvisor|yelp|g2|capterra|trustpilot|clutch|justdial|"
    r"magicpin|lbb|dineout|google|reddit|quora|medium|goodfirms|softwareadvice)\.",
    re.IGNORECASE,
)
_PRICE_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_REGION_CUES = {
    "india": re.compile(r"\b(?:india|indian|inr|pune|mumbai|bengaluru|bangalore|delhi|hyderabad|chennai|kolkata)\b|₹|\brupees?\b", re.IGNORECASE),
    "united states": re.compile(
        r"\b(?:united states|u\.?s\.?a?\.?|american|usd|new york|san francisco|austin|seattle|chicago|boston)\b|\$",
        re.IGNORECASE,
    ),
    "united kingdom": re.compile(
        r"\b(?:united kingdom|british|gbp|london|manchester|edinburgh)\b|£",
        re.IGNORECASE,
    ),
    "united arab emirates": re.compile(
        r"\b(?:uae|united arab emirates|dubai|abu dhabi|aed)\b",
        re.IGNORECASE,
    ),
    "singapore": re.compile(r"\b(?:singapore|sgd)\b", re.IGNORECASE),
}


def _candidate_sentences(name: str, item: Evidence) -> list[str]:
    snippet = item.snippet or ""
    sentences = re.split(r"(?<=[.!?])\s+|\n+|\s*[|;]\s*", snippet)
    matched = [
        sentence for sentence in sentences
        if name.casefold() in sentence.casefold()
    ]
    return matched or [snippet]


def _support_class(name: str, item: Evidence) -> str:
    url = item.url or ""
    parsed = urlparse(url)
    host = re.sub(r"[^a-z0-9]", "", parsed.hostname or "")
    name_parts = [
        re.sub(r"[^a-z0-9]", "", part)
        for part in re.findall(r"[A-Za-z0-9]+", name.casefold())
    ]
    domain_match = any(
        len(part) >= 4 and part in host
        for part in name_parts
    )
    path = parsed.path.casefold()
    title = (item.snippet or "").splitlines()[0][:240]
    if _LIST_TITLE.search(f"{title} {path}"):
        return "third_party_list"
    if domain_match and (
        path in {"", "/"} or _PRODUCT_PATH.search(path)
    ):
        return "official_or_product_page"
    if _ARTICLE_PATH.search(path):
        return "article"
    return "other"


def _support_rank(support_class: str) -> int:
    return {
        "official_or_product_page": 0,
        "third_party_list": 1,
        "article": 2,
        "other": 3,
    }[support_class]


def _url_read_rank(url: str, snippet: str) -> tuple[int, str]:
    parsed = urlparse(url)
    path = parsed.path.casefold()
    host = (parsed.hostname or "").casefold()
    text = f"{path} {snippet[:240]}"
    if _LIST_TITLE.search(text) or _DIRECTORY_HOST.search(host):
        return (0, url)
    if _PRODUCT_PATH.search(path):
        return (1, url)
    return (2, url)


def _select_urls_to_read(
    search_evidence: list[Evidence],
    *,
    already_read: set[str],
    limit: int,
) -> list[tuple[str, str]]:
    url_info: dict[str, tuple[str, str]] = {}
    for item in search_evidence:
        if item.status != "ok" or not item.url:
            continue
        if item.url in already_read or item.url in url_info:
            continue
        url_info[item.url] = (item.query, item.snippet or "")
    ranked = sorted(
        url_info.items(),
        key=lambda pair: _url_read_rank(pair[0], pair[1][1]),
    )
    return [(url, query) for url, (query, _snippet) in ranked[:limit]]


def _region_note(text: str, plan: PlanOutput) -> str:
    resolved_country = (
        plan.country
        or country_for_geography(plan.geography, city=plan.city)
    )
    target_key = (resolved_country or plan.geography).strip().casefold()
    target_pattern = _REGION_CUES.get(target_key)
    city = (plan.city or "").strip()
    if city and city.casefold() in text.casefold():
        label = f"{city}, {resolved_country}" if resolved_country else city
        return f"region confirmed ({label})"
    if target_pattern is not None and target_pattern.search(text):
        return f"region confirmed ({resolved_country or plan.geography})"
    if target_key and any(
        region != target_key and pattern.search(text)
        for region, pattern in _REGION_CUES.items()
    ):
        return "outside target region"
    return "region not confirmed"


def _attribute_supported(text: str, supporting: list[Evidence], supporting_ids: list[str]) -> bool:
    if not text or not text.strip():
        return False
    source_text = " ".join(f"{item.url or ''} {item.snippet}" for item in supporting)
    normalized = " ".join(text.casefold().split())
    normalized_sources = " ".join(source_text.casefold().split())
    return (
        bool(normalized and normalized in normalized_sources)
        or evidence_supports_text(text, supporting, supporting_ids)
    )


def _price_supported(text: str, supporting: list[Evidence], supporting_ids: list[str]) -> bool:
    if _attribute_supported(text, supporting, supporting_ids):
        return True
    source_text = " ".join(item.snippet for item in supporting)
    source_nums = {
        match.group(0).replace(",", "")
        for match in _PRICE_NUMBER.finditer(source_text)
    }
    claim_nums = [
        match.group(0).replace(",", "")
        for match in _PRICE_NUMBER.finditer(text)
    ]
    return bool(claim_nums) and all(num in source_nums for num in claim_nums)


def _location_supported(text: str, supporting: list[Evidence]) -> bool:
    if not text or not text.strip():
        return False
    source_text = " ".join(f"{item.url or ''} {item.snippet}" for item in supporting).casefold()
    words = [
        token for token in re.findall(r"[a-z0-9]+", text.casefold())
        if len(token) >= 3 and token not in {"near", "road", "lane", "area", "main", "street"}
    ]
    return bool(words) and any(word in source_text for word in words)


def _normalized_terms(text: str) -> set[str]:
    tokens = set()
    for token in re.findall(r"[a-z0-9]+", text.casefold()):
        if token.endswith("ies") and len(token) > 4:
            token = token[:-3] + "y"
        elif token.endswith("s") and len(token) > 4 and not token.endswith("ss"):
            token = token[:-1]
        tokens.add(token)
    return tokens


def _plan_product_terms(plan: PlanOutput) -> set[str]:
    text = plan.category.strip() or plan.normalized_idea
    return {
        token
        for token in _normalized_terms(text)
        if len(token) > 2 and token not in _GENERIC_PRODUCT_TERMS
    }


def _verified_competitors(
    candidates: list[Competitor],
    evidence: list[Evidence],
    plan: PlanOutput,
    limitations: list[str] | None = None,
) -> list[Competitor]:
    successful = [
        item for item in evidence
        if item.status == "ok"
    ]
    successful_by_id = {item.id: item for item in successful}
    verified: list[Competitor] = []
    seen_names: set[str] = set()
    is_marketplace_venture = bool(
        _DELIVERY_MARKETPLACE.search(f"{plan.category} {plan.normalized_idea}")
    )

    for candidate in candidates:
        clean_name = " ".join(candidate.name.split()).strip()
        if not clean_name:
            continue
        key = clean_name.casefold()
        if key in seen_names:
            continue

        # Model relevance judgment: drop only candidates the model explicitly
        # marks unrelated (not substitutes/adjacent players).
        if not candidate.is_relevant:
            if limitations is not None:
                reason = candidate.relevance_reason.strip() or "unrelated industry"
                limitations.append(
                    f"Competitor relevance drop: {clean_name!r}: {reason}"
                )
            continue

        # Keep the check that the business name actually appears in a successful source.
        supporting = [
            item for item in successful
            if key in f"{item.snippet} {item.url or ''}".casefold()
        ]
        if not supporting:
            if limitations is not None:
                limitations.append(
                    f"Competitor candidate {clean_name!r} dropped: "
                    "no successful evidence mentions its name."
                )
            continue

        descriptions = " ".join(
            sentence
            for item in supporting
            for sentence in _candidate_sentences(clean_name, item)
        )
        competitor_type = candidate.competitor_type
        relevance_reason = candidate.relevance_reason.strip()
        software_venture = bool(re.search(
            r"\b(?:software|saas|platform|app|pos)\b",
            f"{plan.category} {plan.normalized_idea}",
            re.IGNORECASE,
        ))
        food_service_venture = bool(re.search(
            r"\b(?:cafe|cafes|restaurant|restaurants|food service|dining)\b",
            f"{plan.category} {plan.normalized_idea}",
            re.IGNORECASE,
        ))
        if software_venture and _SOFTWARE_AGENCY.search(descriptions):
            if limitations is not None:
                limitations.append(
                    f"Competitor relevance drop: {clean_name!r}: evidence identifies "
                    "an agency or service provider, not a competing software product."
                )
            continue
        is_delivery_marketplace = bool(_DELIVERY_MARKETPLACE.search(descriptions))
        if (
            not is_marketplace_venture
            and software_venture
            and competitor_type == "direct"
            and is_delivery_marketplace
        ):
            if limitations is not None:
                limitations.append(
                    f"Competitor relevance drop: {clean_name!r}: a delivery "
                    "marketplace does not offer the same core product."
                )
            continue
        if (
            not is_marketplace_venture
            and food_service_venture
            and competitor_type == "direct"
            and is_delivery_marketplace
        ):
            competitor_type = "adjacent"
            relevance_reason = (
                "Food-delivery marketplace is an adjacent ordering and distribution option."
            )

        product_terms = _plan_product_terms(plan)
        description_terms = _normalized_terms(descriptions)
        matched_terms = product_terms & description_terms
        if competitor_type != "direct":
            customer_terms = {
                token
                for token in _normalized_terms(plan.target_customer)
                if len(token) > 2 and token not in _GENERIC_PRODUCT_TERMS
            }
            matched_terms = customer_terms & description_terms
            product_terms = customer_terms
        explicit_workspace_substitute = (
            competitor_type == "substitute"
            and bool(re.search(
                r"\b(?:remote workers?|students?|freelancers?|people who study|"
                r"cowork(?:ing)?|workspace)\b",
                f"{plan.target_customer} {plan.normalized_idea}",
                re.IGNORECASE,
            ))
            and bool(_WORKSPACE_ALTERNATIVE.search(descriptions))
        )
        relevant_food_marketplace = (
            competitor_type == "adjacent"
            and is_delivery_marketplace
            and food_service_venture
        )
        required_terms = min(
            settings.COMPETITOR_RELEVANCE_MIN_SHARED_TERMS,
            len(product_terms),
        )
        if (
            len(matched_terms) < required_terms
            and not explicit_workspace_substitute
            and not relevant_food_marketplace
        ):
            if limitations is not None:
                limitations.append(
                    f"Competitor relevance drop: {clean_name!r}: evidence does not "
                    "match the plan key terms for the competing product."
                )
            continue

        seen_names.add(key)

        region_text = " ".join(
            f"{item.snippet} {item.url or ''}" for item in supporting
        )
        classified = [
            (item, _support_class(clean_name, item))
            for item in supporting
        ]
        best_item, best_class = min(
            classified,
            key=lambda pair: _support_rank(pair[1]),
        )
        supporting_ids = list(dict.fromkeys(item.id for item in supporting))
        cited_ids = [
            evidence_id for evidence_id in candidate.evidence_ids
            if evidence_id in supporting_ids
        ]
        final_ids = cited_ids or supporting_ids
        if candidate.evidence_ids and not cited_ids and limitations is not None:
            limitations.append(
                f"Competitor {clean_name!r} cited non-matching evidence ids; "
                "linked to successful evidence containing its name."
            )
        # Keep only valid cited sources for attribute checks if possible.
        attr_sources = [successful_by_id[eid] for eid in final_ids if eid in successful_by_id] or supporting

        strengths = [
            text for text in candidate.strengths
            if _attribute_supported(text, attr_sources, final_ids)
        ]
        weaknesses = [
            text for text in candidate.weaknesses
            if _attribute_supported(text, attr_sources, final_ids)
        ]
        gap = candidate.gap if _attribute_supported(candidate.gap, attr_sources, final_ids) else ""
        pricing = (
            candidate.pricing_text
            if candidate.pricing_text and _price_supported(candidate.pricing_text, attr_sources, final_ids)
            else None
        )
        price_range = (
            candidate.price_range
            if candidate.price_range and _price_supported(candidate.price_range, attr_sources, final_ids)
            else pricing
        )
        positioning = (
            candidate.positioning
            if candidate.positioning and _attribute_supported(candidate.positioning, attr_sources, final_ids)
            else None
        )
        location = (
            candidate.location
            if candidate.location and _location_supported(candidate.location, attr_sources)
            else None
        )
        if (
            len(strengths) != len(candidate.strengths)
            or len(weaknesses) != len(candidate.weaknesses)
            or (candidate.gap and not gap)
            or (candidate.pricing_text and not pricing)
        ) and limitations is not None:
            limitations.append(
                f"Unsupported product details for {clean_name!r} were withheld; "
                "the source only supports verified fields."
            )

        verified.append(candidate.model_copy(update={
            "name": clean_name,
            "competitor_type": competitor_type,
            "evidence_ids": final_ids,
            "region_note": _region_note(region_text, plan),
            "support_class": best_class,
            "supporting_url": best_item.url,
            "url": candidate.url or best_item.url,
            "location": location,
            "price_range": price_range,
            "pricing_text": pricing,
            "positioning": positioning,
            "strengths": strengths[:2],
            "weaknesses": weaknesses[:2],
            "gap": gap,
            "relevance_reason": relevance_reason,
            "is_relevant": True,
        }))
    return verified


def _select_balanced_competitors(competitors: list[Competitor]) -> list[Competitor]:
    direct = [item for item in competitors if item.competitor_type == "direct"]
    others = [item for item in competitors if item.competitor_type != "direct"]
    direct.sort(key=lambda item: _support_rank(item.support_class))
    others.sort(key=lambda item: _support_rank(item.support_class))
    return [
        *direct[: settings.COMPETITOR_MAX_DIRECT],
        *others[: settings.COMPETITOR_MAX_OTHER],
    ]


def _merge_competitor_lists(
    first: list[Competitor],
    second: list[Competitor],
) -> list[Competitor]:
    merged: dict[str, Competitor] = {}
    for item in [*first, *second]:
        key = " ".join(item.name.split()).casefold()
        if key not in merged:
            merged[key] = item
            continue
        existing = merged[key]
        merged[key] = existing.model_copy(update={
            "competitor_type": (
                existing.competitor_type
                if existing.competitor_type == "direct"
                else item.competitor_type
            ),
            "location": existing.location or item.location,
            "price_range": existing.price_range or item.price_range,
            "pricing_text": existing.pricing_text or item.pricing_text,
            "positioning": existing.positioning or item.positioning,
            "strengths": list(dict.fromkeys([*existing.strengths, *item.strengths]))[:2],
            "weaknesses": list(dict.fromkeys([*existing.weaknesses, *item.weaknesses]))[:2],
            "gap": existing.gap or item.gap,
            "relevance_reason": existing.relevance_reason or item.relevance_reason,
            "supporting_url": (
                existing.supporting_url
                if _support_rank(existing.support_class) <= _support_rank(item.support_class)
                else item.supporting_url
            ),
            "support_class": (
                existing.support_class
                if _support_rank(existing.support_class) <= _support_rank(item.support_class)
                else item.support_class
            ),
            "evidence_ids": list(dict.fromkeys([*existing.evidence_ids, *item.evidence_ids])),
        })
    return list(merged.values())


def _round2_queries(
    existing: list[Competitor],
    plan: PlanOutput,
    already_searched: list[str],
    limit: int,
) -> list[str]:
    if limit <= 0:
        return []
    category = plan.category.strip() or plan.normalized_idea
    city = (plan.city or "").strip()
    locality = (plan.locality or "").strip()
    broad_place = city or plan.geography.split("(", 1)[0].split(",", 1)[0].strip()
    place = f"{locality} {city}".strip() if locality and city else broad_place
    seen = {q.casefold() for q in already_searched}
    candidates: list[str] = []

    if plan.venture_type == "offline":
        candidates.extend([
            f"top 10 {category} {broad_place}".strip(),
            f"{category} near {place} reviews".strip(),
            f"popular {category} {broad_place} menu price".strip()
            if re.search(r"\b(?:cafe|coffee|restaurant|bakery|bar|food|dining|bistro)\b", category, re.I)
            else f"popular {category} {broad_place} prices".strip(),
            f"best coworking friendly {category} {broad_place}".strip()
            if "cowork" in plan.normalized_idea.casefold()
            else f"best rated {category} {place}".strip(),
        ])
    elif plan.revenue_model == "services" or plan.venture_type == "hybrid":
        candidates.extend([
            f"top {category} providers {place}".strip(),
            f"{category} comparison reviews {broad_place}".strip(),
            f"{category} pricing {broad_place}".strip(),
        ])
    else:
        candidates.extend([
            f"best {category} comparison {broad_place}".strip(),
            f"{category} competitors pricing {broad_place}".strip(),
            f"top {category} alternatives {broad_place}".strip(),
        ])
    if existing:
        candidates.insert(0, f"{existing[0].name} pricing {broad_place}".strip())

    chosen: list[str] = []
    for query in candidates:
        if query and query.casefold() not in seen:
            seen.add(query.casefold())
            chosen.append(query)
        if len(chosen) >= limit:
            break
    return chosen


async def _follow_up_relevance_search(
    candidates: list[Competitor],
    plan: PlanOutput,
    search: Callable[..., Awaitable[list[Evidence]]],
    *,
    retry_count: int,
    initial_search_count: int,
    already_searched: list[str] | None = None,
) -> list[Evidence]:
    direct_count = sum(item.competitor_type == "direct" for item in candidates)
    remaining = max(
        0,
        settings.COMPETITOR_SEARCH_CALL_LIMIT - initial_search_count,
    )
    if direct_count >= settings.COMPETITOR_DIRECT_TARGET or remaining == 0:
        return []
    queries = _round2_queries(
        candidates,
        plan,
        already_searched or list(plan.competitor_queries),
        min(remaining, 4),
    )
    if not queries:
        return []
    return await gather_evidence(
        [search(query) for query in queries],
        id_prefix=f"cmp_r2_s{retry_count}_",
    )


async def competitors_node(
    state: GraphState,
    llm_call: LLMCall,
    tools: ToolSet,
) -> dict[str, object]:
    plan: PlanOutput = state["plan"]
    retry_count = state.get("retry_count", 0)
    search_prefix = f"cmp_r{retry_count}_"
    search_evidence: list[Evidence] = []
    read_evidence: list[Evidence] = []
    issues: list[Issue] = []
    searched_queries: list[str] = []
    read_urls: set[str] = set()
    try:
        initial_search_limit = min(
            6,
            max(1, settings.COMPETITOR_SEARCH_CALL_LIMIT - 2),
        )
        round1_queries = list(plan.competitor_queries[:initial_search_limit])
        searched_queries.extend(round1_queries)
        calls: list[Awaitable[list[Evidence]]] = [
            tools["web_search"](query)
            for query in round1_queries
        ]
        search_evidence = await gather_evidence(calls, id_prefix=search_prefix)

        round1_urls = _select_urls_to_read(
            search_evidence,
            already_read=read_urls,
            limit=settings.COMPETITOR_READ_URL_LIMIT,
        )
        read_urls.update(url for url, _query in round1_urls)
        read_calls = [
            tools["read_url"](url, query=query)
            for url, query in round1_urls
        ]
        read_evidence = await gather_evidence(
            read_calls,
            id_prefix=f"cmp_read_r{retry_count}_",
        )
        evidence = [*search_evidence, *read_evidence]
        issues.extend(tool_failure_issues("competitors", evidence))

        system_prompt = (
            f"{SYSTEM}\n"
            f"Product category: {plan.category}\n"
            f"Target customer: {plan.target_customer}\n"
            f"Venture type: {plan.venture_type or 'unspecified'}\n"
            f"Location: {plan.locality or ''} {plan.city or plan.geography}".strip()
        )
        limitations: list[str] = []
        output = await call_model(
            llm_call,
            CompetitorsOutput,
            system_prompt,
            prompt_user_text(
                "Extract all real named direct, substitute, and adjacent competitors "
                "from the evidence (including list articles). Provide location, "
                "price_range, positioning, strengths, weaknesses, and where to win.",
                upstream={
                    "normalized_idea": plan.normalized_idea,
                    "category": plan.category,
                    "venture_type": plan.venture_type,
                    "geography": plan.geography,
                    "city": plan.city,
                    "locality": plan.locality,
                    "country": plan.country,
                    "target_customer": plan.target_customer,
                },
                evidence=[item for item in evidence if item.status == "ok"],
                keywords=[*round1_queries, plan.category, plan.city or plan.geography],
            ),
        )
        verified_r1 = _verified_competitors(
            output.competitors,
            evidence,
            plan,
            limitations,
        )
        winning_comparison = output.winning_comparison
        where_to_win = list(output.where_to_win)

        direct_r1 = sum(item.competitor_type == "direct" for item in verified_r1)
        remaining_search = max(
            0,
            settings.COMPETITOR_SEARCH_CALL_LIMIT - len(searched_queries),
        )
        competitors = verified_r1

        # Round 2: if fewer than target direct competitors survived, run new
        # searches, read unread URLs (prioritizing lists), AND extract again.
        if direct_r1 < settings.COMPETITOR_DIRECT_TARGET and remaining_search > 0:
            r2_queries = _round2_queries(
                verified_r1,
                plan,
                searched_queries,
                min(remaining_search, 4),
            )
            if r2_queries:
                searched_queries.extend(r2_queries)
                r2_search = await gather_evidence(
                    [tools["web_search"](query) for query in r2_queries],
                    id_prefix=f"cmp_r2_s{retry_count}_",
                )
                r2_urls = _select_urls_to_read(
                    r2_search,
                    already_read=read_urls,
                    limit=settings.COMPETITOR_ROUND2_READ_URL_LIMIT,
                )
                read_urls.update(url for url, _query in r2_urls)
                r2_read = await gather_evidence(
                    [tools["read_url"](url, query=query) for url, query in r2_urls],
                    id_prefix=f"cmp_r2_read_{retry_count}_",
                )
                r2_evidence = [*r2_search, *r2_read]
                evidence.extend(r2_evidence)
                read_evidence.extend(r2_read)
                issues.extend(tool_failure_issues("competitors", r2_evidence))

                r2_output = await call_model(
                    llm_call,
                    CompetitorsOutput,
                    system_prompt,
                    prompt_user_text(
                        "Second-round extraction: extract additional real named direct, "
                        "substitute, and adjacent competitors from the new evidence, "
                        "especially list articles and reviews. Do not invent names.",
                        upstream={
                            "normalized_idea": plan.normalized_idea,
                            "category": plan.category,
                            "venture_type": plan.venture_type,
                            "geography": plan.geography,
                            "city": plan.city,
                            "locality": plan.locality,
                            "target_customer": plan.target_customer,
                            "already_found": [item.name for item in verified_r1],
                        },
                        evidence=[item for item in r2_evidence if item.status == "ok"]
                        or [item for item in evidence if item.status == "ok"],
                        keywords=[*r2_queries, plan.category, plan.city or plan.geography],
                    ),
                )
                r2_limitations: list[str] = []
                verified_r2 = _verified_competitors(
                    r2_output.competitors,
                    evidence,
                    plan,
                    r2_limitations,
                )
                limitations.extend(r2_limitations)
                competitors = _merge_competitor_lists(verified_r1, verified_r2)
                if not winning_comparison and r2_output.winning_comparison:
                    winning_comparison = r2_output.winning_comparison
                if r2_output.where_to_win:
                    where_to_win = list(
                        dict.fromkeys([*where_to_win, *r2_output.where_to_win])
                    )[:5]

        competitors = _select_balanced_competitors(competitors)
        direct_count = sum(item.competitor_type == "direct" for item in competitors)
        other_count = len(competitors) - direct_count
        search_summary = (
            f"Verified {direct_count} direct and {other_count} substitute/adjacent "
            f"competitor(s) after {len(searched_queries)} search(es) and reading "
            f"{len(read_urls)} URL(s)."
        )
        if direct_count < settings.COMPETITOR_DIRECT_TARGET:
            query_list = "; ".join(searched_queries)
            shortfall_note = (
                f"Only {len(competitors)} relevant competitor(s) remained after "
                "verification. "
                f"Fewer than {settings.COMPETITOR_DIRECT_TARGET} direct competitors "
                f"survived ({direct_count} direct, {other_count} other). "
                f"Searched queries: {query_list}. No candidates were padded."
            )
            search_summary = f"{search_summary} {shortfall_note}"
            limitations.append(shortfall_note)

        issues.extend(
            Issue(target_node="competitors", severity="warning", message=item)
            for item in dict.fromkeys(limitations)
        )
        return {
            "evidence": evidence,
            "competitors": competitors,
            "competitor_comparison": winning_comparison,
            "competitor_where_to_win": where_to_win[:5],
            "competitor_search_summary": search_summary,
            "competitor_searched_queries": searched_queries,
            "node_status": {"competitors": "ok"},
            "node_reasons": {},
            "issues": issues,
        }
    except Exception as exc:
        reason = node_failure_reason("competitors", exc)
        return {
            "evidence": [*search_evidence, *read_evidence],
            "competitors": [],
            "competitor_comparison": "",
            "competitor_where_to_win": [],
            "competitor_search_summary": (
                f"Competitor analysis degraded ({reason}). "
                f"Searched queries: {'; '.join(searched_queries)}."
                if searched_queries
                else f"Competitor analysis degraded ({reason})."
            ),
            "competitor_searched_queries": searched_queries,
            "node_status": {"competitors": "degraded"},
            "node_reasons": {"competitors": reason},
            "issues": [Issue(
                target_node="competitors",
                severity="warning",
                message=f"Competitor analysis degraded ({reason}).",
            )],
        }
