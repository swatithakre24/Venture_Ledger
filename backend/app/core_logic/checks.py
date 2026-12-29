from collections.abc import Sequence
from math import isclose
import re

from app.core_logic.finance_math import (
    ltv_to_cac,
    runway_months,
    three_year_projection,
)
from app.core_logic.state import (
    Evidence,
    FinanceInputs,
    Issue,
    IssueSeverity,
    NumericClaim,
)

_NUMBER = re.compile(
    r"(?<![\w.])(?P<number>-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?:\s*(?P<unit>k|m|million|lakh|lakhs|crore|crores))?(?![\w.])",
    re.IGNORECASE,
)
_CURRENCY_PATTERNS = {
    "USD": re.compile(r"\bUSD\b|US\$|\$", re.IGNORECASE),
    "INR": re.compile(r"\bINR\b|₹|\bRs\.?\b|\brupees?\b", re.IGNORECASE),
    "GBP": re.compile(r"\bGBP\b|£", re.IGNORECASE),
    "EUR": re.compile(r"\bEUR\b|€", re.IGNORECASE),
    "AED": re.compile(r"\bAED\b", re.IGNORECASE),
}
_REGION_CURRENCIES = {
    "india": "INR",
    "united states": "USD",
    "usa": "USD",
    "u.s.a": "USD",
    "u.s.": "USD",
    "united kingdom": "GBP",
    "uk": "GBP",
    "britain": "GBP",
    "england": "GBP",
    "scotland": "GBP",
    "uae": "AED",
    "united arab emirates": "AED",
    "singapore": "SGD",
    "canada": "CAD",
    "australia": "AUD",
    "germany": "EUR",
    "france": "EUR",
    "netherlands": "EUR",
    "ireland": "EUR",
    "spain": "EUR",
    "italy": "EUR",
    "portugal": "EUR",
    "austria": "EUR",
    "belgium": "EUR",
    "europe": "EUR",
    "switzerland": "CHF",
    "japan": "JPY",
}
_REGION_CANONICAL_COUNTRY = {
    "india": "India",
    "united states": "United States",
    "usa": "United States",
    "u.s.a": "United States",
    "u.s.": "United States",
    "united kingdom": "United Kingdom",
    "uk": "United Kingdom",
    "britain": "United Kingdom",
    "england": "United Kingdom",
    "scotland": "United Kingdom",
    "uae": "United Arab Emirates",
    "united arab emirates": "United Arab Emirates",
    "singapore": "Singapore",
    "canada": "Canada",
    "australia": "Australia",
    "germany": "Germany",
    "france": "France",
    "netherlands": "Netherlands",
    "ireland": "Ireland",
    "spain": "Spain",
    "italy": "Italy",
    "portugal": "Portugal",
    "austria": "Austria",
    "belgium": "Belgium",
    "switzerland": "Switzerland",
    "japan": "Japan",
}
_CITY_COUNTRIES = {
    # India
    "mumbai": "India",
    "bombay": "India",
    "delhi": "India",
    "new delhi": "India",
    "ncr": "India",
    "gurgaon": "India",
    "gurugram": "India",
    "noida": "India",
    "bengaluru": "India",
    "bangalore": "India",
    "pune": "India",
    "hyderabad": "India",
    "chennai": "India",
    "madras": "India",
    "kolkata": "India",
    "calcutta": "India",
    "ahmedabad": "India",
    "jaipur": "India",
    "surat": "India",
    "lucknow": "India",
    "kanpur": "India",
    "nagpur": "India",
    "indore": "India",
    "thane": "India",
    "bhopal": "India",
    "visakhapatnam": "India",
    "vadodara": "India",
    "coimbatore": "India",
    "kochi": "India",
    "cochin": "India",
    "chandigarh": "India",
    "nashik": "India",
    "goa": "India",
    "mysuru": "India",
    "mysore": "India",
    "thiruvananthapuram": "India",
    "trivandrum": "India",
    "bhubaneswar": "India",
    "guwahati": "India",
    "patna": "India",
    "ranchi": "India",
    "rajkot": "India",
    "faridabad": "India",
    "ghaziabad": "India",
    "navi mumbai": "India",
    "pimpri": "India",
    "chinchwad": "India",
    "maharashtra": "India",
    "karnataka": "India",
    "tamil nadu": "India",
    "telangana": "India",
    "gujarat": "India",
    "rajasthan": "India",
    "kerala": "India",
    # United States
    "new york": "United States",
    "nyc": "United States",
    "manhattan": "United States",
    "brooklyn": "United States",
    "san francisco": "United States",
    "silicon valley": "United States",
    "los angeles": "United States",
    "san diego": "United States",
    "san jose": "United States",
    "seattle": "United States",
    "austin": "United States",
    "dallas": "United States",
    "houston": "United States",
    "chicago": "United States",
    "boston": "United States",
    "miami": "United States",
    "atlanta": "United States",
    "denver": "United States",
    "phoenix": "United States",
    "portland": "United States",
    "washington dc": "United States",
    "philadelphia": "United States",
    "california": "United States",
    "texas": "United States",
    # United Kingdom
    "london": "United Kingdom",
    "manchester": "United Kingdom",
    "birmingham": "United Kingdom",
    "edinburgh": "United Kingdom",
    "glasgow": "United Kingdom",
    "bristol": "United Kingdom",
    "leeds": "United Kingdom",
    "cambridge": "United Kingdom",
    "oxford": "United Kingdom",
    "liverpool": "United Kingdom",
    # UAE
    "dubai": "United Arab Emirates",
    "abu dhabi": "United Arab Emirates",
    "sharjah": "United Arab Emirates",
    # Singapore
    "singapore": "Singapore",
    # Canada
    "toronto": "Canada",
    "vancouver": "Canada",
    "montreal": "Canada",
    "ottawa": "Canada",
    "calgary": "Canada",
    "waterloo": "Canada",
    # Australia
    "sydney": "Australia",
    "melbourne": "Australia",
    "brisbane": "Australia",
    "perth": "Australia",
    "adelaide": "Australia",
    # Europe (EUR)
    "berlin": "Germany",
    "munich": "Germany",
    "hamburg": "Germany",
    "frankfurt": "Germany",
    "cologne": "Germany",
    "paris": "France",
    "lyon": "France",
    "marseille": "France",
    "amsterdam": "Netherlands",
    "rotterdam": "Netherlands",
    "utrecht": "Netherlands",
    "dublin": "Ireland",
    "madrid": "Spain",
    "barcelona": "Spain",
    "milan": "Italy",
    "rome": "Italy",
    "lisbon": "Portugal",
    "vienna": "Austria",
    "brussels": "Belgium",
    # Switzerland
    "zurich": "Switzerland",
    "geneva": "Switzerland",
    "basel": "Switzerland",
    # Japan
    "tokyo": "Japan",
    "osaka": "Japan",
    "kyoto": "Japan",
}
_EVIDENCE_WORD = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_EVIDENCE_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "have", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "their", "to", "was", "were", "with", "this", "these", "those",
    "can", "may", "will", "could", "would", "should", "than", "more",
    "less", "very", "not",
})


def _matches_place(text: str, place: str) -> bool:
    escaped = re.escape(place)
    return bool(re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", text))


def country_for_geography(
    geography: str = "",
    *,
    city: str | None = None,
) -> str | None:
    candidates = [value.casefold() for value in (city or "", geography or "") if value]
    for text in candidates:
        for city_name, country in sorted(
            _CITY_COUNTRIES.items(), key=lambda item: -len(item[0])
        ):
            if _matches_place(text, city_name):
                return country
        for region, country in sorted(
            _REGION_CANONICAL_COUNTRY.items(), key=lambda item: -len(item[0])
        ):
            if _matches_place(text, region):
                return country
    return None


def _expected_currency(
    geography: str,
    *,
    city: str | None = None,
    country: str | None = None,
) -> str | None:
    for value in (country or "", city or "", geography or ""):
        normalized = value.casefold()
        if not normalized:
            continue
        for region, currency in sorted(
            _REGION_CURRENCIES.items(), key=lambda item: -len(item[0])
        ):
            if _matches_place(normalized, region):
                return currency
        resolved_country = country_for_geography(normalized)
        if resolved_country:
            mapped = _REGION_CURRENCIES.get(resolved_country.casefold())
            if mapped:
                return mapped
    return None


def currency_for_geography(
    geography: str,
    fallback: str = "INR",
    *,
    city: str | None = None,
    country: str | None = None,
) -> str:
    return (
        _expected_currency(geography, city=city, country=country)
        or fallback
    )


def _number_value(number: str, unit: str | None) -> float:
    value = float(number.replace(",", ""))
    multiplier = {
        "k": 1_000,
        "m": 1_000_000,
        "million": 1_000_000,
        "lakh": 100_000,
        "lakhs": 100_000,
        "crore": 10_000_000,
        "crores": 10_000_000,
    }.get((unit or "").casefold(), 1)
    return value * multiplier


def evidence_supports_claim(
    claim: NumericClaim,
    evidence: Sequence[Evidence],
) -> bool:
    if claim.tag != "evidence":
        return True
    source = next(
        (
            item for item in evidence
            if item.id == claim.evidence_id and item.status == "ok"
        ),
        None,
    )
    if source is None:
        return False
    return any(
        isclose(
            _number_value(match.group("number"), match.group("unit")),
            claim.value,
            rel_tol=1e-9,
            abs_tol=1e-9,
        )
        for match in _NUMBER.finditer(source.snippet)
    )


def _evidence_terms(text: str) -> set[str]:
    terms: set[str] = set()
    for token in _EVIDENCE_WORD.findall(text.casefold()):
        if token in _EVIDENCE_STOP_WORDS or len(token) < 3:
            continue
        if token.endswith("ies") and len(token) > 4:
            token = f"{token[:-3]}y"
        elif token.endswith("s") and len(token) > 3 and not token.endswith("ss"):
            token = token[:-1]
        terms.add(token)
    return terms


def evidence_supports_text(
    text: str,
    evidence: Sequence[Evidence],
    evidence_ids: Sequence[str] = (),
) -> bool:
    """Require claim-level wording overlap; a cited entity name alone is insufficient."""
    claim_terms = _evidence_terms(text)
    if len(claim_terms) < 2:
        return False
    requested_ids = set(evidence_ids)
    supporting_terms = {
        term
        for item in evidence
        if item.status == "ok" and (not requested_ids or item.id in requested_ids)
        for term in _evidence_terms(f"{item.source} {item.snippet}")
    }
    overlap = claim_terms & supporting_terms
    return len(overlap) >= 2 and len(overlap) / len(claim_terms) >= 0.5


def downgrade_unsupported_claim(
    claim: NumericClaim,
    evidence: Sequence[Evidence],
) -> tuple[NumericClaim, bool]:
    if claim.tag == "evidence" and not evidence_supports_claim(claim, evidence):
        return claim.model_copy(update={
            "tag": "assumption",
            "evidence_id": None,
            "basis": claim.basis or (
                "Cited evidence did not substantiate this value; retained only as an assumption."
            ),
        }), True
    return claim, False


def currency_mismatch(
    currency: str,
    geography: str,
    evidence: Evidence | None,
    *,
    city: str | None = None,
    country: str | None = None,
) -> bool:
    expected = _expected_currency(geography, city=city, country=country)
    if expected is None:
        return False
    if currency != expected:
        return True
    if evidence is None or evidence.status != "ok":
        return False
    mentioned = {
        code for code, pattern in _CURRENCY_PATTERNS.items()
        if pattern.search(evidence.snippet)
    }
    return any(code != expected for code in mentioned)


def _issue(target: str, severity: IssueSeverity, message: str) -> Issue:
    return Issue(target_node=target, severity=severity, message=message)


def validate_analysis(
    finance: FinanceInputs | None,
    evidence: Sequence[Evidence],
    *,
    tam: NumericClaim | None = None,
    product_price: NumericClaim | None = None,
    risk_score: NumericClaim | None = None,
    pitch_addresses_risks: bool = True,
    named_competitors: Sequence[str] = (),
    numeric_claims: Sequence[dict[str, object]] = (),
) -> list[Issue]:
    """Run deterministic cross-agent validation; no external data is fetched."""
    issues: list[Issue] = []
    evidence_ids = {item.id for item in evidence if item.status == "ok"}

    if finance is not None and tam is not None and tam.value > 0:
        projection = three_year_projection(finance)
        annualized_revenue = projection[2]["revenue"] if projection else None
        if annualized_revenue is not None and annualized_revenue / tam.value > 0.10:
            issues.append(_issue(
                "finance",
                "warning",
                "Year-3 revenue exceeds 10% of TAM; review the projection.",
            ))

    if finance is not None:
        ratio = ltv_to_cac(finance)
        if ratio is not None and ratio < 3:
            issues.append(_issue(
                "finance",
                "blocker",
                "LTV:CAC is below 3:1.",
            ))

        runway = runway_months(finance)
        build_months = max(0.0, finance.build_months.value)
        if runway is not None and runway < build_months:
            issues.append(_issue(
                "finance",
                "blocker",
                "Available runway is shorter than the build period.",
            ))
        elif runway is not None and runway < build_months + 6:
            issues.append(_issue(
                "finance",
                "warning",
                "Runway does not include six months beyond the build period.",
            ))

    if (
        risk_score is not None
        and risk_score.value < 5
        and not pitch_addresses_risks
    ):
        issues.append(_issue(
            "pitch",
            "warning",
            "The pitch does not address risks despite a risk score below 5/10.",
        ))

    if (
        finance is not None
        and finance.price is not None
        and product_price is not None
        and not isclose(
        finance.price.value, product_price.value, rel_tol=0.01, abs_tol=0.01
        )
    ):
        issues.append(_issue(
            "product",
            "warning",
            "Product and finance prices differ by more than 1%.",
        ))

    searchable_evidence = " ".join(
        f"{item.source} {item.url or ''} {item.snippet}"
        for item in evidence
        if item.status == "ok"
    ).casefold()
    for competitor in named_competitors:
        if competitor.strip() and competitor.casefold() not in searchable_evidence:
            issues.append(_issue(
                "competitors",
                "warning",
                f"Named competitor {competitor!r} is not supported by successful evidence.",
            ))

    for claim in numeric_claims:
        value = claim.get("value")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            tag = claim.get("tag")
            evidence_id = claim.get("evidence_id")
            if tag not in {"user_input", "founder_input", "evidence", "assumption"}:
                issues.append(_issue(
                    "validate",
                    "blocker",
                    f"Numeric claim {claim.get('label', '<unnamed>')!r} is missing a valid tag.",
                ))
            elif tag in {"user_input", "founder_input"} and not claim.get("basis"):
                issues.append(_issue(
                    "validate",
                    "blocker",
                    f"Numeric claim {claim.get('label', '<unnamed>')!r} needs a source basis.",
                ))
            elif tag == "evidence" and (
                not isinstance(evidence_id, str) or evidence_id not in evidence_ids
            ):
                issues.append(_issue(
                    "validate",
                    "blocker",
                    f"Evidence-tagged numeric claim {claim.get('label', '<unnamed>')!r} has no matching evidence.",
                ))
            elif tag == "evidence" and isinstance(evidence_id, str):
                numeric_claim = NumericClaim(
                    value=float(value),
                    tag="evidence",
                    evidence_id=evidence_id,
                )
                if not evidence_supports_claim(numeric_claim, evidence):
                    issues.append(_issue(
                        "validate",
                        "warning",
                        f"Evidence-tagged numeric claim {claim.get('label', '<unnamed>')!r} does not appear in its cited evidence.",
                    ))

    return issues
