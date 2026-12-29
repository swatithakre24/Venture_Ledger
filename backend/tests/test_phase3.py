import asyncio

from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from app.core.config import settings
from app.core_logic.state import Evidence
from app.graph.competitors import (
    _select_balanced_competitors,
    _select_urls_to_read,
    _verified_competitors,
    competitors_node,
)
from app.graph.planner import ensure_geography_queries
from app.graph.schemas import Competitor, CompetitorsOutput, PlanOutput, Report
from app.llm import get_llm


def _offline_cafe_plan() -> PlanOutput:
    return PlanOutput(
        normalized_idea="Specialty coffee cafe with quiet coworking corners",
        category="specialty coffee cafe",
        geography="Koregaon Park, Pune, India",
        city="Pune",
        locality="Koregaon Park",
        country="India",
        venture_type="offline",
        target_customer="Remote workers and college students",
        revenue_model="transactional",
        revenue_unit="order",
        currency="INR",
        competitor_queries=["best cafes Pune"],
    )


def _service_plan() -> PlanOutput:
    return PlanOutput(
        normalized_idea="Boutique residential interior design studio",
        category="interior design studio",
        geography="Indiranagar, Bengaluru, India",
        city="Bengaluru",
        locality="Indiranagar",
        country="India",
        venture_type="offline",
        target_customer="Urban homeowners",
        revenue_model="services",
        revenue_unit="project",
        currency="INR",
        competitor_queries=["interior design firms Bengaluru"],
    )


def test_offline_and_service_queries_never_force_software():
    cafe = ensure_geography_queries(_offline_cafe_plan())
    assert all("software" not in q.casefold() for q in cafe.competitor_queries)
    assert any("Koregaon Park Pune" in q for q in cafe.competitor_queries)
    assert any("best specialty coffee cafe Pune" in q.casefold() or "best specialty coffee cafe pune" in q.casefold() for q in cafe.competitor_queries)
    assert any("price" in q.casefold() or "menu" in q.casefold() for q in cafe.competitor_queries)
    assert any("review" in q.casefold() for q in cafe.competitor_queries)

    studio = ensure_geography_queries(_service_plan())
    assert all("software" not in q.casefold() for q in studio.competitor_queries)
    assert any("Bengaluru" in q for q in studio.competitor_queries)

    hybrid = ensure_geography_queries(_service_plan().model_copy(update={
        "venture_type": "hybrid",
        "competitor_queries": [],
    }))
    assert all("software" not in q.casefold() for q in hybrid.competitor_queries)


def test_url_selection_prioritizes_lists_and_reads_up_to_ten():
    evidence = [
        Evidence(
            id=f"s{i}",
            source="web_search",
            query="specialty coffee cafe Pune",
            url=f"https://plain{i}.example/about",
            snippet=f"Random cafe page {i}.",
            status="ok",
        )
        for i in range(8)
    ] + [
        Evidence(
            id="list1",
            source="web_search",
            query="best specialty coffee cafe Pune",
            url="https://blog.example/best-cafes-pune",
            snippet="Top 10 specialty cafes in Koregaon Park Pune.",
            status="ok",
        ),
        Evidence(
            id="dir1",
            source="web_search",
            query="specialty coffee cafe reviews Pune",
            url="https://www.zomato.com/pune/koregaon-park-cafes",
            snippet="Cafes in Koregaon Park with menu prices and reviews.",
            status="ok",
        ),
        Evidence(
            id="extra1",
            source="web_search",
            query="cafe menu Pune",
            url="https://menu.example/menu",
            snippet="Coffee menu and pricing.",
            status="ok",
        ),
    ]
    selected = _select_urls_to_read(
        evidence,
        already_read=set(),
        limit=settings.COMPETITOR_READ_URL_LIMIT,
    )
    assert len(selected) == 10
    first_two = {url for url, _ in selected[:2]}
    assert first_two == {
        "https://blog.example/best-cafes-pune",
        "https://www.zomato.com/pune/koregaon-park-cafes",
    }


def test_competitors_keep_substitutes_adjacent_and_drop_only_irrelevant_or_unsourced():
    plan = _offline_cafe_plan()
    evidence = [
        Evidence(
            id="e1",
            source="jina_reader",
            query="cafes Pune",
            url="https://blog.example/best-cafes-pune",
            snippet=(
                "Roast House in Koregaon Park Pune offers specialty pour-over coffee "
                "priced INR 220-350 with quiet Wi-Fi tables for remote workers. "
                "Weakness: limited parking. "
                "CoWork Hub Pune offers day passes at INR 499 as a substitute workspace. "
                "Zomato is a food delivery marketplace connecting restaurants with diners in Pune. "
                "AgriSoil Corp sells fertilizer testing kits to farmers."
            ),
            status="ok",
        ),
    ]
    candidates = [
        Competitor(
            name="Roast House",
            competitor_type="direct",
            location="Koregaon Park, Pune",
            price_range="INR 220-350",
            positioning="specialty pour-over coffee with quiet Wi-Fi tables",
            strengths=["quiet Wi-Fi tables"],
            weaknesses=["limited parking"],
            evidence_ids=["e1"],
        ),
        Competitor(
            name="CoWork Hub Pune",
            competitor_type="substitute",
            price_range="INR 499",
            positioning="day passes as a substitute workspace",
            evidence_ids=["e1"],
        ),
        Competitor(
            name="Zomato",
            competitor_type="direct",  # should be relabeled adjacent, NOT dropped
            evidence_ids=["e1"],
        ),
        Competitor(
            name="AgriSoil Corp",
            competitor_type="adjacent",
            is_relevant=False,
            relevance_reason="Sells fertilizer kits to farmers; unrelated to cafes.",
            evidence_ids=["e1"],
        ),
        Competitor(
            name="Invented Cafe",
            competitor_type="direct",
            evidence_ids=["e1"],
        ),
    ]
    limitations: list[str] = []
    verified = _verified_competitors(candidates, evidence, plan, limitations)
    by_name = {item.name: item for item in verified}

    assert set(by_name) == {"Roast House", "CoWork Hub Pune", "Zomato"}
    assert by_name["Roast House"].competitor_type == "direct"
    assert by_name["Roast House"].location == "Koregaon Park, Pune"
    assert by_name["Roast House"].price_range == "INR 220-350"
    assert by_name["Roast House"].region_note == "region confirmed (Pune, India)"
    assert by_name["Roast House"].strengths == ["quiet Wi-Fi tables"]
    assert by_name["Roast House"].weaknesses == ["limited parking"]
    assert by_name["CoWork Hub Pune"].competitor_type == "substitute"
    assert by_name["Zomato"].competitor_type == "adjacent"
    assert any("AgriSoil Corp" in msg for msg in limitations)
    assert any("Invented Cafe" in msg for msg in limitations)


def test_round2_runs_search_read_and_second_extraction_when_under_five_direct():
    plan = ensure_geography_queries(_offline_cafe_plan())
    search_calls: list[str] = []
    read_calls: list[str] = []
    llm_calls = 0

    async def fake_search(query: str):
        search_calls.append(query)
        if "top 10" in query.casefold() or "near" in query.casefold() or "alternatives" in query.casefold():
            return [Evidence(
                id="r2_s",
                source="web_search",
                query=query,
                url=f"https://list{len(search_calls)}.example/top-cafes-pune",
                snippet="Cafe Two, Cafe Three, Cafe Four, Cafe Five in Pune.",
                status="ok",
            )]
        return [Evidence(
            id="r1_s",
            source="web_search",
            query=query,
            url=f"https://r1-{len(search_calls)}.example/cafe",
            snippet="Cafe One specialty coffee in Koregaon Park Pune.",
            status="ok",
        )]

    async def fake_read(url: str, query: str | None = None):
        read_calls.append(url)
        if "top-cafes-pune" in url:
            return [Evidence(
                id="r2_read",
                source="jina_reader",
                query=query or url,
                url=url,
                snippet=(
                    "Cafe Two, Cafe Three, Cafe Four, and Cafe Five are popular "
                    "specialty coffee cafes in Koregaon Park Pune priced INR 200-400."
                ),
                status="ok",
            )]
        return [Evidence(
            id="r1_read",
            source="jina_reader",
            query=query or url,
            url=url,
            snippet="Cafe One specialty coffee in Koregaon Park Pune.",
            status="ok",
        )]

    async def fake_llm(schema, _system, _user):
        nonlocal llm_calls
        assert schema is CompetitorsOutput
        llm_calls += 1
        if llm_calls == 1:
            return CompetitorsOutput(
                competitors=[Competitor(name="Cafe One", competitor_type="direct")],
                winning_comparison="Limited quiet seating among existing cafes.",
                where_to_win=["Dedicated silent coworking zone"],
            )
        return CompetitorsOutput(
            competitors=[
                Competitor(name="Cafe Two", competitor_type="direct", price_range="INR 200-400"),
                Competitor(name="Cafe Three", competitor_type="direct"),
                Competitor(name="Cafe Four", competitor_type="direct"),
                Competitor(name="Cafe Five", competitor_type="direct"),
            ],
            where_to_win=["Transparent hourly pass + coffee bundle"],
        )

    result = asyncio.run(competitors_node(
        {"plan": plan, "evidence": [], "retry_count": 0},
        fake_llm,
        {"web_search": fake_search, "read_url": fake_read},
    ))

    assert llm_calls == 2
    assert len(result["competitors"]) == 5
    assert {item.name for item in result["competitors"]} == {
        "Cafe One", "Cafe Two", "Cafe Three", "Cafe Four", "Cafe Five"
    }
    assert result["competitor_comparison"] == "Limited quiet seating among existing cafes."
    assert len(result["competitor_where_to_win"]) == 2
    assert len(result["competitor_searched_queries"]) > len(plan.competitor_queries[:6])
    assert "Verified 5 direct and 0 substitute/adjacent" in result["competitor_search_summary"]
    assert len(read_calls) >= 2


def test_balanced_selection_caps_at_eight_direct_and_four_other():
    candidates = [
        Competitor(name=f"Direct {i}", competitor_type="direct", support_class="official_or_product_page")
        for i in range(10)
    ] + [
        Competitor(name=f"Sub {i}", competitor_type="substitute", support_class="article")
        for i in range(6)
    ]
    selected = _select_balanced_competitors(candidates)
    assert sum(c.competitor_type == "direct" for c in selected) == 8
    assert sum(c.competitor_type != "direct" for c in selected) == 4


def test_old_saved_report_and_competitor_load_without_phase3_fields():
    report = Report.model_validate({
        "competitors": [{"name": "Legacy Vendor", "evidence_ids": ["e1"]}],
    })
    assert report.competitors[0].competitor_type == "direct"
    assert report.competitors[0].location is None
    assert report.competitors[0].price_range is None
    assert report.competitor_comparison == ""
    assert report.competitor_where_to_win == []
    assert report.competitor_search_summary == ""
    assert report.competitor_searched_queries == []


def test_chat_anthropic_model_copy_preserves_output_max_tokens(monkeypatch):
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(settings, "ANTHROPIC_AUTH_TOKEN", None)

    class TinySchema(BaseModel):
        answer: str

    llm = get_llm()
    cloned = llm.model_copy(update={"max_tokens": 6000})
    ws = cloned.with_structured_output(TinySchema, include_raw=True)
    raw_branch = ws.first.steps__["raw"]
    payload = raw_branch.bound._get_request_payload(
        [HumanMessage(content="hi")],
        **raw_branch.kwargs,
    )
    assert payload["max_tokens"] == 6000
    assert llm.max_tokens == 2048
