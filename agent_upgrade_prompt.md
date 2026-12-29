# Task: make the 9-agent feasibility pipeline produce practical, decision-ready output

You are working in `backend/` (FastAPI + LangGraph). The agents are in `app/graph/`, shared logic in `app/core_logic/`, limits in `app/core/config.py` and `app/llm_budget.py`, search tools in `app/tools.py`.

## Ground rules
- Work one phase at a time. Run `python -m pytest -q` before you start (record the baseline) and after each phase. Report results and stop for my review after each phase.
- Do not print, edit or commit `.env`.
- Every number shown to the user carries a label: `founder_input`, `sourced` (with evidence id and URL), `estimate` (with range and basis) or `calculated` (with formula). Never present an estimate as fact.
- All arithmetic happens in Python, never in the LLM.
- Do not special-case one industry. Test with an offline venture (cafe in Pune), a SaaS product and a service business.
- Keep old saved runs loadable: add new schema fields with defaults.
- If a change contradicts an existing test, explain why before changing the test.

## Phase 1: remove the limits that starve the agents
1. `config.py` caps are very small: pitch output 563 tokens (for 15 sections), report 1000 (for 15 sections), competitors 1000, input 3000 per call, 8 evidence items of 300 characters, upstream strings 160 characters when trimmed. TPM is 7000 and OTPM 1000.
2. Check the real limits of the configured model and gateway, then raise the caps. Starting targets: pitch 4000, report 6000, competitors/finance/risk 2500, input 12000. Raise TPM/OTPM to match the provider.
3. If the provider cannot support this, split the pitch and report into several calls of a few sections each.
4. Log any truncated or repaired response instead of silently using the fallback.

## Phase 2: intake and planner
1. `AnalyzeRequest` takes only an idea of up to 500 characters. Add optional fields: city, area, budget, funds available, venture type (online/offline/hybrid), target customer, expected price, founder background, traction.
2. `PlanOutput` needs `city`, `locality`, `country`, `venture_type`, and cost categories to research (rent, fit-out, equipment, salaries, licences, inventory, marketing).
3. Pass founder fields into finance as `founder_input`. Today verification only accepts numbers quoted from the idea text.
4. `currency_for_geography` matches country names only. Resolve the country from the city.

## Phase 3: competitors (currently about 2 per run)
Causes in `competitors.py` and `planner.py`:
- `ensure_geography_queries` appends "software" to competitor queries, even for offline businesses.
- Only 3 URLs are read.
- The follow-up search runs only when fewer than 2 survive, and it re-checks the same candidates without extracting new ones.
- The relevance filter needs 2 literal shared words. `_SERVICE_ONLY` drops service businesses, and marketplaces are always dropped.

Changes:
1. Build queries by venture type. Offline: "<category> in <locality> <city>", "best <category> <city>", price/menu/review queries. No forced "software".
2. Read 8 to 10 URLs, including list articles, and extract every named business from them.
3. Add `competitor_type`: direct, substitute, adjacent. Keep and label substitutes and adjacent players instead of dropping them.
4. If fewer than 5 direct competitors survive, run a second round of search AND extraction.
5. Replace the word-overlap filter with a model relevance judgment that must cite evidence. Keep the check that the name appears in the source.
6. Return location, price range, positioning, strength, weakness and source per competitor, plus a comparison of where this venture can win.
7. Target 5 to 8 direct plus 2 to 4 others. Never pad; if the market has fewer, say what was searched.

## Phase 4: location cost research and finance
Cause: finance only extracts numbers already in the idea, so with a short idea it returns `insufficient_data`. Nothing searches for local costs. `revenue_model="other"` has no calculator.

1. Add a cost research step (inside market or as its own node) that searches the city and locality for rent per sq ft, deposit, fit-out, equipment, salaries, licence fees, utilities, ad costs and typical selling prices.
2. Each benchmark is a low / base / high range with source. If no source is found, allow a labelled `estimate` with its basis, and lower the confidence score.
3. In `finance_math.py` calculate, per scenario:
   - itemised startup investment, plus working capital for 6 months and a 10 to 15% contingency
   - monthly fixed and variable costs, revenue, margin, profit
   - break-even units per day, payback period, 24-month cash flow with a ramp-up
   - sensitivity: price and volume down 20%, rent up 20%
4. Give a fallback calculator for `other` and mixed revenue models.
5. Add an owner decision block with rules in code: GO / VALIDATE FIRST / DO NOT INVEST YET, the maximum amount to commit now, staged spending with a go/stop test per stage, and funding options (own funds, loan, investor) with the loan EMI calculated.
6. Add customer criteria: age, income band, location radius, buying frequency, willingness to pay, and reachable customers with the method shown.

## Phase 5: risk and marketing strategy
1. Risk is limited to 4 items of under 15 words. Return 8 to 10 covering location, demand, competition, regulation, operations and cash. Each has likelihood, impact, local reason, early warning sign, mitigation and cost.
2. Include risks a customer may face when buying from this venture and how the owner prevents them.
3. Search for local licences and rules; mark unsourced ones "verify with a local adviser".
4. Add a marketing strategy (new node or part of product): segment, positioning, channels, launch plan for 90 days, monthly budget, expected acquisition cost, retention, KPIs. The budget must be the same number finance uses.

## Phase 6: investor pitch
Cause: besides the 563-token cap, `_fallback_pitch` appends boilerplate and open questions into every section, readiness is always "incomplete" until no question remains, and the number checker withholds derived figures.

1. Produce a slide-style pitch: one-liner, problem, solution, customer, market, business model, competition, go-to-market, traction, financials, ask and use of funds, milestones, risks, team, closing.
2. Each section: a headline plus 3 to 5 confident plain sentences or bullets a founder can read aloud. No internal labels or "hypothesis, not validated" in the narrative; put sources and assumptions in an appendix.
3. The ask is the founder's amount if given. Otherwise show "estimated capital required" from finance, clearly marked as not yet founder-approved, with the use of funds.
4. Never invent traction or team. If missing, show the validation plan, and collect missing items in one "Before you present" checklist.
5. Make `_unsupported_numbers` accept every value from the finance model and benchmarks.

## Phase 7: report
1. Sections in this order: decision summary (verdict, investment needed, break-even, top 3 risks, next 3 actions); business plan; market condition; customer profile; competitors (table); business strategy; marketing strategy; finance (investment table, scenarios, owner decision); risks; roadmap; investor pitch summary.
2. Summarise each agent's key finding once. Do not repeat a claim across sections.
3. Fill sections from structured data with code (tables), and use the model only for the narrative.
4. Move pipeline warnings to an appendix.
5. Update `validate.py` and `scoring.py` for the new fields, and list every API schema change so the frontend can be updated.

## Acceptance check (run for all 3 test ideas)
- 5 or more relevant competitors, or an explanation of what was searched
- investment, break-even and payback in low/base/high, each traceable
- marketing strategy, customer profile and location-specific risks present
- pitch readable aloud with no placeholder text
- the same numbers in finance, pitch and report
- all tests pass, and one live run per idea is saved for review
