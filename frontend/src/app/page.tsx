"use client";

import { FormEvent, useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";

const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000").replace(
  /\/$/,
  "",
);

type JsonRecord = Record<string, unknown>;

type RunSummary = {
  run_id: string;
  idea: string;
  status: string;
  created_at: string;
  nodes_ok: number;
  verdict: string | null;
};

type AgentProgress = {
  agent: string;
  display_name: string;
  status: string;
  summary: string;
};

const AGENTS = [
  { id: "planner", name: "Planner" },
  { id: "market", name: "Market research" },
  { id: "competitors", name: "Competitors" },
  { id: "product", name: "Product and MVP" },
  { id: "finance", name: "Finance" },
  { id: "risk", name: "Risk" },
  { id: "validate", name: "Validate and score" },
  { id: "pitch", name: "Pitch" },
  { id: "report", name: "Report" },
];

const INVESTOR_PITCH_SECTIONS = [
  { key: "venture_overview", title: "Company and venture overview" },
  { key: "problem_and_customers", title: "Problem and target customers" },
  { key: "solution_and_value", title: "Solution and value proposition" },
  { key: "product_or_service", title: "Product or service" },
  { key: "market_opportunity", title: "Market opportunity" },
  { key: "business_model", title: "Business model and revenue" },
  { key: "competition_and_differentiation", title: "Competition and differentiation" },
  { key: "go_to_market", title: "Go-to-market strategy" },
  { key: "traction_and_validation", title: "Traction and validation" },
  { key: "financials_and_assumptions", title: "Financials and key assumptions" },
  { key: "funding_requirement_and_use", title: "Funding requirement and use" },
  { key: "funding_milestones", title: "Milestones enabled by funding" },
  { key: "risks", title: "Key risks and mitigations" },
  { key: "team_and_capability", title: "Team and capability" },
  { key: "investment_proposition", title: "Investment proposition" },
  { key: "closing_statement", title: "Closing statement" },
];

const REPORT_CATEGORIES = [
  { key: "user_inputs", label: "Founder-provided input" },
  { key: "verified_evidence", label: "Verified evidence" },
  { key: "estimates", label: "Estimate" },
  { key: "assumptions", label: "Assumption" },
  { key: "recommendations", label: "Recommendation" },
];

const CLAIM_LABELS: Record<string, string> = {
  user_inputs: "Founder input",
  verified_evidence: "Evidence",
  estimates: "Estimate",
  assumptions: "Assumption",
  recommendations: "Recommended",
};

function isRecord(value: unknown): value is JsonRecord {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function formatCurrency(value: number, currency: string) {
  try {
    return new Intl.NumberFormat("en-IN", {
      style: "currency",
      currency,
      notation: "compact",
      maximumFractionDigits: 1,
    }).format(value);
  } catch {
    return `${currency} ${new Intl.NumberFormat("en-IN", {
      notation: "compact",
      maximumFractionDigits: 1,
    }).format(value)}`;
  }
}

function formatNumber(value: number) {
  return new Intl.NumberFormat("en-IN", {
    maximumFractionDigits: 1,
  }).format(value);
}

function usesOrderUnits(priceUnit: string) {
  return /\b(order|meal|transaction|ticket|booking|serving|dish|delivery|item)\b/i.test(
    priceUnit,
  );
}

function financeFieldLabel(name: string, orderUnits: boolean) {
  const labels: Record<string, string> = {
    price: "Price per sale unit",
    price_per_unit: "Price per sale unit",
    monthly_units: "Monthly sales units (not unique customers)",
    monthly_orders: "Monthly orders",
    variable_cost_per_order: "Variable cost per order",
    variable_cost_per_unit: "Variable cost per sale unit",
    operating_days_per_month: "Operating days per month",
    initial_investment: "Initial investment",
    expected_customers: orderUnits
      ? "Monthly orders / meals (not unique customers)"
      : "Expected active paying customers per month",
    cac: "Cost to acquire one customer",
    monthly_churn: "Monthly customer churn",
    gross_margin: "Gross margin",
    fixed_monthly_costs: "Fixed costs per month",
    build_months: "Estimated build time",
    funds_available: orderUnits
      ? "Capital available before initial investment"
      : "Available startup funds",
    monthly_revenue: "Estimated monthly revenue",
    monthly_sales_volume_conservative: "Monthly sales volume — conservative",
    monthly_sales_volume_base: "Monthly sales volume — base",
    monthly_sales_volume_optimistic: "Monthly sales volume — optimistic",
    reachable_monthly_demand_conservative: "Reachable monthly demand — conservative",
    reachable_monthly_demand_base: "Reachable monthly demand — base",
    reachable_monthly_demand_optimistic: "Reachable monthly demand — optimistic",
    monthly_capacity_conservative: "Monthly operating capacity — conservative",
    monthly_capacity_base: "Monthly operating capacity — base",
    monthly_capacity_optimistic: "Monthly operating capacity — optimistic",
    break_even_customers: orderUnits
      ? "Break-even monthly orders / meals"
      : "Active paying customers needed to break even",
    break_even_monthly_orders: "Break-even monthly orders",
    break_even_monthly_units: "Break-even monthly sales units",
    break_even_orders_per_operating_day: "Break-even orders per operating day",
    break_even_units_per_operating_day: "Break-even sales units per operating day",
    monthly_variable_costs: "Estimated monthly variable costs",
    contribution_margin_per_order: "Contribution margin per order",
    contribution_margin_per_unit: "Contribution margin per sale unit",
    contribution_margin_percent: "Contribution margin",
    operating_profit_loss: "Operating profit / loss",
    monthly_acquisition_spend: "Modeled customer-replacement acquisition spend",
    monthly_customer_acquisitions: "Modeled replacement acquisitions per month",
    monthly_cash_burn: "Estimated monthly cash burn",
    capital_shortfall: "Initial investment funding shortfall",
    capital_after_initial_investment: "Capital after initial investment",
    runway_months: "Cash runway after launch investment at modeled monthly burn",
    payback_months: "Estimated customer acquisition payback",
    ltv_cac: "Lifetime value to acquisition cost",
    ltv: "Estimated customer lifetime value",
  };
  return labels[name] ?? humanize(name);
}

function claimProvenanceLabel(claim: JsonRecord) {
  if (claim.tag === "user_input") return "Founder-provided input";
  if (claim.tag === "evidence") return "Evidence-backed input";
  return "Assumption (unverified)";
}

function formatDate(value: string) {
  return new Date(value).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
}

function humanize(value: string) {
  return value.replaceAll("_", " ");
}

function optionalNumber(value: string) {
  if (!value.trim()) return undefined;
  const number = Number(value);
  return Number.isFinite(number) ? number : undefined;
}

export default function Home() {
  const [idea, setIdea] = useState("");
  const [city, setCity] = useState("");
  const [area, setArea] = useState("");
  const [budget, setBudget] = useState("");
  const [fundsAvailable, setFundsAvailable] = useState("");
  const [fundingAsk, setFundingAsk] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [health, setHealth] = useState<"checking" | "online" | "offline">(
    "checking",
  );
  const [llmConfigured, setLlmConfigured] = useState(false);
  const [searchConfigured, setSearchConfigured] = useState(false);
  const [progress, setProgress] = useState<AgentProgress[]>([]);
  const [report, setReport] = useState<JsonRecord | null>(null);
  const [scenarioEdits, setScenarioEdits] = useState<Record<string, string>>({});
  const [activeDeliverable, setActiveDeliverable] = useState<"report" | "pitch">("report");
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const sourceDisclosureRef = useRef<HTMLDetailsElement>(null);

  const loadRuns = useCallback(async () => {
    try {
      const response = await fetch(`${API_URL}/api/v2/runs`, {
        cache: "no-store",
      });
      if (!response.ok) return;
      const data: unknown = await response.json();
      if (Array.isArray(data)) setRuns(data as RunSummary[]);
    } catch {
      // Health status below reports whether the API is reachable.
    }
  }, []);

  useEffect(() => {
    let active = true;
    fetch(`${API_URL}/api/v2/health`, { cache: "no-store" })
      .then(async (response) => {
        if (!response.ok) throw new Error("API unavailable");
        return response.json();
      })
      .then(
        (data: {
          anthropic_configured?: boolean;
          llm_configured?: boolean;
          tavily_configured?: boolean;
        }) => {
        if (!active) return;
        setHealth("online");
        setLlmConfigured(Boolean(data.llm_configured ?? data.anthropic_configured));
        setSearchConfigured(Boolean(data.tavily_configured));
        },
      )
      .catch(() => {
        if (active) setHealth("offline");
      });
    fetch(`${API_URL}/api/v2/runs`, { cache: "no-store" })
      .then((response) => (response.ok ? response.json() : []))
      .then((data: unknown) => {
        if (active && Array.isArray(data)) setRuns(data as RunSummary[]);
      })
      .catch(() => undefined);
    return () => {
      active = false;
    };
  }, [loadRuns]);

  async function selectRun(runId: string) {
    setError("");
    try {
      const response = await fetch(`${API_URL}/api/v2/runs/${runId}`);
      if (!response.ok) throw new Error("Could not load this saved analysis.");
      const data: unknown = await response.json();
      if (!isRecord(data) || !isRecord(data.report)) {
        throw new Error("This run does not have a completed report yet.");
      }
      setReport(data.report);
      setScenarioEdits({});
      setProgress([]);
      setIdea(typeof data.idea === "string" ? data.idea : "");
      const savedIntake = isRecord(data.report.intake)
        ? data.report.intake
        : null;
      setCity(typeof savedIntake?.city === "string" ? savedIntake.city : "");
      setArea(typeof savedIntake?.area === "string" ? savedIntake.area : "");
      setBudget(
        typeof savedIntake?.budget === "number"
          ? String(savedIntake.budget)
          : "",
      );
      setFundsAvailable(
        typeof savedIntake?.funds_available === "number"
          ? String(savedIntake.funds_available)
          : "",
      );
      setFundingAsk(
        typeof savedIntake?.funding_ask === "number"
          ? String(savedIntake.funding_ask)
          : "",
      );
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not load run.");
    }
  }

  async function submitIdea(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    setReport(null);
    setScenarioEdits({});
    setProgress([]);
    setBusy(true);

    try {
      const response = await fetch(`${API_URL}/api/v2/analyze/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          idea: idea.trim(),
          ...(city.trim() ? { city: city.trim() } : {}),
          ...(area.trim() ? { area: area.trim() } : {}),
          ...(optionalNumber(budget) !== undefined
            ? { budget: optionalNumber(budget) }
            : {}),
          ...(optionalNumber(fundsAvailable) !== undefined
            ? { funds_available: optionalNumber(fundsAvailable) }
            : {}),
          ...(fundingAsk.trim()
            ? { funding_ask: Number(fundingAsk) }
            : {}),
        }),
      });
      if (!response.ok) {
        const detail: unknown = await response.json();
        const message =
          isRecord(detail) && typeof detail.detail === "string"
            ? detail.detail
            : "Analysis could not be started.";
        throw new Error(message);
      }
      if (!response.body) throw new Error("The analysis stream was not available.");

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let completed = false;

      while (true) {
        const { done, value } = await reader.read();
        buffer += decoder.decode(value, { stream: !done });
        const frames = buffer.split("\n\n");
        buffer = frames.pop() ?? "";

        for (const frame of frames) {
          const line = frame.split("\n").find((part) => part.startsWith("data: "));
          if (!line) continue;
          const message: unknown = JSON.parse(line.slice(6));
          if (!isRecord(message) || typeof message.type !== "string") continue;

          if (message.type === "agent_start" && typeof message.agent === "string") {
            const agentName = message.agent;
            const displayName =
              typeof message.display_name === "string"
                ? message.display_name
                : agentName;
            setProgress((current) => [
              ...current.filter((item) => item.agent !== agentName),
              {
                agent: agentName,
                display_name: displayName,
                status: "running",
                summary: "Working",
              },
            ]);
          } else if (
            message.type === "agent_complete" &&
            typeof message.agent === "string"
          ) {
            const agentName = message.agent;
            const displayName =
              typeof message.display_name === "string"
                ? message.display_name
                : agentName;
            const status =
              typeof message.status === "string" ? message.status : "ok";
            const summary =
              typeof message.summary === "string" ? message.summary : "Done";
            setProgress((current) => [
              ...current.filter((item) => item.agent !== agentName),
              {
                agent: agentName,
                display_name: displayName,
                status,
                summary,
              },
            ]);
          } else if (
            message.type === "workflow_complete" &&
            isRecord(message.report)
          ) {
            setReport(message.report);
            completed = true;
          } else if (
            message.type === "workflow_error" &&
            typeof message.message === "string"
          ) {
            throw new Error(message.message);
          }
        }

        if (done) break;
      }

      if (!completed) throw new Error("The analysis ended before a report was returned.");
      await loadRuns();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Analysis failed.");
    } finally {
      setBusy(false);
    }
  }

  const scorecard = isRecord(report?.scorecard) ? report.scorecard : null;
  const pitch = isRecord(report?.pitch) ? report.pitch : null;
  const investorPitch = isRecord(report?.investor_pitch) ? report.investor_pitch : null;
  const product = isRecord(report?.product) ? report.product : null;
  const plan = isRecord(report?.plan) ? report.plan : null;
  const market = isRecord(report?.market) ? report.market : null;
  const competitors = Array.isArray(report?.competitors) ? report.competitors : [];
  const riskRegister = isRecord(report?.risk_register) ? report.risk_register : null;
  const feasibilityReport = isRecord(report?.feasibility_report)
    ? report.feasibility_report
    : null;
  const evidenceItems = Array.isArray(report?.evidence)
    ? report.evidence.filter(
        (item): item is JsonRecord =>
          isRecord(item) && typeof item.id === "string",
      )
    : [];
  const successfulSources = evidenceItems.filter((item) => item.status === "ok");
  const rawFinanceModel = isRecord(report?.finance_model) ? report.finance_model : null;
  const ownerDecision = isRecord(report?.owner_decision)
    ? report.owner_decision
    : isRecord(rawFinanceModel?.owner_decision)
      ? rawFinanceModel.owner_decision
      : null;
  const financeInputs = isRecord(report?.finance_inputs) ? report.finance_inputs : null;
  const financePlaceholders = Array.isArray(report?.finance_placeholder_fields)
    ? report.finance_placeholder_fields.filter(
        (field): field is string => typeof field === "string",
      )
    : [];
  const issueHistory = Array.isArray(report?.issue_history)
    ? report.issue_history.filter(isRecord)
    : [];
  const completedAgents = AGENTS.filter((agent) =>
    progress.some(
      (item) => item.agent === agent.id && item.status !== "running",
    ),
  ).length;
  const needsValidation = (
    feasibilityReport?.validation_required === true
    || scorecard?.insufficient_data === true
    || rawFinanceModel?.status === "insufficient_data"
    || rawFinanceModel?.status === "invalid_inputs"
    || rawFinanceModel?.scenario_status === "insufficient_data"
    || rawFinanceModel?.scenario_status === "invalid_inputs"
  );

  function validationItems() {
    const candidates: string[] = [];
    const add = (value: unknown) => {
      if (typeof value === "string" && value.trim()) candidates.push(value.trim());
    };
    const addList = (value: unknown) => {
      if (Array.isArray(value)) value.forEach(add);
    };
    const reportItems = feasibilityReport?.validation_items;
    if (Array.isArray(reportItems) && reportItems.length) {
      return reportItems
        .filter((item): item is string => typeof item === "string" && item.trim().length > 0)
        .slice(0, 3);
    }
    addList(ownerDecision?.missing_inputs);
    addList(rawFinanceModel?.scenario_missing_inputs);
    addList(rawFinanceModel?.missing_inputs);
    addList(rawFinanceModel?.scenario_validation_issues);
    addList(rawFinanceModel?.validation_issues);
    const unique = [...new Set(candidates)];
    if (unique.length) {
      return unique.slice(0, 3).map((item) =>
        financeFieldLabel(item, true).replace(/^./, (letter) => letter.toUpperCase()),
      );
    }
    return [
      "Confirm a realistic selling price with local evidence.",
      "Validate monthly demand and operating capacity.",
      "Obtain itemized local cost quotes.",
    ];
  }

  const planningAssumptions = isRecord(rawFinanceModel?.planning_assumptions)
    ? rawFinanceModel.planning_assumptions
    : null;
  const hasFlowerPlanning = Boolean(
    planningAssumptions && Array.isArray(planningAssumptions.price_recommendations),
  );
  const rawScenarios = isRecord(rawFinanceModel?.scenarios)
    ? rawFinanceModel.scenarios
    : {};
  const scenarioNames = ["conservative", "base", "optimistic"] as const;
  const rawScenarioRecords: Record<(typeof scenarioNames)[number], JsonRecord> = {
    conservative: isRecord(rawScenarios.conservative)
      ? rawScenarios.conservative
      : isRecord(rawScenarios.low) ? rawScenarios.low : {},
    base: isRecord(rawScenarios.base) ? rawScenarios.base : {},
    optimistic: isRecord(rawScenarios.optimistic)
      ? rawScenarios.optimistic
      : isRecord(rawScenarios.high) ? rawScenarios.high : {},
  };
  const assumptionNumber = (name: string, fallback = 0) => {
    const raw = planningAssumptions?.[name];
    if (typeof raw === "number" && Number.isFinite(raw)) return raw;
    if (isRecord(raw) && typeof raw.value === "number" && Number.isFinite(raw.value)) {
      return raw.value;
    }
    return fallback;
  };
  const editNumber = (name: string, fallback: number) => {
    const edited = optionalNumber(scenarioEdits[name] ?? "");
    return edited !== undefined && Number.isFinite(edited) ? edited : fallback;
  };
  const baseRawScenario = rawScenarioRecords.base;
  const baseFixedItems = Array.isArray(baseRawScenario.fixed_cost_items)
    ? baseRawScenario.fixed_cost_items.filter(isRecord)
    : [];
  const basePrice = assumptionNumber(
    "price_per_sale",
    typeof baseRawScenario.selling_price === "number" ? baseRawScenario.selling_price : 0,
  );
  const editablePrice = editNumber("price", basePrice);
  const editableVariableCost = editNumber(
    "variable_cost",
    assumptionNumber(
      "variable_cost_per_sale",
      typeof baseRawScenario.variable_cost_per_unit === "number"
        ? baseRawScenario.variable_cost_per_unit
        : 0,
    ),
  );
  const baseArea = assumptionNumber("area_sqft", 200);
  const editableArea = editNumber("area", baseArea);
  const baseRent = assumptionNumber(
    "monthly_rent",
    typeof baseRawScenario.monthly_rent === "number" ? baseRawScenario.monthly_rent : 0,
  );
  const rentPerSqft = assumptionNumber("rent_per_sqft_month", 0);
  const editableRent = Object.prototype.hasOwnProperty.call(scenarioEdits, "rent")
    ? editNumber("rent", baseRent)
    : Math.max(0, editableArea * rentPerSqft);
  const baseStaff = assumptionNumber("staff_count", 1);
  const editableStaff = editNumber("staff", baseStaff);
  const staffPayrollItems = baseFixedItems.filter((item) => {
    const label = `${String(item.category ?? "")} ${String(item.item ?? "")}`;
    return /salary|payroll|staff|employee|wage/i.test(label)
      && !/\b(?:owner|founder|proprietor)\b/i.test(label);
  });
  const staffPayrollTotal = staffPayrollItems.reduce(
    (sum, item) => sum + (typeof item.amount === "number" ? item.amount : 0),
    0,
  );
  const salaryPerStaff = staffPayrollItems.length && baseStaff > 0
    ? staffPayrollTotal / baseStaff
    : assumptionNumber("salary_per_staff_month", 0);
  const baseDailySales = assumptionNumber(
    "daily_sales",
    typeof baseRawScenario.monthly_volume === "number"
      ? baseRawScenario.monthly_volume / Math.max(1, assumptionNumber("operating_days_per_month", 26))
      : 0,
  );
  const editableDailySales = editNumber("daily_sales", baseDailySales);
  const operatingDays = Math.max(1, assumptionNumber("operating_days_per_month", 26));
  const workingCapitalMonths = assumptionNumber("working_capital_months", 6);
  const contingencyRate = assumptionNumber("contingency_rate", 0.12);
  const rentDepositMonths = assumptionNumber("rental_deposit_months", 0);
  const fitoutCostPerSqft = assumptionNumber("fitout_cost_per_sqft", 0);
  const otherSetupCost = assumptionNumber("other_setup_cost", 0);
  const baselineSalary = baseStaff * salaryPerStaff;
  const baseCapex = isRecord(baseRawScenario.startup_investment)
    && typeof baseRawScenario.startup_investment.capex_subtotal === "number"
    ? baseRawScenario.startup_investment.capex_subtotal
    : 0;
  const scenarioRecords: Record<(typeof scenarioNames)[number], JsonRecord> = {
    conservative: rawScenarioRecords.conservative,
    base: rawScenarioRecords.base,
    optimistic: rawScenarioRecords.optimistic,
  };
  if (hasFlowerPlanning) {
    for (const name of scenarioNames) {
      const raw = rawScenarioRecords[name];
      const sensitivity = typeof raw.selling_price_scenario_change_percent === "number"
        ? raw.selling_price_scenario_change_percent / 100
        : name === "conservative" ? -0.05 : name === "optimistic" ? 0.05 : 0;
      const price = Math.max(1, editablePrice * (1 + sensitivity));
      const variableCost = editablePrice > 0
        ? editableVariableCost * price / editablePrice
        : editableVariableCost;
      const originalRent = typeof raw.monthly_rent === "number" ? raw.monthly_rent : baseRent;
      const rentFactor = baseRent > 0 ? originalRent / baseRent : 1;
      const scenarioRent = editableRent * rentFactor;
      const originalFixed = typeof raw.monthly_fixed_costs === "number"
        ? raw.monthly_fixed_costs
        : 0;
      const originalItems = Array.isArray(raw.fixed_cost_items)
        ? raw.fixed_cost_items.filter(isRecord)
        : [];
      const hasOriginalFixedTotal = typeof raw.monthly_fixed_costs === "number";
      const originalRentTotal = originalItems
        .filter((item) => /rent/i.test(`${String(item.category ?? "")} ${String(item.item ?? "")}`))
        .reduce((sum, item) => sum + (typeof item.amount === "number" ? item.amount : 0), 0);
      const originalStaffTotal = originalItems
        .filter((item) => {
          const label = `${String(item.category ?? "")} ${String(item.item ?? "")}`;
          return /salary|payroll|staff|employee|wage/i.test(label)
            && !/\b(?:owner|founder|proprietor)\b/i.test(label);
        })
        .reduce((sum, item) => sum + (typeof item.amount === "number" ? item.amount : 0), 0);
      const originalBaseSalary = baselineSalary || originalStaffTotal;
      const staffFactor = originalBaseSalary > 0
        ? originalStaffTotal / originalBaseSalary
        : 1;
      const scenarioStaff = editableStaff * salaryPerStaff * staffFactor;
      const otherFixed = hasOriginalFixedTotal
        ? Math.max(0, originalFixed - originalRentTotal - originalStaffTotal)
        : originalItems
          .filter((item) => {
            const label = `${String(item.category ?? "")} ${String(item.item ?? "")}`;
            const staffPayroll = /salary|payroll|staff|employee|wage/i.test(label)
              && !/\b(?:owner|founder|proprietor)\b/i.test(label);
            return !/rent/i.test(label)
              && !staffPayroll
              && item.included_in_total !== false;
          })
          .reduce((sum, item) => sum + (typeof item.amount === "number" ? item.amount : 0), 0);
      const monthlyFixed = otherFixed + scenarioRent + scenarioStaff;
      const baseScenarioVolume = typeof baseRawScenario.monthly_volume === "number"
        ? baseRawScenario.monthly_volume
        : editableDailySales * operatingDays;
      const currentScenarioVolume = typeof raw.monthly_volume === "number"
        ? raw.monthly_volume
        : baseScenarioVolume * (name === "conservative" ? 0.75 : name === "optimistic" ? 1.25 : 1);
      const volumeFactor = baseScenarioVolume > 0
        ? currentScenarioVolume / baseScenarioVolume
        : 1;
      const requestedVolume = Math.max(0, editableDailySales * operatingDays * volumeFactor);
      const limits = [
        raw.reachable_monthly_demand,
        raw.monthly_capacity,
      ].filter((value): value is number => typeof value === "number" && value >= 0);
      const monthlyVolume = limits.length
        ? Math.min(requestedVolume, ...limits)
        : requestedVolume;
      const contribution = price - variableCost;
      const monthlyRevenue = price * monthlyVolume;
      const monthlyVariableCosts = variableCost * monthlyVolume;
      const monthlyProfit = contribution * monthlyVolume - monthlyFixed;
      const breakEvenMonthly = contribution > 0
        ? Math.ceil(monthlyFixed / contribution)
        : null;
      const breakEvenDaily = breakEvenMonthly !== null
        ? Math.ceil(breakEvenMonthly / operatingDays)
        : null;
      const rawInvestment = isRecord(raw.startup_investment) ? raw.startup_investment : {};
      const rawCapex = typeof rawInvestment.capex_subtotal === "number"
        ? rawInvestment.capex_subtotal
        : baseCapex;
      const capexFactor = baseCapex > 0 ? rawCapex / baseCapex : 1;
      const capex = Math.max(
        0,
        (otherSetupCost + rentDepositMonths * scenarioRent + fitoutCostPerSqft * editableArea)
          * capexFactor,
      );
      const workingCapital = monthlyFixed * workingCapitalMonths;
      const contingency = (capex + workingCapital) * contingencyRate;
      const investment = capex + workingCapital + contingency;
      const originalScenarioVariable = typeof raw.variable_cost_per_unit === "number"
        ? raw.variable_cost_per_unit
        : 0;
      const variableScale = originalScenarioVariable > 0
        ? variableCost / originalScenarioVariable
        : 0;
      const ramp = Array.isArray(raw.ramp_up_factors)
        ? raw.ramp_up_factors.filter((value): value is number => typeof value === "number")
        : [];
      let cumulative = -investment;
      let payback: number | null = null;
      const cashFlow: JsonRecord[] = [];
      for (let index = 0; index < Math.min(24, ramp.length); index += 1) {
        const factor = ramp[index];
        const units = monthlyVolume * factor;
        const revenue = price * units;
        const monthlyCosts = variableCost * units;
        const net = revenue - monthlyCosts - monthlyFixed;
        cumulative += net;
        if (payback === null && cumulative >= 0) payback = index + 1;
        cashFlow.push({
          month: index + 1,
          ramp_factor: factor,
          units,
          revenue,
          variable_costs: monthlyCosts,
          fixed_costs: monthlyFixed,
          net_cash_flow: net,
          cumulative_cash_flow: cumulative,
        });
      }
      const fixedCostItems = originalItems.map((item) => {
        const label = `${String(item.category ?? "")} ${String(item.item ?? "")}`;
        const oldAmount = typeof item.amount === "number" ? item.amount : 0;
        if (/rent/i.test(label) && originalRentTotal > 0) {
          return { ...item, amount: oldAmount * scenarioRent / originalRentTotal };
        }
        if (/salary|payroll|staff|employee|wage/i.test(label) && originalStaffTotal > 0) {
          return { ...item, amount: oldAmount * scenarioStaff / originalStaffTotal };
        }
        return item;
      });
      const startupItems = Array.isArray(rawInvestment.items)
        ? rawInvestment.items.filter(isRecord).map((item) => {
            const label = `${String(item.category ?? "")} ${String(item.item ?? "")}`;
            if (/deposit|security/i.test(label) && rentDepositMonths > 0) {
              return { ...item, amount: rentDepositMonths * scenarioRent };
            }
            if (/fit.?out|interior|display|shelving/i.test(label) && fitoutCostPerSqft > 0) {
              return { ...item, amount: fitoutCostPerSqft * editableArea };
            }
            return item;
          })
        : [];
      const variableItems = Array.isArray(raw.variable_cost_items)
        ? raw.variable_cost_items.filter(isRecord).map((item) => ({
            ...item,
            amount: typeof item.amount === "number" ? item.amount * variableScale : item.amount,
          }))
        : [];
      const grossMargin = monthlyRevenue > 0
        ? (monthlyRevenue - monthlyVariableCosts) / monthlyRevenue * 100
        : null;
      scenarioRecords[name] = {
        ...raw,
        selling_price: price,
        selling_price_label: "founder_edit",
        selling_price_basis: "Edited in the report; recalculated locally without rerunning research agents.",
        monthly_volume: monthlyVolume,
        requested_monthly_volume: requestedVolume,
        monthly_volume_label: "planning_assumption",
        monthly_volume_basis: limits.length && monthlyVolume < requestedVolume
          ? "On-screen daily-sales assumption capped by the lower estimated demand or capacity; validate with a local pilot."
          : "On-screen daily-sales planning assumption; not a sales forecast.",
        monthly_fixed_costs: monthlyFixed,
        monthly_rent: scenarioRent,
        fixed_cost_items: fixedCostItems,
        variable_cost_per_unit: variableCost,
        variable_cost_percent: price > 0 ? variableCost / price * 100 : null,
        variable_cost_label: "founder_edit",
        variable_cost_basis: "Edited in the report; recalculated locally without rerunning research agents.",
        variable_cost_items: variableItems,
        monthly_revenue: monthlyRevenue,
        monthly_variable_costs: monthlyVariableCosts,
        monthly_gross_profit: monthlyRevenue - monthlyVariableCosts,
        contribution_per_unit: contribution,
        gross_margin_percent: grossMargin,
        monthly_profit: monthlyProfit,
        break_even_monthly_units: breakEvenMonthly,
        break_even_units_per_day: breakEvenDaily,
        payback_months_ramped: payback,
        payback_status: payback === null ? "not_reached" : "reached",
        payback_reason: payback === null
          ? monthlyProfit <= 0
            ? "Not reached: monthly operating profit is not positive in this scenario."
            : "Not reached within the modeled 24-month ramp-up and cash-flow horizon."
          : `Recovered the initial investment in month ${payback} using the 24-month ramped cash-flow method.`,
        cash_flow_24m: cashFlow,
        month_24_cumulative_cash_flow: cumulative,
        startup_investment: {
          ...rawInvestment,
          items: startupItems,
          capex_subtotal: capex,
          working_capital_6m: workingCapital,
          contingency,
          total_investment_required: investment,
        },
      };
    }
  }
  const financeModel: JsonRecord | null = rawFinanceModel
    ? {
        ...rawFinanceModel,
        scenarios: scenarioRecords,
        ...(hasFlowerPlanning ? {
          monthly_revenue: scenarioRecords.base.monthly_revenue,
          operating_profit_loss: scenarioRecords.base.monthly_profit,
          break_even_monthly_units: scenarioRecords.base.break_even_monthly_units,
          break_even_units_per_operating_day: scenarioRecords.base.break_even_units_per_day,
          contribution_margin_per_unit: scenarioRecords.base.contribution_per_unit,
          contribution_margin_percent: scenarioRecords.base.gross_margin_percent,
          monthly_fixed_costs: scenarioRecords.base.monthly_fixed_costs,
          monthly_cash_burn: typeof scenarioRecords.base.monthly_profit === "number"
            ? Math.max(0, -scenarioRecords.base.monthly_profit)
            : null,
        } : {}),
      }
    : null;

  function citations(ids: unknown) {
    if (!Array.isArray(ids)) return null;
    const validIds = ids.filter((id): id is string => typeof id === "string");
    if (!validIds.length) return null;
    return (
      <span className="report-citations" aria-label="Evidence sources">
        {validIds.map((id) => (
          <a
            href={`#source-${encodeURIComponent(id)}`}
            key={id}
            onClick={() => {
              if (sourceDisclosureRef.current) sourceDisclosureRef.current.open = true;
            }}
          >
            [{id}]
          </a>
        ))}
      </span>
    );
  }

  function renderFeasibilitySection(key: string, title: string) {
    const section = feasibilityReport?.[key];
    if (!isRecord(section)) return null;
    const questions = Array.isArray(section.open_questions)
      ? section.open_questions.filter(
          (question): question is string => typeof question === "string",
        )
      : [];
    const hasStatements = REPORT_CATEGORIES.some(({ key: category }) =>
      Array.isArray(section[category]) && section[category].some(isRecord),
    );
    if (!hasStatements && !questions.length) return null;
    return (
      <section className="feasibility-section" key={key}>
        <h3>{title}</h3>
        {REPORT_CATEGORIES.map(({ key: category, label }) => {
          const statements = Array.isArray(section[category])
            ? section[category].filter(isRecord)
            : [];
          if (!statements.length) return null;
          return (
            <div className="report-classification" key={category}>
              <h4>{label}</h4>
              <ul>
                {statements.map((statement, index) => (
                  <li key={`${category}-${index}`}>
                    <p>{typeof statement.text === "string" ? statement.text : ""}</p>
                    {typeof statement.basis === "string" && statement.basis && (
                      <p className="claim-basis">Basis: {statement.basis}</p>
                    )}
                    {citations(statement.evidence_ids)}
                  </li>
                ))}
              </ul>
            </div>
          );
        })}
        {questions.length > 0 && (
          <div className="report-open-questions">
            <h4>Missing information / questions</h4>
            <ul>{questions.map((question, index) => <li key={index}>{question}</li>)}</ul>
          </div>
        )}
      </section>
    );
  }

  function renderInvestorPitchSection(key: string, title: string) {
    const section = investorPitch?.[key];
    if (!isRecord(section)) return null;
    const hasStatements = REPORT_CATEGORIES.some(({ key: category }) =>
      Array.isArray(section[category]) && section[category].some(isRecord),
    );
    if (!hasStatements) return null;
    return (
      <section className="feasibility-section pitch-section" key={key}>
        <h3>{title}</h3>
        {REPORT_CATEGORIES.map(({ key: category, label }) => {
          const statements = Array.isArray(section[category])
            ? section[category].filter(isRecord)
            : [];
          if (!statements.length) return null;
          return (
            <div className="report-classification" key={category}>
              <h4>{label}</h4>
              <ul>
                {statements.map((statement, index) => (
                  <li key={`${category}-${index}`}>
                    <p>{typeof statement.text === "string" ? statement.text : ""}</p>
                    {typeof statement.basis === "string" && statement.basis && (
                      <p className="claim-basis">Basis: {statement.basis}</p>
                    )}
                    {citations(statement.evidence_ids)}
                  </li>
                ))}
              </ul>
            </div>
          );
        })}
      </section>
    );
  }

  function renderInvestorPitchSlide(key: string, title: string) {
    const section = investorPitch?.[key];
    if (!isRecord(section)) return null;
    const currency = typeof financeModel?.currency === "string"
      ? financeModel.currency
      : "INR";
    const baseScenario = scenarioRecords.base;
    const investment = isRecord(baseScenario.startup_investment)
      ? baseScenario.startup_investment
      : {};
    const modeledMonthlyVolume = typeof baseScenario.monthly_volume === "number"
      ? baseScenario.monthly_volume
      : null;
    const modeledDailySales = modeledMonthlyVolume !== null
      ? modeledMonthlyVolume / operatingDays
      : null;
    const payback = typeof baseScenario.payback_months_ramped === "number"
      ? `${formatNumber(baseScenario.payback_months_ramped)} months`
      : "not reached within the modeled ramp";
    const paybackReason = typeof baseScenario.payback_reason === "string"
      ? baseScenario.payback_reason.trim().replace(/[.!?]+$/, "")
      : "";
    if (hasFlowerPlanning && key === "financials_and_assumptions") {
      return (
        <section className="feasibility-section pitch-section pitch-slide" key={key}>
          <h3>{title}</h3>
          <ul>
            <li>
              Base bouquet price {typeof baseScenario.selling_price === "number" && baseScenario.selling_price > 0
                ? `${formatCurrency(baseScenario.selling_price, currency)} per order`
                : "not estimated"}; variable cost{" "}
              {typeof baseScenario.variable_cost_per_unit === "number"
                ? `${formatCurrency(baseScenario.variable_cost_per_unit, currency)} per order`
                : "not estimated"}.
            </li>
            <li>
              At the modeled base volume of{" "}
              {modeledMonthlyVolume !== null
                ? `${formatNumber(modeledMonthlyVolume)} bouquets/month (about ${formatNumber(modeledDailySales ?? 0)} per operating day), `
                : "an unvalidated sales volume, "}
              modeled monthly revenue is{" "}
              {typeof baseScenario.monthly_revenue === "number"
                ? formatCurrency(baseScenario.monthly_revenue, currency)
                : "not estimated"} and operating profit/loss is{" "}
              {typeof baseScenario.monthly_profit === "number"
                ? formatCurrency(baseScenario.monthly_profit, currency)
                : "not estimated"} per month.
            </li>
            <li>
              Modeled payback: {payback}
              {paybackReason ? ` (${paybackReason})` : ""}. Profit and payback depend on
              reaching the modeled volume; this is a planning case, not a sales forecast.
            </li>
            <li>
              Estimated startup investment is{" "}
              {typeof investment.total_investment_required === "number"
                ? formatCurrency(investment.total_investment_required, currency)
                : "not estimated"}; break-even is{" "}
              {typeof baseScenario.break_even_units_per_day === "number"
                ? `${formatNumber(baseScenario.break_even_units_per_day)} sales per operating day`
                : "not estimated"}.
            </li>
            <li>
              These are planning assumptions, not actual traction or a forecast; validate
              demand, capacity, and supplier costs before presenting them as outcomes.
            </li>
          </ul>
        </section>
      );
    }
    if (hasFlowerPlanning && key === "funding_requirement_and_use") {
      const intake = isRecord(report?.intake) ? report.intake : null;
      const fundingAsk = typeof intake?.funding_ask === "number"
        ? formatCurrency(intake.funding_ask, currency)
        : "Not supplied; the founder must set an ask before investor discussions.";
      const capex = typeof investment.capex_subtotal === "number"
        ? formatCurrency(investment.capex_subtotal, currency)
        : "not estimated";
      const workingCapital = typeof investment.working_capital_6m === "number"
        ? formatCurrency(investment.working_capital_6m, currency)
        : "not estimated";
      const contingency = typeof investment.contingency === "number"
        ? formatCurrency(investment.contingency, currency)
        : "not estimated";
      return (
        <section className="feasibility-section pitch-section pitch-slide" key={key}>
          <h3>{title}</h3>
          <ul>
            <li>Founder-provided funding ask: {fundingAsk}</li>
            <li>Estimated setup and opening costs: {capex}</li>
            <li>Six-month working capital: {workingCapital}</li>
            <li>Planning contingency: {contingency}</li>
            <li>
              The launch budget is a spending ceiling, not proof of available cash or
              the amount being raised.
            </li>
          </ul>
        </section>
      );
    }
    if (hasFlowerPlanning && key === "funding_milestones") {
      return (
        <section className="feasibility-section pitch-section pitch-slide" key={key}>
          <h3>{title}</h3>
          <ul>
            <li>Validate bouquet prices and per-order costs with local suppliers.</li>
            <li>Run a paid Bhawarkua pilot and measure daily orders against modeled break-even.</li>
            <li>Proceed to a lease or larger setup only after the pilot and written quotes support it.</li>
          </ul>
        </section>
      );
    }
    const seen = new Set<string>();
    const bullets = REPORT_CATEGORIES.flatMap(({ key: category }) =>
      Array.isArray(section[category])
        ? section[category]
          .filter(isRecord)
          .map((statement) =>
            typeof statement.text === "string" ? statement.text.trim() : "",
          )
          .filter((text) => {
            const normalized = text.toLowerCase();
            if (!text || seen.has(normalized)) return false;
            seen.add(normalized);
            return true;
          })
        : [],
    ).slice(0, 5);
    if (!bullets.length) return null;
    return (
      <section className="feasibility-section pitch-section pitch-slide" key={key}>
        <h3>{title}</h3>
        <ul>
          {bullets.map((text, index) => <li key={`${key}-${index}`}>{text}</li>)}
        </ul>
      </section>
    );
  }

  function renderFlowerPriceSummary() {
    if (!hasFlowerPlanning || !Array.isArray(planningAssumptions?.price_recommendations)) {
      return null;
    }
    const everyday = planningAssumptions.price_recommendations
      .filter(isRecord)
      .find((item) => item.product === "Everyday bouquet");
    if (!everyday) return null;
    const price = editablePrice > 0 ? editablePrice : null;
    const variableCost = editableVariableCost >= 0 ? editableVariableCost : null;
    const contribution = price !== null && variableCost !== null
      ? price - variableCost
      : null;
    const marketRange = Array.isArray(everyday.market_range)
      && everyday.market_range.length === 2
      && everyday.market_range.every((value) => typeof value === "number")
      ? `${formatCurrency(Number(everyday.market_range[0]), "INR")}–${formatCurrency(Number(everyday.market_range[1]), "INR")}`
      : "Not enough comparable local prices to establish a range.";
    return (
      <section className="decision-section price-recommendation-summary">
        <h3>Suggested price: test before launch</h3>
        <p>
          Everyday bouquet:{" "}
          <strong>{price === null ? "Not estimated" : `${formatCurrency(price, "INR")} per order`}</strong>.
          {" "}Market range: {marketRange}
        </p>
        <p>
          {contribution === null
            ? "Margin per order is not estimated."
            : `Estimated contribution after variable cost: ${formatCurrency(contribution, "INR")} per order (${formatNumber(price ? contribution / price * 100 : 0)}%).`}
          {" "}{typeof everyday.margin_check === "string" ? everyday.margin_check : ""}
        </p>
        <p>
          {typeof everyday.basis === "string"
            ? everyday.basis
            : "Planning assumption; confirm with comparable local offers and customer tests."}
        </p>
      </section>
    );
  }

  function collectClaims(
    sectionKeys: string[],
    categories: string[],
    limit: number,
  ) {
    const claims: { text: string; label: string; key: string }[] = [];
    const seen = new Set<string>();
    for (const sectionKey of sectionKeys) {
      const section = feasibilityReport?.[sectionKey];
      if (!isRecord(section)) continue;
      for (const category of categories) {
        const statements = Array.isArray(section[category])
          ? section[category].filter(isRecord)
          : [];
        for (const statement of statements) {
          if (typeof statement.text !== "string" || !statement.text.trim()) continue;
          const text = statement.text.trim();
          const normalized = text.toLocaleLowerCase();
          if (seen.has(normalized)) continue;
          seen.add(normalized);
          claims.push({
            text,
            label: CLAIM_LABELS[category] ?? "Report finding",
            key: category,
          });
          if (claims.length >= limit) return claims;
        }
      }
    }
    return claims;
  }

  function renderDecisionPoints(
    claims: { text: string; label: string; key: string }[],
    emptyMessage: string,
    ordered = false,
  ) {
    if (!claims.length) return <p className="decision-empty">{emptyMessage}</p>;
    const List = ordered ? "ol" : "ul";
    return (
      <List className="decision-points">
        {claims.map((claim, index) => (
          <li key={`${claim.key}-${index}`}>
            <span className={`decision-label decision-label-${claim.key}`}>
              {claim.label}
            </span>
            <span>{claim.text}</span>
          </li>
        ))}
      </List>
    );
  }

  function financialMetrics() {
    const currency = typeof financeInputs?.currency === "string"
      ? financeInputs.currency
      : typeof plan?.currency === "string"
        ? plan.currency
        : "INR";
    const priceClaim = isRecord(financeInputs?.price) ? financeInputs.price : null;
    const productPricing = isRecord(product?.pricing_hypothesis)
      ? product.pricing_hypothesis
      : null;
    const priceDescriptor = [
      productPricing?.unit,
      priceClaim?.basis,
    ].filter((value): value is string => typeof value === "string").join(" ");
    const restaurantModel = financeModel?.model_type === "restaurant";
    const unitModel = ["transactional", "services"].includes(
      String(financeModel?.model_type),
    );
    const orderUnits = restaurantModel || usesOrderUnits(priceDescriptor);
    const metrics: { label: string; value: string; status: string }[] = [];
    const addCurrencyMetric = (name: string, status = "Scenario estimate") => {
      const value = financeModel?.[name];
      if (typeof value !== "number") return;
      metrics.push({
        label: financeFieldLabel(name, orderUnits),
        value: formatCurrency(value, currency),
        status,
      });
    };

    if (hasFlowerPlanning) {
      const base = scenarioRecords.base;
      const investment = isRecord(base.startup_investment)
        ? base.startup_investment
        : {};
      const requiredInvestment = investment.total_investment_required;
      const setupCosts = investment.capex_subtotal;
      if (typeof requiredInvestment === "number") {
        metrics.push({
          label: "Estimated startup investment",
          value: formatCurrency(requiredInvestment, currency),
          status: "Setup, working capital, and contingency planning estimate",
        });
      } else if (typeof setupCosts === "number") {
        metrics.push({
          label: "Estimated setup costs",
          value: formatCurrency(setupCosts, currency),
          status: "Working capital and contingency are not yet estimated",
        });
      }
      if (typeof base.break_even_units_per_day === "number") {
        metrics.push({
          label: "Break-even bouquet sales",
          value: `You need about ${formatNumber(base.break_even_units_per_day)} sales a day to break even`,
          status: "Calculated from price, per-order cost, and fixed costs; independent of the sales forecast",
        });
      }
      const price = base.selling_price;
      const variableCost = base.variable_cost_per_unit;
      if (typeof price === "number" && price > 0 && typeof variableCost === "number") {
        metrics.push({
          label: "Price and cost per bouquet",
          value: `${formatCurrency(price, currency)} price · ${formatCurrency(variableCost, currency)} cost · ${formatCurrency(price - variableCost, currency)} contribution`,
          status: "Shared price and cost assumptions used by finance, report, and pitch",
        });
      }
      if (typeof base.monthly_fixed_costs === "number") {
        metrics.push({
          label: "Estimated fixed costs per month",
          value: formatCurrency(base.monthly_fixed_costs, currency),
          status: "Planning estimate; confirm rent, staffing, and other bills",
        });
      }
      if (typeof base.monthly_profit === "number") {
        const modeledDailySales = typeof base.monthly_volume === "number"
          ? base.monthly_volume / operatingDays
          : editableDailySales;
        metrics.push({
          label: "Modeled monthly operating profit / loss",
          value: formatCurrency(base.monthly_profit, currency),
          status: `At about ${formatNumber(modeledDailySales)} sales per day; depends on reaching this volume`,
        });
      }
      return metrics.slice(0, 5);
    }

    if (restaurantModel) {
      if (!["ready", "underfunded"].includes(String(financeModel?.status))) {
        return metrics;
      }
      addCurrencyMetric("monthly_revenue");
      const contribution = financeModel?.contribution_margin_per_order;
      const marginPercent = financeModel?.contribution_margin_percent;
      if (typeof contribution === "number" && typeof marginPercent === "number") {
        metrics.push({
          label: financeFieldLabel("contribution_margin_per_order", orderUnits),
          value: `${formatCurrency(contribution, currency)} / order · ${formatNumber(marginPercent)}%`,
          status: "Calculated from price less variable cost per order",
        });
      }
      const breakEven = financeModel?.break_even_monthly_orders;
      const dailyBreakEven = financeModel?.break_even_orders_per_operating_day;
      if (typeof breakEven === "number" && typeof dailyBreakEven === "number") {
        metrics.push({
          label: financeFieldLabel("break_even_monthly_orders", orderUnits),
          value: `${formatNumber(breakEven)} / month · ${formatNumber(dailyBreakEven)} / operating day`,
          status: "Scenario estimate",
        });
      }
      const profitLoss = financeModel?.operating_profit_loss;
      if (typeof profitLoss === "number") {
        metrics.push({
          label: financeFieldLabel("operating_profit_loss", orderUnits),
          value: `${formatCurrency(profitLoss, currency)} / month`,
          status: "Scenario estimate",
        });
      }
      const runway = financeModel?.runway_months;
      const monthlyCashBurn = financeModel?.monthly_cash_burn;
      metrics.push({
        label: financeFieldLabel("runway_months", orderUnits),
        value: typeof runway === "number"
          ? `${formatNumber(runway)} months`
          : financeModel?.status === "underfunded"
            ? "Unavailable: capital shortfall"
            : typeof monthlyCashBurn === "number" && monthlyCashBurn === 0
              ? "Not applicable: modeled operations are not loss-making"
              : "Not available",
        status: "Scenario estimate",
      });
      return metrics.slice(0, 5);
    }

    if (unitModel) {
      if (!["ready", "underfunded"].includes(String(financeModel?.status))) {
        return metrics;
      }
      addCurrencyMetric("monthly_revenue");
      const contribution = financeModel?.contribution_margin_per_unit;
      const marginPercent = financeModel?.contribution_margin_percent;
      const unit = typeof financeInputs?.unit === "string" ? financeInputs.unit : "unit";
      if (typeof contribution === "number" && typeof marginPercent === "number") {
        metrics.push({
          label: `Contribution per ${unit}`,
          value: `${formatCurrency(contribution, currency)} / ${unit} · ${formatNumber(marginPercent)}%`,
          status: "Calculated from price less variable cost",
        });
      }
      const breakEven = financeModel?.break_even_monthly_units;
      const dailyBreakEven = financeModel?.break_even_units_per_operating_day;
      if (typeof breakEven === "number") {
        metrics.push({
          label: `Break-even ${unit}s per month`,
          value: typeof dailyBreakEven === "number"
            ? `${formatNumber(breakEven)} / month · ${formatNumber(dailyBreakEven)} / operating day`
            : `${formatNumber(breakEven)} / month`,
          status: "Scenario estimate",
        });
      }
      const profitLoss = financeModel?.operating_profit_loss;
      if (typeof profitLoss === "number") {
        metrics.push({
          label: "Operating profit / loss",
          value: `${formatCurrency(profitLoss, currency)} / month`,
          status: "Scenario estimate",
        });
      }
      const runway = financeModel?.runway_months;
      const monthlyCashBurn = financeModel?.monthly_cash_burn;
      metrics.push({
        label: financeFieldLabel("runway_months", unitModel),
        value: typeof runway === "number"
          ? `${formatNumber(runway)} months`
          : financeModel?.status === "underfunded"
            ? "Unavailable: capital shortfall"
            : typeof monthlyCashBurn === "number" && monthlyCashBurn === 0
              ? "Not applicable: modeled operations are not loss-making"
              : "Not available",
        status: "Scenario estimate",
      });
      return metrics.slice(0, 5);
    }

    addCurrencyMetric("monthly_revenue");
    const volumeClaim = isRecord(financeInputs?.monthly_orders)
      ? financeInputs.monthly_orders
      : isRecord(financeInputs?.expected_customers)
        ? financeInputs.expected_customers
      : null;
    if (typeof volumeClaim?.value === "number") {
      metrics.push({
        label: financeFieldLabel(
          isRecord(financeInputs?.monthly_orders) ? "monthly_orders" : "expected_customers",
          orderUnits,
        ),
        value: `${formatNumber(volumeClaim.value)} / month`,
        status: claimProvenanceLabel(volumeClaim),
      });
    }
    const breakEven = financeModel?.break_even_monthly_orders
      ?? financeModel?.break_even_customers;
    if (typeof breakEven === "number") {
      metrics.push({
        label: financeFieldLabel(
          financeModel?.break_even_monthly_orders !== undefined
            ? "break_even_monthly_orders"
            : "break_even_customers",
          orderUnits,
        ),
        value: formatNumber(breakEven),
        status: "Scenario estimate",
      });
    }
    const runway = financeModel?.runway_months;
    if (typeof runway === "number") {
      metrics.push({
        label: financeFieldLabel("runway_months", orderUnits),
        value: `${formatNumber(runway)} months`,
        status: "Scenario estimate",
      });
    }
    const margin = financeModel?.gross_margin;
    const marginClaim = isRecord(financeInputs?.gross_margin)
      ? financeInputs.gross_margin
      : null;
    if (typeof margin === "number") {
      metrics.push({
        label: financeFieldLabel("gross_margin", orderUnits),
        value: `${formatNumber(margin * 100)}%`,
        status: marginClaim ? claimProvenanceLabel(marginClaim) : "Model input",
      });
    } else if (typeof marginClaim?.value === "number") {
      metrics.push({
        label: financeFieldLabel("gross_margin", orderUnits),
        value: `${formatNumber(marginClaim.value * 100)}%`,
        status: claimProvenanceLabel(marginClaim),
      });
    }
    if (metrics.length < 5) {
      addCurrencyMetric("fixed_monthly_costs", "Input estimate");
    }
    return metrics.slice(0, 5);
  }

  function renderFinancialSnapshot() {
    const metrics = financialMetrics();
    const financeStatus = typeof financeModel?.status === "string"
      ? financeModel.status
      : null;
    return (
      <section className="decision-section">
        <h3>Financial snapshot</h3>
        <p className="decision-note">
          Scenario estimates and input assumptions are not actual results.
        </p>
        {financeStatus === "underfunded" && (
          <p className="finance-status-message">
            Initial investment exceeds available capital; cash runway is unavailable.
          </p>
        )}
        {metrics.length ? (
          <div className="decision-metrics">
            {metrics.map((metric, index) => (
              <article className="decision-metric" key={`${metric.label}-${index}`}>
                <span>{metric.label}</span>
                <strong>{metric.value}</strong>
                <small>{metric.status}</small>
              </article>
            ))}
          </div>
        ) : (
          needsValidation
            ? null
            : <p className="decision-empty">Not enough financial inputs to show a useful scenario.</p>
        )}
      </section>
    );
  }

  function renderFlowerAssumptions() {
    if (!hasFlowerPlanning || !planningAssumptions) return null;
    const fields = [
      {
        key: "price",
        label: "Everyday bouquet price (INR/order)",
        value: editablePrice,
        step: "1",
        basis: planningAssumptions.price_per_sale,
      },
      {
        key: "variable_cost",
        label: "Variable cost (INR/order)",
        value: editableVariableCost,
        step: "1",
        basis: planningAssumptions.variable_cost_per_sale,
      },
      {
        key: "rent",
        label: "Monthly rent (INR)",
        value: editableRent,
        step: "100",
        basis: planningAssumptions.monthly_rent,
      },
      {
        key: "area",
        label: "Shop area (sq ft)",
        value: editableArea,
        step: "10",
        basis: planningAssumptions.area_sqft,
      },
      {
        key: "staff",
        label: "Paid staff count",
        value: editableStaff,
        step: "1",
        basis: {
          basis: `${formatCurrency(salaryPerStaff, "INR")} monthly pay per staff member; owner pay ${
            planningAssumptions.owner_pay_included === true ? "included" : "excluded"
          }.`,
        },
      },
      {
        key: "daily_sales",
        label: "Mature sales per operating day",
        value: editableDailySales,
        step: "1",
        basis: planningAssumptions.daily_sales,
      },
    ];
    const recommendations = Array.isArray(planningAssumptions.price_recommendations)
      ? planningAssumptions.price_recommendations.filter(isRecord)
      : [];
    const displayRecommendations = recommendations.map((item) => {
      if (item.product !== "Everyday bouquet") return item;
      const contribution = editablePrice - editableVariableCost;
      return {
        ...item,
        suggested_price: editablePrice,
        variable_cost_per_order: editableVariableCost,
        margin_per_order: contribution,
        margin_percent: editablePrice > 0 ? contribution / editablePrice * 100 : null,
        margin_check: editablePrice > 0 && contribution / editablePrice * 100 < 40
          ? "Below the 40% planning gross-margin target; review supplier costs or test a different product/price."
          : "At or above the 40% planning gross-margin target; confirm with actual orders and supplier invoices.",
      };
    });
    return (
      <section className="finance-assumptions">
        <h3>Editable planning assumptions</h3>
        <p>
          Changes recalculate the scenarios in this browser only; research agents are not rerun.
          Sales are capped at the lower modeled demand or shop capacity. These are planning cases,
          not actual results.
        </p>
        <div className="finance-assumption-grid">
          {fields.map((field) => {
            const basis = isRecord(field.basis) && typeof field.basis.basis === "string"
              ? field.basis.basis
              : isRecord(field.basis) && typeof field.basis.label === "string"
                ? field.basis.label
                : "Planning assumption; confirm before launch.";
            return (
              <label className="finance-assumption" key={field.key}>
                <span>{field.label}</span>
                <input
                  type="number"
                  min={field.key === "price" ? "1" : "0"}
                  step={field.step}
                  value={scenarioEdits[field.key] ?? String(field.value)}
                  onChange={(event) => setScenarioEdits((current) => ({
                    ...current,
                    [field.key]: event.target.value,
                  }))}
                />
                <small>{basis}</small>
              </label>
            );
          })}
        </div>
        {displayRecommendations.length > 0 && (
          <div className="price-recommendations">
            <h4>Product price suggestions</h4>
            {displayRecommendations.map((item) => {
              const recommended = typeof item.suggested_price === "number"
                && item.suggested_price > 0
                ? formatCurrency(item.suggested_price, "INR")
                : "No price estimate";
              const marketRange = Array.isArray(item.market_range)
                && item.market_range.length === 2
                && item.market_range.every((value) => typeof value === "number")
                ? `${formatCurrency(Number(item.market_range[0]), "INR")}–${formatCurrency(Number(item.market_range[1]), "INR")}`
                : "No comparable local range";
              const marginText = typeof item.margin_percent === "number"
                ? ` (${formatNumber(item.margin_percent)}%).`
                : ".";
              const sources = Array.isArray(item.sources)
                ? item.sources.filter(isRecord)
                : [];
              return (
                <article key={String(item.product)}>
                  <strong>{String(item.product)}</strong>
                  <p>
                    {String(item.label ?? "Suggested price: test before launch")}: {recommended};
                    {" "}market range: {marketRange}.
                    {typeof item.margin_per_order === "number"
                      ? ` Margin per order: ${formatCurrency(item.margin_per_order, "INR")}${marginText}`
                      : " Margin per order is not estimated."}
                  </p>
                  <p>{String(item.basis ?? item.margin_check ?? "")} {String(item.margin_check ?? "")}</p>
                  {sources.length > 0 && (
                    <ul>
                      {sources.map((source, index) => (
                        <li key={`${String(source.competitor)}-${index}`}>
                          {String(source.competitor)} — {formatCurrency(Number(source.price), "INR")}
                          {typeof source.url === "string" && (
                            <> · <a href={source.url} target="_blank" rel="noreferrer">Source</a></>
                          )}
                        </li>
                      ))}
                    </ul>
                  )}
                </article>
              );
            })}
          </div>
        )}
      </section>
    );
  }

  function renderFinanceDetails() {
    if (
      !financeInputs
      && (!financeModel || !Object.keys(financeModel).length)
      && !financePlaceholders.length
    ) return null;
    const currency = typeof financeInputs?.currency === "string"
      ? financeInputs.currency
      : typeof plan?.currency === "string"
        ? plan.currency
        : "INR";
    const priceClaim = isRecord(financeInputs?.price) ? financeInputs.price : null;
    const priceDescriptor = [
      priceClaim?.unit,
      priceClaim?.basis,
    ].filter((value): value is string => typeof value === "string").join(" ");
    const orderUnits = ["restaurant", "transactional"].includes(
      String(financeModel?.model_type),
    )
      || usesOrderUnits(priceDescriptor);
    const financeUnit = String(financeModel?.unit ?? "unit");
    const financeUnitPlural = financeUnit.toLowerCase().endsWith("s")
      ? financeUnit
      : `${financeUnit}s`;
    const isSubscription = plan?.revenue_model === "subscription"
      || financeModel?.model_type === "subscription";
    const rawOwnerDecision = isRecord(report?.owner_decision)
      ? report.owner_decision
      : isRecord(financeModel?.owner_decision)
        ? financeModel.owner_decision
        : null;
    return (
      <section className="report-section finance-details">
        {renderFeasibilitySection("financial_feasibility", "Financial feasibility")}
        <h3>Inputs and scenario calculations</h3>
        {financeInputs ? (
          <div className="finance-input-grid">
            {Object.entries(financeInputs).map(([name, rawClaim]) => {
              if (!isRecord(rawClaim) || typeof rawClaim.value !== "number") return null;
              let value = formatNumber(rawClaim.value);
              if ([
                "price",
                "price_per_unit",
                "cac",
                "fixed_monthly_costs",
                "funds_available",
                "variable_cost_per_order",
                "variable_cost_per_unit",
                "initial_investment",
              ].includes(name)) {
                value = formatCurrency(rawClaim.value, currency);
                if (name === "fixed_monthly_costs") value += " / month";
                if (name === "variable_cost_per_order") value += " / order";
                if (name === "variable_cost_per_unit") value += ` / ${financeInputs.unit ?? "unit"}`;
              } else if (name === "gross_margin" || name === "monthly_churn") {
                value = `${formatNumber(rawClaim.value * 100)}%`;
              } else if (name === "build_months") {
                value = `${formatNumber(rawClaim.value)} months`;
              } else if (name === "expected_customers" || name === "monthly_orders" || name === "monthly_units") {
                value = `${formatNumber(rawClaim.value)} / month`;
              } else if (name === "operating_days_per_month") {
                value = `${formatNumber(rawClaim.value)} days / month`;
              }
              if ((name === "price" || name === "price_per_unit") && typeof rawClaim.unit === "string" && rawClaim.unit) {
                value += ` ${rawClaim.unit}`;
              }
              return (
                <div className="finance-input" key={name}>
                  <strong>{financeFieldLabel(name, orderUnits)}</strong>
                  <span>{value}</span>
                  <span className={`claim-tag ${
                    rawClaim.tag === "evidence"
                      ? "verified"
                      : rawClaim.tag === "user_input"
                        ? "founder"
                        : "assumed"
                  }`}>
                    {claimProvenanceLabel(rawClaim)}
                  </span>
                  {typeof rawClaim.basis === "string" && <small>{rawClaim.basis}</small>}
                  {citations(rawClaim.evidence_id ? [rawClaim.evidence_id] : [])}
                </div>
              );
            })}
          </div>
        ) : financePlaceholders.length > 0 ? (
          <p>Some model inputs are placeholders, not forecasts: {financePlaceholders.map((name) => financeFieldLabel(name, orderUnits)).join(", ")}.</p>
        ) : null}
        {renderFlowerAssumptions()}
        {Object.values(scenarioRecords).some((scenario) => Object.keys(scenario).length > 0) && (
          <>
            <h3>Conservative, base, and optimistic finance scenarios</h3>
            <p>
              These are scenario comparisons, not actual results or a growth forecast.
              Values inherit the source and estimate labels shown in the assumptions below.
              Payback uses the 24-month ramped cash-flow method only; missing payback
              values include the reason they were not reached or calculated.
            </p>
            {typeof scenarioRecords.base.break_even_units_per_day === "number" && (
              <p className="finance-status-message">
                At the base assumptions, you need about{" "}
                <strong>{formatNumber(scenarioRecords.base.break_even_units_per_day)} sales a day</strong>{" "}
                to break even. Profit and payback depend on reaching that volume; validate
                demand and capacity before treating them as forecasts.
              </p>
            )}
            <div className="table-scroll">
              <table className="report-data-table finance-scenario-table">
                <thead>
                  <tr>
                    <th scope="col">Metric</th>
                    {scenarioNames.map((name) => (
                      <th scope="col" key={`finance-scenario-${name}`}>
                        {name === "base" ? "BASE" : name.toUpperCase()}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {[
                    {
                      label: `Selling price per ${financeUnit}`,
                      value: (scenario: JsonRecord) =>
                        typeof scenario.selling_price === "number" && scenario.selling_price > 0
                          ? `${formatCurrency(scenario.selling_price, currency)} / ${financeUnit} (${typeof scenario.selling_price_scenario_change_percent === "number" ? `${scenario.selling_price_scenario_change_percent > 0 ? "+" : ""}${formatNumber(scenario.selling_price_scenario_change_percent)}% vs base` : "base"})`
                          : "Not estimated",
                    },
                    {
                      label: `Estimated ${financeUnitPlural} / month`,
                      value: (scenario: JsonRecord) => {
                        if (typeof scenario.monthly_volume !== "number") {
                          return "Not estimated";
                        }
                        const demand = typeof scenario.reachable_monthly_demand === "number"
                          ? `; reachable demand ${formatNumber(scenario.reachable_monthly_demand)}`
                          : "";
                        const capacity = typeof scenario.monthly_capacity === "number"
                          ? `; capacity ${formatNumber(scenario.monthly_capacity)}`
                          : "";
                        return `${formatNumber(scenario.monthly_volume)}${demand}${capacity}`;
                      },
                    },
                    {
                      label: "Total startup investment",
                      value: (scenario: JsonRecord) => {
                        const investment = isRecord(scenario.startup_investment)
                          ? scenario.startup_investment
                          : {};
                        return typeof investment.total_investment_required === "number"
                          ? formatCurrency(investment.total_investment_required, currency)
                          : "Not estimated";
                      },
                    },
                    {
                      label: "Capital expenditure subtotal",
                      value: (scenario: JsonRecord) => {
                        const investment = isRecord(scenario.startup_investment)
                          ? scenario.startup_investment
                          : {};
                        return typeof investment.capex_subtotal === "number"
                          ? formatCurrency(investment.capex_subtotal, currency)
                          : "Not estimated";
                      },
                    },
                    {
                      label: "Six-month working capital",
                      value: (scenario: JsonRecord) => {
                        const investment = isRecord(scenario.startup_investment)
                          ? scenario.startup_investment
                          : {};
                        return typeof investment.working_capital_6m === "number"
                          ? formatCurrency(investment.working_capital_6m, currency)
                          : "Not estimated";
                      },
                    },
                    {
                      label: "Contingency",
                      value: (scenario: JsonRecord) => {
                        const investment = isRecord(scenario.startup_investment)
                          ? scenario.startup_investment
                          : {};
                        return typeof investment.contingency === "number"
                          ? formatCurrency(investment.contingency, currency)
                          : "Not estimated";
                      },
                    },
                    {
                      label: "Monthly revenue",
                      value: (scenario: JsonRecord) =>
                        typeof scenario.monthly_revenue === "number"
                          ? `${formatCurrency(scenario.monthly_revenue, currency)} / month`
                          : "Not estimated",
                    },
                    {
                      label: "Monthly operating profit / loss",
                      value: (scenario: JsonRecord) =>
                        typeof scenario.monthly_profit === "number"
                          ? `${formatCurrency(scenario.monthly_profit, currency)} / month`
                          : "Not estimated",
                    },
                    {
                      label: "Monthly variable costs",
                      value: (scenario: JsonRecord) =>
                        typeof scenario.monthly_variable_costs === "number"
                          ? `${formatCurrency(scenario.monthly_variable_costs, currency)} / month`
                          : "Not estimated",
                    },
                    {
                      label: "Variable cost per unit",
                      value: (scenario: JsonRecord) =>
                        typeof scenario.variable_cost_per_unit === "number"
                          ? `${formatCurrency(scenario.variable_cost_per_unit, currency)} / ${financeUnit}`
                          : "Not estimated",
                    },
                    {
                      label: "Variable cost as a share of price",
                      value: (scenario: JsonRecord) =>
                        typeof scenario.variable_cost_percent === "number"
                          ? `${formatNumber(scenario.variable_cost_percent)}%`
                          : "Not estimated",
                    },
                    {
                      label: "Gross margin",
                      value: (scenario: JsonRecord) =>
                        typeof scenario.gross_margin_percent === "number"
                          ? `${formatNumber(scenario.gross_margin_percent)}%`
                          : "Not estimated",
                    },
                    {
                      label: "Owner pay",
                      value: (scenario: JsonRecord) =>
                        scenario.owner_pay_included === true
                          ? "Included in monthly fixed costs"
                          : scenario.owner_pay_included === false
                            ? "Excluded from monthly fixed costs"
                            : "Not confirmed",
                    },
                    {
                      label: "Ramp-up",
                      value: (scenario: JsonRecord) => {
                        const factors = Array.isArray(scenario.ramp_up_factors)
                          ? scenario.ramp_up_factors
                          : [];
                        const first = factors[0];
                        const mature = factors[8];
                        return typeof first === "number" && typeof mature === "number"
                          ? `Month 1: ${formatNumber(first * 100)}%; month 9 onward: ${formatNumber(mature * 100)}%`
                          : "Not estimated";
                      },
                    },
                    {
                      label: "Expected acquisition cost per new customer",
                      value: (scenario: JsonRecord) =>
                        typeof scenario.expected_acquisition_cost_per_new_customer === "number"
                          ? `${formatCurrency(scenario.expected_acquisition_cost_per_new_customer, currency)} / new customer`
                          : "Not estimated",
                    },
                    {
                      label: `Break-even ${financeUnitPlural} / month`,
                      value: (scenario: JsonRecord) =>
                        typeof scenario.break_even_monthly_units === "number"
                          ? formatNumber(scenario.break_even_monthly_units)
                          : "Not estimated",
                    },
                    ...(!isSubscription ? [{
                      label: `Break-even ${financeUnitPlural} / operating day`,
                      value: (scenario: JsonRecord) =>
                        typeof scenario.break_even_units_per_day === "number"
                          ? formatNumber(scenario.break_even_units_per_day)
                          : "Not estimated",
                    }] : []),
                    {
                      label: "Payback period",
                      value: (scenario: JsonRecord) => {
                        if (typeof scenario.payback_months_ramped === "number") {
                          return `${formatNumber(scenario.payback_months_ramped)} months`;
                        }
                        const reason = typeof scenario.payback_reason === "string"
                          ? scenario.payback_reason
                          : "No payback estimate is available.";
                        return reason.toLowerCase().startsWith("not calculated")
                          ? `Not calculated — ${reason}`
                          : `Not reached — ${reason}`;
                      },
                    },
                  ].map((row) => (
                    <tr key={row.label}>
                      <th scope="row">{row.label}</th>
                      {scenarioNames.map((name) => (
                        <td key={`${row.label}-${name}`}>
                          {row.value(scenarioRecords[name])}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {scenarioNames.flatMap((name) =>
              ([
                ["industry_margin_comparison", "Gross margin"],
                ["industry_payback_comparison", "Payback"],
              ] as const).flatMap(([field, metric]) => {
                const comparison = isRecord(scenarioRecords[name][field])
                    ? scenarioRecords[name][field]
                    : null;
                if (
                    !comparison
                    || comparison.status !== "outside_sourced_range"
                ) return [];
                return [(
                    <p className="finance-status-message" key={`${name}-${field}`}>
                      {name} {metric.toLowerCase()} falls outside the sourced industry
                      range; validate comparability before relying on this scenario.
                      {citations(comparison.evidence_id ? [comparison.evidence_id] : [])}
                    </p>
                )];
              }),
            )}
            <h4>Base-scenario cost provenance</h4>
            <p>
              Modeled cost items retain source links or their estimate basis. These are
              planning estimates, not quotes or actual spending.
            </p>
            {(() => {
              const base = scenarioRecords.base;
              const investment = isRecord(base.startup_investment)
                ? base.startup_investment
                : {};
              const fixedCostItems = Array.isArray(base.fixed_cost_items)
                ? base.fixed_cost_items
                : [];
              const itemGroups = [
                {
                  name: "One-time startup cost",
                  unit: "",
                  items: Array.isArray(investment.items) ? investment.items : [],
                },
                {
                  name: "Monthly fixed cost",
                  unit: " / month",
                  items: fixedCostItems.filter(
                    (item) => !isRecord(item) || item.included_in_total !== false,
                  ),
                },
                {
                  name: "Monthly rate excluded until required quantity is known",
                  unit: "",
                  items: fixedCostItems.filter(
                    (item) => isRecord(item) && item.included_in_total === false,
                  ),
                },
                {
                  name: "Per-unit variable cost",
                  unit: ` / ${financeUnit}`,
                  items: Array.isArray(base.variable_cost_items) ? base.variable_cost_items : [],
                },
              ];
              const acquisitionItem: JsonRecord = {
                item: "Expected acquisition cost per new customer",
                amount: base.expected_acquisition_cost_per_new_customer,
                label: base.acquisition_cost_label,
                basis: base.acquisition_cost_basis,
                url: base.acquisition_cost_url,
              };
              const rows = [
                ...itemGroups.flatMap((group) =>
                group.items.filter(isRecord).map((item) => ({
                  group: group.name,
                  unit: group.unit,
                  item,
                })),
                ),
                {
                  group: "Customer acquisition cost",
                  unit: " / new customer",
                  item: acquisitionItem,
                },
              ];
              return rows.length > 0 ? (
                <div className="table-scroll">
                  <table className="report-data-table finance-cost-table">
                    <thead>
                      <tr>
                        <th scope="col">Cost item</th>
                        <th scope="col">Base amount</th>
                        <th scope="col">Provenance</th>
                      </tr>
                    </thead>
                    <tbody>
                      {rows.map(({ group, unit, item }, index) => {
                        const url = typeof item.url === "string" ? item.url : null;
                        const label = typeof item.label === "string" ? item.label : "estimate";
                        const basis = typeof item.basis === "string" && item.basis
                          ? item.basis
                          : "Basis not supplied; verify before commitment.";
                        return (
                          <tr key={`finance-cost-${index}`}>
                            <th scope="row">
                              {group}: {String(item.item ?? item.category ?? "Unspecified cost")}
                            </th>
                            <td>
                              {typeof item.amount === "number"
                                ? `${formatCurrency(item.amount, currency)}${unit}`
                                : "Not estimated"}
                            </td>
                            <td>
                              {label === "sourced" && url ? (
                                <a href={url} target="_blank" rel="noreferrer">Source</a>
                              ) : label === "sourced" ? (
                                "Source URL unavailable"
                              ) : label === "founder_input" ? (
                                <>Founder input: {basis}</>
                              ) : (
                                <>Estimate: {basis}</>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              ) : <p>No itemized scenario costs were available.</p>;
            })()}
          </>
        )}
        {rawOwnerDecision && (
          <section className="owner-decision-block">
            <h3>Owner decision and staged commitment</h3>
            <p>
              <strong>{String(rawOwnerDecision.verdict ?? "Decision unavailable")}</strong>
              {typeof rawOwnerDecision.max_commit_now === "number"
                ? ` · Maximum to commit now: ${formatCurrency(rawOwnerDecision.max_commit_now, currency)}`
                : ""}
            </p>
            {Array.isArray(rawOwnerDecision.reasons) && (
              <ul>
                {rawOwnerDecision.reasons
                  .filter((reason): reason is string => typeof reason === "string")
                  .map((reason, index) => <li key={`decision-reason-${index}`}>{reason}</li>)}
              </ul>
            )}
            {Array.isArray(rawOwnerDecision.staged_spending)
              && rawOwnerDecision.staged_spending.filter(isRecord).length > 0 && (
              <div className="table-scroll">
                <table className="report-data-table">
                  <thead>
                    <tr>
                      <th scope="col">Stage</th>
                      <th scope="col">Amount</th>
                      <th scope="col">Purpose</th>
                      <th scope="col">Go test</th>
                      <th scope="col">Stop test</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rawOwnerDecision.staged_spending.filter(isRecord).map((stage, index) => (
                      <tr key={`spending-stage-${index}`}>
                        <th scope="row">{String(stage.name ?? `Stage ${index + 1}`)}</th>
                        <td>
                          {typeof stage.amount === "number"
                            ? formatCurrency(stage.amount, currency)
                            : "Not estimated"}
                        </td>
                        <td>{String(stage.purpose ?? "Not supplied")}</td>
                        <td>{String(stage.go_test ?? "Not supplied")}</td>
                        <td>{String(stage.stop_test ?? "Not supplied")}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            {isRecord(rawOwnerDecision.funding_options) && (
              <div className="funding-options">
                {Object.entries(rawOwnerDecision.funding_options).map(([name, option]) => {
                  if (!isRecord(option)) return null;
                  const amount = typeof option.amount === "number"
                    ? option.amount
                    : typeof option.amount_needed === "number"
                      ? option.amount_needed
                      : typeof option.principal === "number"
                        ? option.principal
                        : null;
                  return (
                    <p key={`funding-option-${name}`}>
                      <strong>{name.replace(/_/g, " ")}:</strong>{" "}
                      {amount !== null ? formatCurrency(amount, currency) : "Not estimated"}
                      {typeof option.monthly_emi === "number"
                        ? ` · illustrative EMI ${formatCurrency(option.monthly_emi, currency)} / month`
                        : ""}
                      {typeof option.basis === "string" ? ` · ${option.basis}` : ""}
                      {typeof option.rate_basis === "string" ? ` · ${option.rate_basis}` : ""}
                    </p>
                  );
                })}
              </div>
            )}
          </section>
        )}
        {financeModel && (
          <div className="finance-model-grid">
            {Object.entries(financeModel).map(([name, value]) => {
              if (name === "projection" && Array.isArray(value)) {
                return value.filter(isRecord).map((year, index) => (
                  <div className="finance-metric" key={`${name}-${index}`}>
                    <strong>Year {String(year.year ?? index + 1)} scenario</strong>
                    <span>
                      Revenue: {typeof year.revenue === "number"
                        ? formatCurrency(year.revenue, currency)
                        : "Unavailable"}
                    </span>
                    {typeof year.customers === "number" && (
                      <small>
                        Monthly {orderUnits ? "orders / meals" : "paying customers"} held at{" "}
                        {formatNumber(year.customers)}.
                      </small>
                    )}
                  </div>
                ));
              }
              if (typeof value !== "number") return null;
              let formattedValue = formatNumber(value);
              if ([
                "monthly_revenue",
                "monthly_variable_costs",
                "monthly_gross_profit",
                "monthly_acquisition_spend",
                "ltv",
                "fixed_monthly_costs",
                "operating_profit_loss",
                "monthly_operating_profit_loss",
                "monthly_cash_burn",
                "capital_shortfall",
                "capital_after_initial_investment",
              ].includes(name)) {
                formattedValue = formatCurrency(value, currency);
                if ([
                  "monthly_revenue",
                  "monthly_variable_costs",
                  "monthly_gross_profit",
                  "monthly_acquisition_spend",
                  "fixed_monthly_costs",
                  "operating_profit_loss",
                  "monthly_operating_profit_loss",
                  "monthly_cash_burn",
                ].includes(name)) formattedValue += " / month";
              } else if (name === "contribution_margin_per_order" || name === "contribution_margin_per_unit") {
                formattedValue = `${formatCurrency(value, currency)} / ${
                  name === "contribution_margin_per_order"
                    ? "order"
                    : typeof financeInputs?.unit === "string"
                      ? financeInputs.unit
                      : "unit"
                }`;
              } else if (name === "contribution_margin_percent") {
                formattedValue = `${formatNumber(value)}%`;
              } else if (["runway_months", "payback_months"].includes(name)) {
                formattedValue = `${formatNumber(value)} months`;
              } else if (name === "ltv_cac") {
                formattedValue = `${formatNumber(value)}x`;
              } else if (name === "break_even_customers") {
                formattedValue = formatNumber(value);
              } else if (name === "monthly_customer_acquisitions") {
                formattedValue = `${formatNumber(value)} customers / month`;
              } else if (name === "break_even_monthly_orders") {
                formattedValue = `${formatNumber(value)} orders / month`;
              } else if (name === "break_even_monthly_units") {
                formattedValue = `${formatNumber(value)} ${typeof financeInputs?.unit === "string" ? financeInputs.unit : "units"} / month`;
              } else if (name === "break_even_orders_per_operating_day") {
                formattedValue = `${formatNumber(value)} orders / operating day`;
              } else if (name === "break_even_units_per_operating_day") {
                formattedValue = `${formatNumber(value)} ${typeof financeInputs?.unit === "string" ? financeInputs.unit : "units"} / operating day`;
              }
              return (
                <div className="finance-metric" key={name}>
                  <strong>{financeFieldLabel(name, orderUnits)}</strong>
                  <span>{formattedValue}</span>
                  <small>Scenario estimate based on the inputs above.</small>
                </div>
              );
            })}
          </div>
        )}
        {typeof financeModel?.acquisition_cost_method === "string" && (
          <p className="finance-caveat">{financeModel.acquisition_cost_method}</p>
        )}
        {Array.isArray(financeModel?.projection) && (
          <p className="finance-caveat">
            The projection holds monthly sales volume flat across years; it is a
            scenario, not a growth forecast or actual performance.
          </p>
        )}
      </section>
    );
  }

  function renderCompetitorDetails() {
    const competitorSection = renderFeasibilitySection(
      "competitor_intelligence",
      "Competitor intelligence",
    );
    if (!competitors.length && !competitorSection) return null;
    return (
      <div className="report-section">
        {competitorSection}
        {competitors.length ? (
          <>
            <h3>Competitor comparison table</h3>
            <div className="table-scroll">
              <table className="report-data-table">
                <thead>
                  <tr>
                    <th scope="col">Competitor</th>
                    <th scope="col">Type</th>
                    <th scope="col">Location</th>
                    <th scope="col">Pricing evidence</th>
                    <th scope="col">Source record</th>
                  </tr>
                </thead>
                <tbody>
                  {competitors.filter(isRecord).map((item, index) => (
                    <tr key={`competitor-row-${index}`}>
                      <th scope="row">{String(item.name ?? `Competitor ${index + 1}`)}</th>
                      <td>{String(item.competitor_type ?? "Not classified")}</td>
                      <td>{String(item.location ?? item.region_note ?? "Not supplied")}</td>
                      <td>{String(item.pricing_text ?? item.price_range ?? "Not verified")}</td>
                      <td>
                        {Array.isArray(item.evidence_ids)
                          ? item.evidence_ids.filter((id): id is string => typeof id === "string").join(", ")
                          : "No cited evidence"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <h3>Competitor profiles and supporting detail</h3>
            <div className="competitor-detail-list">
            {competitors.map((rawCompetitor, index) => {
              if (!isRecord(rawCompetitor)) return null;
              const name = typeof rawCompetitor.name === "string"
                ? rawCompetitor.name
                : `Competitor ${index + 1}`;
              const competitorUrl = typeof rawCompetitor.url === "string"
                && /^https?:\/\//i.test(rawCompetitor.url)
                ? rawCompetitor.url
                : "";
              const supportingUrl = typeof rawCompetitor.supporting_url === "string"
                && /^https?:\/\//i.test(rawCompetitor.supporting_url)
                ? rawCompetitor.supporting_url
                : "";
              const supportClass = typeof rawCompetitor.support_class === "string"
                ? {
                    official_or_product_page: "Official or product page",
                    third_party_list: "Third-party listing",
                    article: "Article",
                    other: "Other source type",
                  }[rawCompetitor.support_class] ?? "Other source type"
                : "";
              return (
                <article className="competitor-detail" key={`${name}-${index}`}>
                  <h4>{name}</h4>
                  {supportClass && <small>{supportClass}</small>}
                  {typeof rawCompetitor.region_note === "string" && <p>{rawCompetitor.region_note}</p>}
                  {competitorUrl && <a href={competitorUrl} target="_blank" rel="noreferrer">Product website</a>}
                  {supportingUrl && <a href={supportingUrl} target="_blank" rel="noreferrer">Supporting source</a>}
                  {typeof rawCompetitor.pricing_text === "string" && <p><strong>Pricing:</strong> {rawCompetitor.pricing_text}</p>}
                  {typeof rawCompetitor.gap === "string" && rawCompetitor.gap && <p><strong>Potential gap:</strong> {rawCompetitor.gap}</p>}
                  {(["strengths", "weaknesses"] as const).map((field) => {
                    const items = Array.isArray(rawCompetitor[field])
                      ? rawCompetitor[field].filter((item): item is string => typeof item === "string")
                      : [];
                    return items.length ? (
                      <div key={field}>
                        <strong>{field === "strengths" ? "Strengths" : "Limitations"}</strong>
                        <ul>{items.map((item, itemIndex) => <li key={itemIndex}>{item}</li>)}</ul>
                      </div>
                    ) : null;
                  })}
                  {citations(rawCompetitor.evidence_ids)}
                </article>
              );
            })}
            </div>
          </>
        ) : (
          <p>No specific competitor profiles were available for this run.</p>
        )}
      </div>
    );
  }

  function renderDecisionSummary() {
    const summary = isRecord(feasibilityReport?.decision_summary)
      ? feasibilityReport.decision_summary
      : null;
    if (!summary || needsValidation || hasFlowerPlanning) return null;
    const currency = typeof summary.currency === "string" ? summary.currency : "INR";
    const unit = typeof summary.unit === "string" ? summary.unit : "unit";
    const pluralUnit = unit.toLowerCase().endsWith("s") ? unit : `${unit}s`;
    const scenarioNames = ["conservative", "base", "optimistic"] as const;
    const range = (value: unknown) => isRecord(value) ? value : {};
    const investment = range(summary.investment_required);
    const breakEven = range(summary.break_even_monthly_units);
    const dailyBreakEven = range(summary.break_even_units_per_day);
    const payback = range(summary.payback_months);
    const metricRows = [
      {
        label: "Initial capital required",
        values: investment,
        format: (value: unknown) =>
          typeof value === "number" ? formatCurrency(value, currency) : "Not estimated",
      },
      {
        label: `Break-even ${pluralUnit} / month`,
        values: breakEven,
        format: (value: unknown) =>
          typeof value === "number" ? formatNumber(value) : "Not estimated",
      },
      ...((plan?.revenue_model === "subscription") ? [] : [{
        label: `Break-even ${pluralUnit} / operating day`,
        values: dailyBreakEven,
        format: (value: unknown) =>
          typeof value === "number" ? formatNumber(value) : "Not estimated",
      }]),
      {
        label: "Payback",
        values: payback,
        format: (value: unknown) =>
          typeof value === "number" ? `${formatNumber(value)} months` : "Not estimated",
      },
    ];
    const topRisks = Array.isArray(summary.top_risks)
      ? summary.top_risks.filter((item): item is string => typeof item === "string")
      : [];
    const nextActions = Array.isArray(summary.next_actions)
      ? summary.next_actions.filter((item): item is string => typeof item === "string")
      : [];
    return (
      <section className="report-section report-decision-summary">
        <h3>Decision summary</h3>
        <p>
          <strong>
            {needsValidation
              ? "Validate first"
              : typeof summary.verdict === "string"
                ? summary.verdict
                : "Not available"}
          </strong>
          {typeof summary.data_confidence === "number"
            ? ` · ${Math.round(summary.data_confidence * 100)}% data confidence`
            : ""}
        </p>
        {typeof summary.payback_method === "string" && (
          <p>Payback method: {summary.payback_method}.</p>
        )}
        <div className="table-scroll">
          <table className="report-data-table">
            <thead>
              <tr>
                <th scope="col">Metric</th>
                {scenarioNames.map((scenario) => (
                  <th scope="col" key={scenario}>
                    {scenario === "base" ? "BASE" : scenario.toUpperCase()}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {metricRows.map((row) => (
                <tr key={row.label}>
                  <th scope="row">{row.label}</th>
                  {scenarioNames.map((scenario) => {
                    const legacyName = scenario === "conservative"
                      ? "low"
                      : scenario === "optimistic"
                        ? "high"
                        : scenario;
                    const value = row.values[scenario] !== undefined
                      ? row.values[scenario]
                      : row.values[legacyName];
                    const explanations = isRecord(summary.payback_explanations)
                      ? summary.payback_explanations
                      : {};
                    const explanation = typeof explanations[scenario] === "string"
                      ? explanations[scenario]
                      : "";
                    const paybackValue = typeof value === "number"
                      ? row.format(value)
                      : explanation.toLowerCase().startsWith("not calculated")
                        ? "Not calculated"
                        : "Not reached";
                    return (
                    <td key={scenario}>
                      {row.label === "Payback" ? paybackValue : row.format(value)}
                      {row.label === "Payback"
                        && explanation
                        && (
                          <small className="metric-explanation">
                            {explanation}
                          </small>
                        )}
                    </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {topRisks.length > 0 && (
          <>
            <h4>Top risks</h4>
            <ol>{topRisks.map((item, index) => <li key={`summary-risk-${index}`}>{item}</li>)}</ol>
          </>
        )}
        {nextActions.length > 0 && (
          <>
            <h4>Next actions</h4>
            <ol>{nextActions.map((item, index) => <li key={`summary-action-${index}`}>{item}</li>)}</ol>
          </>
        )}
      </section>
    );
  }

  function renderEvidenceDetails() {
    return (
      <details className="report-disclosure" ref={sourceDisclosureRef}>
        <summary>Research sources and evidence ({evidenceItems.length})</summary>
        <div className="report-section source-list">
          <p>{successfulSources.length} successful sources from {evidenceItems.length} research records.</p>
          {evidenceItems.length ? (
            <ol>
              {evidenceItems.map((source) => {
                const id = String(source.id);
                const url = typeof source.url === "string" ? source.url : "";
                const safeUrl = /^https?:\/\//i.test(url) ? url : "";
                return (
                  <li id={`source-${encodeURIComponent(id)}`} key={id}>
                    <strong>{String(source.source ?? "Source")} · {id}</strong>
                    <span>
                      {source.status !== "ok"
                        ? "Unavailable"
                        : source.evidence_type === "customer_validation"
                          ? "Primary customer validation"
                          : source.evidence_type === "market_indicator"
                            ? "Market indicator — not customer validation"
                            : "Secondary research — not customer validation"}
                    </span>
                    <span>
                      {typeof source.fetched_at === "string"
                        ? `Retrieved ${formatDate(source.fetched_at)}`
                        : "Retrieval date unavailable"}
                    </span>
                    {safeUrl
                      ? <a href={safeUrl} target="_blank" rel="noreferrer">{safeUrl}</a>
                      : <span>Source URL unavailable</span>}
                    {typeof source.snippet === "string" && source.snippet && <p>{source.snippet}</p>}
                  </li>
                );
              })}
            </ol>
          ) : (
            <p>No external research records were returned.</p>
          )}
        </div>
      </details>
    );
  }

  function renderScoreDetails() {
    if (
      needsValidation
      || !scorecard
      || !isRecord(scorecard.criteria)
      || !Object.keys(scorecard.criteria).length
    ) return null;
    return (
      <details className="report-disclosure">
        <summary>Scoring breakdown and confidence method</summary>
        <section className="report-section score-explanation">
          <p>Weighted score dimensions, criteria, evidence inputs, and confidence method.</p>
          <div className="score-dimensions">
            {Object.entries(scorecard.criteria).map(([name, rawCriterion]) => {
              if (!isRecord(rawCriterion)) return null;
              const value = typeof rawCriterion.value === "number"
                ? rawCriterion.value
                : null;
              const weight = typeof rawCriterion.weight === "number"
                ? rawCriterion.weight
                : null;
              const inputs = isRecord(rawCriterion.inputs) ? rawCriterion.inputs : {};
              const evidenceIds = [
                ...(Array.isArray(inputs.evidence_ids) ? inputs.evidence_ids : []),
                ...(Array.isArray(inputs.supporting_evidence_ids)
                  ? inputs.supporting_evidence_ids
                  : []),
              ];
              return (
                <details className="score-dimension" key={name}>
                  <summary>
                    <strong>{humanize(name)}</strong>
                    <span>{value === null ? "—" : `${value}/5`}</span>
                    <small>{weight === null ? "" : `${Math.round(weight * 100)}% weight`}</small>
                  </summary>
                  {typeof rawCriterion.rule === "string" && <p>{rawCriterion.rule}</p>}
                  <dl>
                    {Object.entries(inputs).map(([inputName, inputValue]) => (
                      <div key={inputName}>
                        <dt>{humanize(inputName)}</dt>
                        <dd>{Array.isArray(inputValue)
                          ? inputValue.map(String).join(", ") || "None"
                          : typeof inputValue === "object" && inputValue !== null
                            ? JSON.stringify(inputValue)
                            : String(inputValue ?? "Not available")}</dd>
                      </div>
                    ))}
                  </dl>
                  {citations(evidenceIds)}
                </details>
              );
            })}
          </div>
          {isRecord(scorecard.confidence_inputs) && (
            <div className="confidence-explanation">
              <strong>Confidence method</strong>
              {typeof scorecard.confidence_inputs.formula === "string" && (
                <p>{scorecard.confidence_inputs.formula}</p>
              )}
              <p>
                Successful evidence: {String(scorecard.confidence_inputs.successful_evidence ?? "—")}
                {" / "}{String(scorecard.confidence_inputs.total_evidence ?? "—")};
                healthy core agents: {String(scorecard.confidence_inputs.healthy_core_nodes ?? "—")}
                {" / "}{String(scorecard.confidence_inputs.core_node_count ?? "—")}.
              </p>
            </div>
          )}
        </section>
      </details>
    );
  }

  function renderMarketDetails() {
    if (!market) return null;
    const insights = [
      ...(Array.isArray(market.demand_signals) ? market.demand_signals : []),
      ...(Array.isArray(market.pain_points) ? market.pain_points : []),
    ].filter(isRecord);
    const estimate = isRecord(market.market_size_estimate)
      ? market.market_size_estimate
      : null;
    if (
      !market.summary
      && !estimate
      && !market.trend_direction
      && typeof market.relative_index !== "number"
      && !insights.length
    ) return null;
    return (
      <section className="report-section">
        <h3>Additional market research</h3>
        {typeof market.summary === "string" && <p>{market.summary}</p>}
        {estimate && typeof estimate.value === "number" && (
          <p>
            Market-size estimate: {formatCurrency(
              estimate.value,
              typeof estimate.currency === "string" ? estimate.currency : "INR",
            )} ({estimate.tag === "evidence" ? "evidence-backed input" : "unverified estimate"})
            {typeof estimate.basis === "string" ? ` — ${estimate.basis}` : ""}
          </p>
        )}
        {typeof market.trend_direction === "string" && (
          <p>Observed trend: {humanize(market.trend_direction)}.</p>
        )}
        {typeof market.relative_index === "number" && (
          <p>Relative search-interest index: {formatNumber(market.relative_index)}.</p>
        )}
        {insights.length > 0 && (
          <ul className="report-detail-list">
            {insights.map((insight, index) => (
              <li key={index}>
                {typeof insight.text === "string" ? insight.text : ""}
                {citations(insight.evidence_ids)}
              </li>
            ))}
          </ul>
        )}
      </section>
    );
  }

  function renderRiskRegisterDetails() {
    if (!legacyRiskItems.length) return null;
    const exposures = Array.isArray(report?.risk_exposure)
      ? report.risk_exposure.filter(isRecord)
      : [];
    return (
      <details className="report-disclosure">
        <summary>Risk register and mitigations ({legacyRiskItems.length})</summary>
        <div className="report-section">
          {legacyRiskItems.map((risk, index) => {
            const exposure = exposures.find((item) => item.description === risk.description);
            return (
              <article className="risk-detail" key={index}>
                <h4>{typeof risk.description === "string" ? risk.description : "Risk"}</h4>
                <p>
                  {typeof risk.category === "string" ? humanize(risk.category) : "Business risk"}
                  {" · Likelihood "}{String(risk.likelihood ?? "—")}/5
                  {" · Impact "}{String(risk.impact ?? "—")}/5
                  {exposure && typeof exposure.exposure === "number"
                    ? ` · Exposure ${exposure.exposure}/25`
                    : ""}
                  {risk.assumption === true ? " · Assumption-based" : ""}
                </p>
                {typeof risk.mitigation === "string" && <p><strong>Mitigation:</strong> {risk.mitigation}</p>}
                {citations(risk.evidence_ids)}
              </article>
            );
          })}
          {riskRegister && typeof riskRegister.regulatory_notes === "string"
            && riskRegister.regulatory_notes && (
              <p><strong>Regulatory notes:</strong> {riskRegister.regulatory_notes}</p>
            )}
        </div>
      </details>
    );
  }

  const defaultCategories = [
    "verified_evidence",
    "estimates",
    "assumptions",
    "recommendations",
  ];
  const businessClaims = collectClaims(
    ["executive_summary", "business_model", "differentiation"],
    defaultCategories,
    3,
  );
  const marketClaims = collectClaims(
    ["market_opportunity", "competitor_intelligence"],
    defaultCategories,
    3,
  );
  const actionClaims = collectClaims(
    ["prioritized_next_steps", "validation_experiments", "mvp_roadmap", "go_to_market"],
    ["recommendations", "assumptions", "estimates"],
    4,
  );
  const finalClaims = collectClaims(
    ["final_recommendation"],
    ["recommendations", "verified_evidence", "estimates", "assumptions"],
    2,
  );
  const riskRecords = Array.isArray(riskRegister?.risks)
    ? riskRegister.risks.filter(isRecord)
      .sort((left, right) =>
        (Number(right.likelihood) * Number(right.impact))
        - (Number(left.likelihood) * Number(left.impact)),
      )
      .slice(0, 3)
    : [];
  const riskClaims = riskRecords.length
    ? riskRecords.map((risk, index) => ({
        text: typeof risk.description === "string" ? risk.description : "",
        label: risk.assumption === true ? "Assumption-based risk" : "Risk",
        key: `risk-${index}`,
      })).filter((claim) => claim.text)
    : collectClaims(["risks"], defaultCategories, 4);
  const legacyOpportunity = businessClaims.length
    ? businessClaims
    : [
        typeof pitch?.one_liner === "string" ? pitch.one_liner : "",
        typeof product?.positioning === "string" ? product.positioning : "",
      ].filter(Boolean).slice(0, 2).map((text, index) => ({
        text,
        label: index === 0 ? "Pitch" : "Positioning",
        key: `legacy-opportunity-${index}`,
      }));
  const legacyMarketClaims = marketClaims.length
    ? marketClaims
    : [
        ...(typeof market?.summary === "string" && market.summary
          ? [{ text: market.summary, label: "Market research", key: "market-summary" }]
          : []),
        ...(competitors.length
          ? [{
              text: `${competitors.length} competitor profiles are available in the detailed review.`,
              label: "Competition",
              key: "competitor-count",
            }]
          : []),
      ];
  const legacyActionClaims = actionClaims.length
    ? actionClaims
    : typeof pitch?.traction_plan === "string" && pitch.traction_plan
      ? [{ text: pitch.traction_plan, label: "Recommended", key: "legacy-action" }]
      : [];
  const knownLimitations = Array.isArray(report?.known_limitations)
    ? report.known_limitations.filter((item): item is string => typeof item === "string")
    : [];
  const pipelineWarnings = Array.isArray(report?.pipeline_warnings)
    ? report.pipeline_warnings.filter((item): item is string => typeof item === "string")
    : [];
  const beforeYouPresent = Array.from(new Set([
    ...(Array.isArray(investorPitch?.before_you_present)
      ? investorPitch.before_you_present
      : []),
    ...INVESTOR_PITCH_SECTIONS.flatMap(({ key }) => {
      const section = investorPitch?.[key];
      return isRecord(section) && Array.isArray(section.open_questions)
        ? section.open_questions
        : [];
    }),
  ].filter(
    (item): item is string => typeof item === "string" && Boolean(item.trim()),
  )));
  const legacyRiskItems = Array.isArray(riskRegister?.risks)
    ? riskRegister.risks.filter(isRecord)
    : [];

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <Link className="brand" href="/" aria-label="Venture Ledger home">
          <span className="brand-mark">V</span>
          <span>venture<span className="brand-light">ledger</span></span>
        </Link>
        <div className="workspace-label">WORKSPACE</div>
        <a className="nav-item active" href="#analyze">
          <span className="nav-icon">⌂</span> Idea analysis
        </a>
        <a className="nav-item" href="#history">
          <span className="nav-icon">◷</span> Saved analyses
        </a>
        <div className="sidebar-bottom">
          <div className="sidebar-note">Your startup’s next chapter starts with a clear plan.</div>
          <span className="version-label">VENTURE LEDGER · LOCAL PREVIEW</span>
        </div>
      </aside>

      <section className="main-area">
        <header className="topbar">
          <div className="breadcrumb">Workspace <span>/</span> Idea analysis</div>
          <div className={`connection ${health}`}>
            <span className="connection-dot" />
            {health === "online"
              ? "API connected"
              : health === "offline"
                ? "API offline"
                : "Connecting"}
          </div>
        </header>

        <div className="content">
          <section className="welcome" id="analyze">
            <div className="eyebrow"><span /> YOUR STARTUP, WITH CLARITY</div>
            <h1>Turn your idea into<br /><span>a business plan.</span></h1>
            <p className="intro">
              Get a grounded view of your market, competitors, product, finances,
              and risks — all in one place.
            </p>
          </section>

          <div className="dashboard-grid">
            <div className="primary-column">
              <form className="idea-card" onSubmit={submitIdea}>
                <label htmlFor="idea">What are you building?</label>
                <p>Describe the customer, the problem, and how your idea helps.</p>
                <textarea
                  id="idea"
                  value={idea}
                  onChange={(event) => setIdea(event.target.value)}
                  placeholder="For example: An AI platform that helps independent restaurants forecast demand and reduce food waste..."
                  minLength={10}
                  maxLength={500}
                  required
                  disabled={busy}
                />
                <div className="founder-intake-grid">
                  <label>
                    City
                    <input
                      type="text"
                      value={city}
                      onChange={(event) => setCity(event.target.value)}
                      placeholder="e.g. Indore"
                      maxLength={120}
                      disabled={busy}
                    />
                  </label>
                  <label>
                    Area or locality
                    <input
                      type="text"
                      value={area}
                      onChange={(event) => setArea(event.target.value)}
                      placeholder="e.g. Bhawarkua"
                      maxLength={120}
                      disabled={busy}
                    />
                  </label>
                  <label>
                    Launch budget (spending ceiling, not available cash)
                    <input
                      type="number"
                      min="0"
                      step="any"
                      value={budget}
                      onChange={(event) => setBudget(event.target.value)}
                      placeholder="Amount in the plan currency"
                      disabled={busy}
                    />
                  </label>
                  <label>
                    Funds actually available before launch
                    <input
                      type="number"
                      min="0"
                      step="any"
                      value={fundsAvailable}
                      onChange={(event) => setFundsAvailable(event.target.value)}
                      placeholder="Cash or capital available"
                      disabled={busy}
                    />
                  </label>
                </div>
                <label htmlFor="funding-ask">Funding amount sought (optional)</label>
                <p>
                  Enter the amount you are requesting. If left blank, the pitch will say no
                  founder-approved ask was provided; modeled startup investment is separate.
                </p>
                <input
                  id="funding-ask"
                  type="number"
                  min="0.01"
                  step="any"
                  value={fundingAsk}
                  onChange={(event) => setFundingAsk(event.target.value)}
                  placeholder="Amount in the plan currency"
                  disabled={busy}
                />
                <div className="form-footer">
                  <span>{idea.length}/500 characters</span>
                  <button type="submit" disabled={busy || idea.trim().length < 10}>
                    {busy ? "Analyzing…" : "Analyze my idea"}
                    {!busy && <span aria-hidden="true">→</span>}
                  </button>
                </div>
                {error && <div className="error-message" role="alert">{error}</div>}
                {(!llmConfigured || !searchConfigured) && health === "online" && (
                  <div className="setup-hint">
                    Live analysis needs {[
                      !llmConfigured && "an Anthropic credential or GEMINI_API_KEY",
                      !searchConfigured && "TAVILY_API_KEY",
                    ].filter(Boolean).join(" and ")} in <code>backend/.env</code>.
                  </div>
                )}
              </form>

              {busy && (
                <section className="progress-card" aria-live="polite">
                  <div className="section-heading">
                    <div>
                      <span className="eyebrow small">LIVE WORKFLOW</span>
                      <h2>Building your analysis</h2>
                    </div>
                    <span className="progress-count">{completedAgents}/{AGENTS.length} complete</span>
                  </div>
                  <div className="agent-list">
                    {AGENTS.map(({ id, name }) => {
                      const agent = progress.find((item) => item.agent === id);
                      return (
                        <div className="agent-row" key={id}>
                          <span className={`agent-indicator ${agent?.status ?? "pending"}`}>
                            {agent?.status === "ok" ? "✓" : agent?.status === "running" ? "·" : ""}
                          </span>
                          <span>{name}</span>
                          <span className="agent-summary">{agent?.summary ?? "Waiting"}</span>
                        </div>
                      );
                    })}
                  </div>
                </section>
              )}

              {report && (
                <section className="report-card">
                  <div className="section-heading">
                    <div>
                      <span className="eyebrow small">STARTUP FEASIBILITY &amp; OPPORTUNITY</span>
                      <h2>{activeDeliverable === "report" ? "Business Feasibility Report" : "Investor Pitch"}</h2>
                    </div>
                    {scorecard && !needsValidation && (
                      <div className="score-pill">
                        <strong>{String(scorecard.total ?? "—")}</strong><span>/ 5</span>
                      </div>
                    )}
                  </div>
                  <div className="verdict-row">
                    <span className="verdict">
                      {needsValidation
                        ? "Validate first"
                        : typeof scorecard?.verdict === "string"
                        ? scorecard.verdict
                        : "Not scored"}
                    </span>
                    {!needsValidation && (
                      <span className="confidence">
                        {typeof scorecard?.data_confidence === "number"
                          ? `${Math.round(scorecard.data_confidence * 100)}% confidence`
                          : "Confidence unavailable"}
                      </span>
                    )}
                  </div>
                  {needsValidation && (
                    <div className="finance-status-message">
                      <strong>Confirm before relying on this assessment:</strong>
                      <ul>
                        {validationItems().map((item, index) => (
                          <li key={`validate-first-${index}`}>{item}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  <div className="deliverable-toolbar">
                    <div className="deliverable-tabs" role="tablist" aria-label="Analysis deliverables">
                      <button
                        type="button"
                        role="tab"
                        aria-selected={activeDeliverable === "report"}
                        className={activeDeliverable === "report" ? "active" : ""}
                        onClick={() => setActiveDeliverable("report")}
                      >
                        Business Feasibility Report
                      </button>
                      <button
                        type="button"
                        role="tab"
                        aria-selected={activeDeliverable === "pitch"}
                        className={activeDeliverable === "pitch" ? "active" : ""}
                        onClick={() => setActiveDeliverable("pitch")}
                      >
                        Investor Pitch
                      </button>
                    </div>
                    <button
                      type="button"
                      className="print-report-button"
                      onClick={() => window.print()}
                    >
                      Print / Save PDF
                    </button>
                  </div>

                  {activeDeliverable === "report" ? (
                    <div className="business-report-view" role="tabpanel">
                    <div className="decision-brief">
                    <section className="decision-section">
                      <h3>Business opportunity</h3>
                      {renderDecisionPoints(
                        legacyOpportunity,
                        "A clear opportunity statement was not available.",
                      )}
                    </section>

                    {renderFlowerPriceSummary()}

                    <section className="decision-section">
                      <h3>Market and competition highlights</h3>
                      {renderDecisionPoints(
                        legacyMarketClaims,
                        "Market and competitor findings were not available.",
                      )}
                    </section>

                    {renderFinancialSnapshot()}

                    <section className="decision-section">
                      <h3>Top risks</h3>
                      {renderDecisionPoints(
                        riskClaims,
                        "No major risks were recorded in this report.",
                      )}
                    </section>

                    <section className="decision-section">
                      <h3>Recommended next actions</h3>
                      {renderDecisionPoints(
                        legacyActionClaims,
                        "No next actions were generated.",
                        true,
                      )}
                    </section>

                    <section className="decision-section final-recommendation">
                      <h3>Final recommendation</h3>
                      {renderDecisionPoints(
                        finalClaims,
                        "This report did not include a final recommendation.",
                      )}
                    </section>
                  </div>

                  <div className="report-detail-groups">
                    <details className="report-disclosure">
                      <summary>Detailed business report</summary>
                      <p className="detail-intro">
                        Structured figures are calculated from the shared analysis. Supporting evidence,
                        assumptions, and detailed agent findings remain available below.
                      </p>
                      {renderDecisionSummary()}

                      <section className="report-section ordered-report-section">
                        <h3>Business plan</h3>
                        {renderFeasibilitySection("problem_validation", "Problem validation")}
                        {renderFeasibilitySection("operational_requirements", "Operations and dependencies")}
                      </section>
                      <section className="report-section ordered-report-section">
                        <h3>Market condition</h3>
                        {renderFeasibilitySection("market_opportunity", "Market opportunity")}
                        {renderMarketDetails()}
                      </section>
                      <section className="report-section ordered-report-section">
                        <h3>Customer profile</h3>
                        {renderFeasibilitySection("customer_analysis", "Customer analysis")}
                      </section>
                      <section className="report-section ordered-report-section">
                        <h3>Competitors</h3>
                        {renderCompetitorDetails() ?? (
                          <p className="decision-empty">No detailed competitor profiles were returned.</p>
                        )}
                      </section>
                      <section className="report-section ordered-report-section">
                        <h3>Business strategy</h3>
                        {renderFeasibilitySection("business_model", "Business model and revenue")}
                        {renderFeasibilitySection("differentiation", "Differentiation")}
                      </section>
                      <section className="report-section ordered-report-section">
                        <h3>Marketing strategy</h3>
                        {renderFeasibilitySection("go_to_market", "Go-to-market strategy")}
                      </section>
                      <section className="report-section ordered-report-section">
                        <h3>Finance</h3>
                        {renderFinanceDetails() ?? (
                          <p className="decision-empty">No financial inputs or model were available.</p>
                        )}
                      </section>
                      <section className="report-section ordered-report-section">
                        <h3>Risks</h3>
                        {renderFeasibilitySection("risks", "Risk register and mitigations")}
                      </section>
                      <section className="report-section ordered-report-section">
                        <h3>Roadmap</h3>
                        {renderFeasibilitySection("mvp_roadmap", "MVP roadmap")}
                      </section>
                      <section className="report-section ordered-report-section">
                        <h3>Investor pitch summary</h3>
                        <p>
                          {investorPitch
                            ? `A separate ${investorPitch.readiness === "draft_for_review" ? "draft-for-review" : "incomplete"} investor pitch is available in the Investor Pitch tab.`
                            : "No investor pitch was returned for this analysis."}
                        </p>
                      </section>

                      <details className="report-disclosure">
                        <summary>Additional validation and recommendation detail</summary>
                        {renderFeasibilitySection("validation_experiments", "Validation experiments")}
                        {renderFeasibilitySection("prioritized_next_steps", "Prioritized next steps")}
                        {renderFeasibilitySection("final_recommendation", "Final recommendation")}
                        {renderFeasibilitySection("executive_summary", "Narrative executive summary")}
                      </details>
                    </details>

                    {renderScoreDetails()}
                    {renderRiskRegisterDetails()}
                    {renderEvidenceDetails()}

                    {(pipelineWarnings.length > 0
                      || knownLimitations.length > 0
                      || issueHistory.length > 0) && (
                      <details className="report-disclosure">
                        <summary>Appendix: pipeline warnings and analysis caveats</summary>
                        <div className="report-section">
                          {(pipelineWarnings.length > 0 || knownLimitations.length > 0) && (
                            <>
                              <h3>Pipeline warnings</h3>
                              <ul className="report-detail-list">
                                {(pipelineWarnings.length ? pipelineWarnings : knownLimitations)
                                  .map((item, index) => <li key={`pipeline-warning-${index}`}>{item}</li>)}
                              </ul>
                            </>
                          )}
                          {issueHistory.length > 0 && (
                            <>
                              <h3>Analysis notes</h3>
                              <ul className="report-detail-list">
                                {issueHistory.map((issue, index) => (
                                  <li key={`issue-${index}`}>
                                    {typeof issue.message === "string" ? issue.message : "Analysis note"}
                                  </li>
                                ))}
                              </ul>
                            </>
                          )}
                        </div>
                      </details>
                    )}
                  </div>
                  </div>
                  ) : (
                    <div className="investor-pitch-view" role="tabpanel">
                      <div className="pitch-readiness">
                        <strong>
                          {investorPitch?.readiness === "draft_for_review"
                              ? "Draft for review — evidence gaps remain"
                              : "Pitch incomplete — founder information needed"}
                        </strong>
                        <p>
                            This is a presentation draft, not an investor-ready offer.
                            The supporting appendix retains evidence classifications and
                            assumptions; confirm the checklist before sharing it.
                        </p>
                      </div>
                        {beforeYouPresent.length > 0 && (
                          <section className="report-disclosure pitch-checklist">
                            <h3>Before you present</h3>
                            <ul>
                              {beforeYouPresent.map((item, index) => (
                                <li key={`pitch-checklist-${index}`}>{item}</li>
                              ))}
                            </ul>
                          </section>
                        )}
                      {renderFinancialSnapshot()}
                      {investorPitch ? (
                        <div className="pitch-sections">
                          {INVESTOR_PITCH_SECTIONS
                            .map(({ key, title }) =>
                                renderInvestorPitchSlide(key, title),
                            )}
                            <details className="report-disclosure pitch-financial-details">
                              <summary>Appendix: evidence, assumptions, and finance detail</summary>
                              <p>
                                Narrative slides omit internal classifications. Each statement’s
                                source, assumption basis, and evidence references are retained here.
                              </p>
                              {INVESTOR_PITCH_SECTIONS.map(({ key, title }) =>
                                renderInvestorPitchSection(key, title),
                              )}
                              {renderFinanceDetails()}
                          </details>
                        </div>
                      ) : pitch ? (
                        <details className="report-disclosure">
                          <summary>Previously saved pitch summary</summary>
                          <div className="report-section">
                            {[
                              ["Venture overview", "one_liner"],
                              ["Problem", "problem"],
                              ["Solution", "solution"],
                              ["Why now", "why_now"],
                              ["Market", "market"],
                              ["Traction plan", "traction_plan"],
                              ["Funding note", "ask_note"],
                            ].map(([label, key]) => (
                              typeof pitch[key] === "string" && (
                                <p key={key}><strong>{label}:</strong> {pitch[key]}</p>
                              )
                            ))}
                          </div>
                        </details>
                      ) : (
                        <p className="decision-empty">No investor pitch was generated for this saved analysis.</p>
                      )}
                      {renderEvidenceDetails()}
                      {(pipelineWarnings.length > 0
                        || knownLimitations.length > 0
                        || issueHistory.length > 0) && (
                        <details className="report-disclosure">
                          <summary>Appendix: pipeline warnings and analysis caveats</summary>
                          <div className="report-section">
                            {(pipelineWarnings.length > 0 || knownLimitations.length > 0) && (
                              <>
                                <h3>Pipeline warnings</h3>
                                <ul className="report-detail-list">
                                  {(pipelineWarnings.length ? pipelineWarnings : knownLimitations)
                                    .map((item, index) => <li key={`pitch-limitation-${index}`}>{item}</li>)}
                                </ul>
                              </>
                            )}
                            {issueHistory.length > 0 && (
                              <>
                                <h3>Analysis notes</h3>
                                <ul className="report-detail-list">
                                  {issueHistory.map((issue, index) => (
                                    <li key={`pitch-issue-${index}`}>
                                      {typeof issue.message === "string" ? issue.message : "Analysis note"}
                                    </li>
                                  ))}
                                </ul>
                              </>
                            )}
                          </div>
                        </details>
                      )}
                    </div>
                  )}
                </section>
              )}
            </div>

            <aside className="right-column">
              <section className="info-card">
                <span className="card-kicker">YOUR AI CO-FOUNDER TEAM</span>
                <h2>Nine perspectives.<br />One clearer decision.</h2>
                <div className="team-list">
                  {["Market researcher", "Product strategist", "Financial planner", "Risk analyst"].map((role, index) => (
                    <div className="team-item" key={role}>
                      <span className={`team-avatar avatar-${index + 1}`}>{["M", "P", "F", "R"][index]}</span>
                      <span>{role}</span>
                      <span className="team-check">✓</span>
                    </div>
                  ))}
                </div>
                <div className="team-caption">Plus 5 more specialists in every analysis</div>
              </section>

              <section className="history-card" id="history">
                <div className="history-header">
                  <div>
                    <span className="eyebrow small">YOUR WORKSPACE</span>
                    <h2>Recent analyses</h2>
                  </div>
                  <span className="history-count">{runs.length}</span>
                </div>
                {runs.length === 0 ? (
                  <p className="empty-state">Your completed analyses will show up here.</p>
                ) : (
                  <ul className="runs-list">
                    {runs.slice(0, 5).map((run) => (
                      <li key={run.run_id}>
                        <button className="run-button" onClick={() => void selectRun(run.run_id)}>
                          <span className={`run-status ${run.status}`} />
                          <span className="run-details">
                            <strong>{run.idea}</strong>
                            <small>{formatDate(run.created_at)}</small>
                          </span>
                          <span className="run-arrow">→</span>
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </section>
            </aside>
          </div>
          <footer className="page-footer">
            <span>Venture Ledger</span>
            <span>Built to help founders move with confidence.</span>
          </footer>
        </div>
      </section>
    </main>
  );
}
