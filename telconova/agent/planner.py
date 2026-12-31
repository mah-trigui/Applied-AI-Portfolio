"""Keyword planner used when no language model is configured. It is NOT an LLM:
it maps common questions to tools and prints their results."""
import json
import re

from ..llm import LLMResponse, ToolCall

REGIONS = ["North", "South", "East", "West", "Central"]
SEGMENTS = {"sme": "SME", "mid": "Mid-market", "large": "Large", "public": "Public"}
CHURN_BY = ("SELECT a.{dim}, ROUND(100 * AVG(m.churned::INT), 2) AS churn_pct, SUM(m.mrr * m.churned::INT) AS lost_mrr "
            "FROM monthly m JOIN accounts a USING (account_id) WHERE m.month >= '2026-10-01' "
            "GROUP BY 1 ORDER BY churn_pct DESC")
CHURN_TREND = ("SELECT month, ROUND(100 * AVG(churned::INT), 2) AS churn_pct, COUNT(*) AS accounts "
               "FROM monthly WHERE month >= '2026-01-01' GROUP BY 1 ORDER BY 1")


def plan(question: str) -> tuple[str, dict]:
    q = question.lower()
    region = next((r for r in REGIONS if r.lower() in q), None)
    segment = next((v for k, v in SEGMENTS.items() if re.search(rf"\b{k}", q)), None)
    filters = {k: v for k, v in (("region", region), ("segment", segment)) if v}
    amount = re.search(r"(\d[\d,]*)\s*(k)?\s*(?:eur|€|euro)|budget\D{0,15}?(\d[\d,]*)\s*(k)?", q)
    budget = 20000.0
    if amount:
        number, thousands = (amount[1], amount[2]) if amount[1] else (amount[3], amount[4])
        budget = float(number.replace(",", "")) * (1000 if thousands else 1)
    if account := re.search(r"acc-\d+", q):
        return "account_risk", {"account": account[0].upper()}
    if re.search(r"\b(create|launch|save)\b.*\b(list|campaign|actions?)\b", q):
        return "create_campaign_list", {"budget_eur": budget, **filters, "note": question[:200]}
    if re.search(r"budget|who should|target|retention plan", q):
        return "retention_plan", {"budget_eur": budget, **filters}
    if re.search(r"forecast|capacity|technician|demand|hours", q):
        return "demand_forecast", {"region": region or "North"}
    if re.search(r"at.risk|likely to (churn|leave)|risky|top.*risk", q):
        return "top_risk_accounts", filters
    if re.search(r"churn.*by (region|segment|industry)", q):
        return "run_sql", {"sql": CHURN_BY.format(dim=re.search(r"by (region|segment|industry)", q)[1])}
    if re.search(r"churn (trend|over|per month|evolution)", q):
        return "run_sql", {"sql": CHURN_TREND}
    return "search_knowledge", {"query": question}


def summarise(name: str, result: dict) -> str:
    if "error" in result:
        return f"The tool failed: {result['error']}"
    if name == "search_knowledge":
        docs = result.get("documents", [])
        if not docs:
            return "I could not find this in the knowledge base."
        return "\n\n".join(f"[{d['id']}] {d['text'][:420]}" for d in docs[:2])
    if name == "create_campaign_list":
        if "batch" not in result:
            return "Nothing was saved."
        return f"Saved {result['batch']}: {result['accounts']} accounts, cost EUR {result['cost_eur']}."
    head = {k: v for k, v in result.items() if k not in ("rows", "sql", "drivers", "tickets")}
    lines = [f"**{name.replace('_', ' ').capitalize()}**"]
    lines += [f"- {k.replace('_', ' ')}: {v}" for k, v in head.items()]
    if rows := result.get("rows"):
        columns = list(rows[0])[:6]
        lines += ["", "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
        lines += ["| " + " | ".join(str(row.get(c, "")).removesuffix("T00:00:00.000") for c in columns) + " |"
                  for row in rows[:5]]
    return "\n".join(lines)


class OfflinePlanner:
    def chat(self, messages, tools=None, **_):
        last = messages[-1]
        if last["role"] == "tool":
            name = messages[-2]["tool_calls"][-1]["function"]["name"]
            return LLMResponse(text=summarise(name, json.loads(last["content"])), model="offline")
        name, arguments = plan(last["content"])
        return LLMResponse(text="", tool_calls=[ToolCall(f"offline-{len(messages)}", name, arguments)],
                           model="offline")
