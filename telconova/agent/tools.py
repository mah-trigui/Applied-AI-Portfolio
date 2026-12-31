"""Typed tools the copilot (and the MCP server) can call."""
import json
import sqlite3
import time
from dataclasses import dataclass
from typing import Callable, Literal

from pydantic import BaseModel, Field, ValidationError

from ..safety import SQLRejected, validate_sql

Region = Literal["North", "South", "East", "West", "Central"]
Segment = Literal["SME", "Mid-market", "Large", "Public"]


class SQLArgs(BaseModel):
    sql: str = Field(description="One DuckDB SELECT over the warehouse tables")


class SearchArgs(BaseModel):
    query: str = Field(description="Question to search in reports, campaign reviews and policies")


class AccountArgs(BaseModel):
    account: str = Field(description="Account id like ACC-00012, or part of the account name")


class TopRiskArgs(BaseModel):
    segment: Segment | None = None
    region: Region | None = None
    limit: int = Field(10, ge=1, le=50)


class ForecastArgs(BaseModel):
    region: Region
    weeks: int = Field(8, ge=1, le=12)


class PlanArgs(BaseModel):
    budget_eur: float = Field(gt=0, le=1_000_000)
    segment: Segment | None = None
    region: Region | None = None


class CampaignArgs(PlanArgs):
    note: str = Field("", max_length=300)


@dataclass
class Tool:
    name: str
    description: str
    args: type[BaseModel]
    run: Callable
    needs_approval: bool = False

    def schema(self) -> dict:
        params = self.args.model_json_schema()
        params.pop("title", None)
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": params}}


def records(frame, limit=50):
    return json.loads(frame.head(limit).to_json(orient="records", date_format="iso"))


def run_sql(platform, args: SQLArgs):
    sql = validate_sql(args.sql, platform.warehouse.tables)
    frame = platform.warehouse.query(sql)
    return {"sql": sql, "row_count": len(frame), "rows": records(frame)}


def search_knowledge(platform, args: SearchArgs):
    chunks = platform.answerer.retrieve(args.query)[:4]
    return {"documents": [{"id": c.doc_id, "text": c.text} for c in chunks]}


def account_risk(platform, args: AccountArgs):
    return platform.account_profile(args.account)


def top_risk_accounts(platform, args: TopRiskArgs):
    frame = platform.filter_accounts(platform.scored, args.segment, args.region)
    top = frame.sort_values("risk", ascending=False).head(args.limit)
    return {"horizon": "churn within 3 months",
            "rows": records(top[["account_id", "name", "segment", "region", "mrr", "risk"]].round(3))}


def demand_forecast(platform, args: ForecastArgs):
    result = platform.artifacts["forecast"][args.region]
    frame = result["forecast"].head(args.weeks)
    capacity = result["technicians"] * 40
    return {"region": args.region, "model": result["champion"], "weekly_capacity_hours": capacity,
            "weeks_over_capacity": int((frame.forecast > capacity).sum()),
            "interval": f"{int(100 * result['level'])}% empirical", "rows": records(frame.round(1))}


def retention_plan(platform, args: PlanArgs):
    plan = platform.plan(args.budget_eur, args.segment, args.region)
    return {"budget_eur": args.budget_eur, "accounts": len(plan), "cost_eur": round(float(plan.cost.sum())),
            "expected_net_value_eur": round(float(plan.expected_value.sum())),
            "offers": plan.offer.value_counts().to_dict(),
            "rows": records(plan.head(15).round(3))}


def create_campaign_list(platform, args: CampaignArgs):
    plan = platform.plan(args.budget_eur, args.segment, args.region)
    batch = f"BATCH-{int(time.time())}"
    ActionStore(platform.settings.var_dir).add(batch, plan, args.note)
    return {"batch": batch, "accounts": len(plan), "cost_eur": round(float(plan.cost.sum())),
            "status": "saved for account managers"}


TOOLS = {t.name: t for t in [
    Tool("run_sql", "Query the business warehouse with SQL. Use for counts, rates and revenue.", SQLArgs, run_sql),
    Tool("search_knowledge", "Search reports, incident and campaign reviews and policies.", SearchArgs,
         search_knowledge),
    Tool("account_risk", "Churn risk, drivers and recent tickets for one account.", AccountArgs, account_risk),
    Tool("top_risk_accounts", "Accounts most likely to churn in 3 months.", TopRiskArgs, top_risk_accounts),
    Tool("demand_forecast", "Forecast weekly field-work hours against technician capacity.", ForecastArgs,
         demand_forecast),
    Tool("retention_plan", "Which accounts to offer what, within a budget (uplift model). Read only.", PlanArgs,
         retention_plan),
    Tool("create_campaign_list", "Save a retention action list for account managers. Needs human approval.",
         CampaignArgs, create_campaign_list, needs_approval=True),
]}


def execute(platform, name: str, arguments: dict) -> dict:
    """Validate and run a tool. Errors are returned so the model can correct itself."""
    tool = TOOLS.get(name)
    if tool is None:
        return {"error": f"unknown tool {name!r}"}
    try:
        with platform.tracer.span("tool", name):
            return tool.run(platform, tool.args.model_validate(arguments))
    except (ValidationError, SQLRejected, KeyError) as exc:
        return {"error": str(exc)[:400]}
    except Exception as exc:  # database errors etc.
        return {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}


class ActionStore:
    def __init__(self, var_dir):
        self.path = var_dir / "actions.sqlite"
        self._run("CREATE TABLE IF NOT EXISTS actions(batch TEXT, account_id TEXT, offer TEXT,"
                  " cost REAL, expected_value REAL, note TEXT, created REAL)")

    def _run(self, sql, rows=None):
        con = sqlite3.connect(self.path, timeout=10)
        try:
            with con:
                if rows is None:
                    return con.execute(sql).fetchall()
                con.executemany(sql, rows)
        finally:
            con.close()

    def add(self, batch, plan, note):
        self._run("INSERT INTO actions VALUES (?,?,?,?,?,?,?)",
                  [(batch, r.account_id, r.offer, r.cost, float(r.expected_value), note, time.time())
                   for r in plan.itertuples()])

    def batches(self) -> list[tuple]:
        return self._run("SELECT batch, COUNT(*), SUM(cost), SUM(expected_value), MAX(note) FROM actions "
                         "GROUP BY batch ORDER BY batch DESC")
