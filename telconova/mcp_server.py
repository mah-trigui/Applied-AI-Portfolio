"""Model Context Protocol server exposing the read-only copilot tools.

    python -m telconova.mcp_server        (stdio transport)
"""
from mcp.server.fastmcp import FastMCP

from .agent.tools import (AccountArgs, ForecastArgs, PlanArgs, Region, Segment, SearchArgs, SQLArgs, TopRiskArgs,
                          execute)
from .platform import Platform

server = FastMCP(name="telconova",
                 instructions="Read-only analytics over the synthetic TelcoNova business.")
_platform = None


def platform() -> Platform:
    global _platform
    _platform = _platform or Platform()
    return _platform


def _call(name, args):
    return execute(platform(), name, args)


@server.tool()
def run_sql(sql: str) -> dict:
    """Run one read-only SELECT over the TelcoNova warehouse (guarded)."""
    return _call("run_sql", {"sql": sql})


@server.tool()
def search_knowledge(query: str) -> dict:
    """Search reports, campaign reviews and policies."""
    return _call("search_knowledge", {"query": query})


@server.tool()
def account_risk(account: str) -> dict:
    """Churn risk and drivers for one account."""
    return _call("account_risk", {"account": account})


@server.tool()
def top_risk_accounts(segment: str | None = None, region: str | None = None, limit: int = 10) -> dict:
    """Accounts most likely to churn in three months."""
    return _call("top_risk_accounts", {"segment": segment, "region": region, "limit": limit})


@server.tool()
def demand_forecast(region: str, weeks: int = 8) -> dict:
    """Forecast field-work hours against capacity."""
    return _call("demand_forecast", {"region": region, "weeks": weeks})


@server.tool()
def retention_plan(budget_eur: float, segment: str | None = None, region: str | None = None) -> dict:
    """Uplift-based offer targeting within a budget (read only)."""
    return _call("retention_plan", {"budget_eur": budget_eur, "segment": segment, "region": region})


if __name__ == "__main__":
    server.run()
