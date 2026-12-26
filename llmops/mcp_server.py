"""Llmops workspace module: mcp_server.

MCP server exposing the forecast copilot planning tools over the Model Context Protocol.

The four repeatable forecasting tools (forecast_accuracy, estimate_hours,
capacity_gap, top_delay_reasons) are wrapped as MCP tools so ANY MCP-capable
client (Claude Desktop, Copilot Studio, custom agents...) can discover and
call them - the "MCP" keyword, demonstrated with a real protocol handshake.

Run (stdio transport):
    python -m llmops.mcp_server
Client demo (handshake + tools/list + tools/call):
    python -m llmops.mcp_client_demo

All data in this workspace is fictitious TelcoNova data."""
# --- llmops / mcp_server ----------------------------------------
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mcp.server.fastmcp import FastMCP  # noqa: E402
from forecast_copilot.src.tools import TOOLS  # noqa: E402

server = FastMCP(
    name="telconova-planning",
    instructions="Deterministic telecom construction-planning tools over "
                 "synthetic TelcoNova history. Numbers come from data, never "
                 "from a language model.",
)


@server.tool()
def forecast_accuracy(region: str | None = None, months: list[str] | None = None) -> dict:
    """MAPE of span/hour forecasts and planning bias over historical months."""
    return TOOLS["forecast_accuracy"](region=region, months=months)


@server.tool()
def estimate_hours(spans: int, region: str | None = None) -> dict:
    """Low/mid/high labour-hour estimate for new spans from history."""
    return TOOLS["estimate_hours"](spans=spans, region=region)


@server.tool()
def capacity_gap(region: str, month: str) -> dict:
    """Planned vs actual hours, crews and delay reason for one region-month."""
    return TOOLS["capacity_gap"](region=region, month=month)


@server.tool()
def top_delay_reasons(region: str | None = None) -> dict:
    """Most frequent construction delay reasons in the history."""
    return TOOLS["top_delay_reasons"](region=region)


if __name__ == "__main__":
    server.run(transport="stdio")
