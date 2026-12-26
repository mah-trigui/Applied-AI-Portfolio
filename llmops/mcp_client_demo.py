"""Applied AI Portfolio - Llmops / mcp_client_demo.

MCP client demo: real handshake against the server over stdio.

Spawns mcp_server.py, does initialize => tools/list => tools/call, prints the
protocol evidence (this output is the 'MCP' proof for the portfolio), and
saves it to results/mcp_handshake.txt.

Run:  python -m llmops.mcp_client_demo

All data in this workspace is fictitious TelcoNova data."""
# --- llmops / mcp_client_demo -----------------------------------
import asyncio
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

OUT = ROOT / "llmops" / "results"


async def main():
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "llmops.mcp_server"], cwd=str(ROOT))
    text_lines = []
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            info = await session.initialize()
            srv = getattr(info, "serverInfo", None) or getattr(info, "server_info", None)
            text_lines.append(f"protocol: {getattr(info, 'protocolVersion', getattr(info, 'protocol_version', '?'))}")
            text_lines.append(f"server:   {getattr(srv, 'name', '?')}")
            tools = await session.list_tools()
            expected = {"forecast_accuracy", "estimate_hours", "capacity_gap", "top_delay_reasons"}
            if {tool.name for tool in tools.tools} != expected:
                raise RuntimeError("Unexpected MCP planning tool list")
            text_lines.append("\ntools/list ->")
            for stamp in tools.tools:
                text_lines.append(f"  - {stamp.name}: {stamp.description.splitlines()[0]}")
            text_lines.append("\ntools/call capacity_gap(North, 2025-03) ->")
            reply = await session.call_tool("capacity_gap",
                                          {"region": "North", "month": "2025-03"})
            if getattr(reply, "isError", False) or getattr(reply, "is_error", False) or not reply.content:
                raise RuntimeError("MCP capacity_gap failed")
            for cell in reply.content:
                text_lines.append("  " + getattr(cell, "text", str(cell)))
            text_lines.append("\ntools/call top_delay_reasons(North) ->")
            res2 = await session.call_tool("top_delay_reasons", {"region": "North"})
            if getattr(res2, "isError", False) or getattr(res2, "is_error", False) or not res2.content:
                raise RuntimeError("MCP top_delay_reasons failed")
            for cell in res2.content:
                text_lines.append("  " + getattr(cell, "text", str(cell)))
    body = "\n".join(text_lines)
    print(body)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "mcp_handshake.txt").write_text(body, encoding="utf-8")
    print(f"\nsaved -> {OUT/'mcp_handshake.txt'}")


if __name__ == "__main__":
    asyncio.run(main())
