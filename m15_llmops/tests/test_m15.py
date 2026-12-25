"""Offline tests for M15 (observability + MCP tool registration). No API, no server."""
import json
import pathlib

from m15_llmops.src.observability import summarize, read_log


def _write(tmp_path, rows):
    p = tmp_path / "calls.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return p


def test_summarize_empty(tmp_path):
    assert summarize([]) == {"n": 0}
    assert read_log(tmp_path / "missing.jsonl") == []


def test_summarize_tolerates_torn_lines(tmp_path):
    p = _write(tmp_path, [{"ts": 1, "model": "groq:x", "latency_s": 1.0,
                           "prompt_tokens": 10, "completion_tokens": 5, "cached": False}])
    p.write_text(p.read_text(encoding="utf-8") + "\n{torn json", encoding="utf-8")
    assert len(read_log(p)) == 1


def test_summarize_metrics(tmp_path):
    rows = [
        {"ts": 1, "model": "groq:x", "latency_s": 1.0, "prompt_tokens": 100,
         "completion_tokens": 50, "cached": False},
        {"ts": 2, "model": "groq:x", "latency_s": 3.0, "prompt_tokens": 100,
         "completion_tokens": 50, "cached": True},
        {"ts": 3, "model": "openrouter:y", "latency_s": 2.0, "prompt_tokens": 0,
         "completion_tokens": 0, "cached": False},
    ]
    s = summarize(rows)
    assert s["n"] == 3
    assert s["cache_hit_rate"] == round(1 / 3, 3)
    assert s["models"] == {"groq:x": 2, "openrouter:y": 1}
    assert s["p50_latency_s"] == 2.0
    assert s["prompt_tokens"] == 200 and s["completion_tokens"] == 100
    assert s["est_cost_usd"] > 0


def test_mcp_server_registers_four_tools():
    from m15_llmops.mcp_server import server
    import asyncio
    tools = asyncio.run(server.list_tools())
    # list_tools may return (tools,) tuple or list depending on SDK version
    if not isinstance(tools, list):
        tools = list(tools)
    names = {t.name for row in tools for t in (row if isinstance(row, list) else [row])}
    assert {"forecast_accuracy", "estimate_hours", "capacity_gap",
            "top_delay_reasons"} <= names
