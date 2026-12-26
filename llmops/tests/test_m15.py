"""TelcoNova sample-data code for llmops (test_m15).

Unit checks covering LLM operations (observability + MCP tool registration). No API, no server.

No real subscriber or network records are used."""
# Portfolio code: llmops/tests/test_m15.py
import json
import pathlib

from llmops.src.observability import summarize, read_log


def _emit_line(tmp_path, rows):
    fpath = tmp_path / "calls.jsonl"
    fpath.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return fpath


def test_summarize_empty(tmp_path):
    assert summarize([]) == {"n": 0}
    assert read_log(tmp_path / "missing.jsonl") == []


def test_summarize_tolerates_torn_lines(tmp_path):
    loc = _emit_line(tmp_path, [{"ts": 1, "model": "groq:x", "latency_s": 1.0,
                           "prompt_tokens": 10, "completion_tokens": 5, "cached": False}])
    loc.write_text(loc.read_text(encoding="utf-8") + "\n{torn json", encoding="utf-8")
    assert len(read_log(loc)) == 1


def test_summarize_metrics(tmp_path):
    records = [
        {"ts": 1, "model": "groq:x", "latency_s": 1.0, "prompt_tokens": 100,
         "completion_tokens": 50, "cached": False},
        {"ts": 2, "model": "groq:x", "latency_s": 3.0, "prompt_tokens": 100,
         "completion_tokens": 50, "cached": True},
        {"ts": 3, "model": "openrouter:y", "latency_s": 2.0, "prompt_tokens": 0,
         "completion_tokens": 0, "cached": False},
    ]
    txt = summarize(records)
    assert txt["n"] == 3
    assert txt["cache_hit_rate"] == round(1 / 3, 3)
    assert txt["models"] == {"groq:x": 2, "openrouter:y": 1}
    assert txt["p50_latency_s"] == 2.0
    assert txt["prompt_tokens"] == 200 and txt["completion_tokens"] == 100
    assert txt["est_cost_usd"] > 0


def test_mcp_server_registers_four_tools():
    from llmops.mcp_server import server
    import asyncio
    tools = asyncio.run(server.list_tools())
    # list_tools may return (tools,) tuple or list depending on SDK version
    if not isinstance(tools, list):
        tools = list(tools)
    names = {t.name for row in tools for t in (row if isinstance(row, list) else [row])}
    assert {"forecast_accuracy", "estimate_hours", "capacity_gap",
            "top_delay_reasons"} <= names
