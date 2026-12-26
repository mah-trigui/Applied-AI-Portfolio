"""Applied AI Portfolio - Multiagent / test_m11.

Unit checks covering the multi-agent demo LangGraph multi-agent graph.

The LLM and the two specialist agents are stubbed; we test graph wiring,
routing, the both-path data flow, and the writer's number-grounding check.

Uses only generated TelcoNova sample data."""
# --- multiagent / test_m11 --------------------------------------
import json
import pytest

from multiagent.src import graph as G


@pytest.fixture()
def stub(monkeypatch):
    """Stub chat() (supervisor/writer) and both specialist agents."""
    calls = {"sql": 0, "fc": 0}

    def fake_sql(question):
        calls["sql"] += 1
        return dict(sql="SELECT 7 AS n", ok=True, error=None,
                    rows=[{"n": 7}], tables=["sites"])

    def fake_fc(question):
        calls["fc"] += 1
        return dict(answer="Capacity gap was 176.3 hours.", grounded=True,
                    trace=[{"tool": "capacity_gap"}], turns=2, _question=question)

    monkeypatch.setattr(G, "sql_answer", fake_sql)
    monkeypatch.setattr(G, "forecast_run", fake_fc)
    return calls


def _classify_intent(route):
    def chat_(msgs, **kw):
        if "supervisor" in msgs[0]["content"] or "Route the user question" in msgs[0]["content"]:
            return {"text": json.dumps({"route": route, "reason": "t"})}
        return {"text": json.dumps({"answer": "The gap was 176.3 hours and sites were 7."})}
    return chat_


def test_sql_route_only_calls_sql_agent(monkeypatch, stub):
    monkeypatch.setattr(G, "chat", _classify_intent("sql"))
    payload = G.ask("how many sites?")
    assert payload["route"] == "sql"
    assert stub["sql"] == 1 and stub["fc"] == 0
    nodes = [t["node"] for t in payload["trace"]]
    assert nodes == ["supervisor", "sql_agent", "writer"]


def test_forecast_route_only_calls_forecast(monkeypatch, stub):
    monkeypatch.setattr(G, "chat", _classify_intent("forecast"))
    result_set = G.ask("capacity gap?")
    assert result_set["route"] == "forecast"
    assert stub["sql"] == 0 and stub["fc"] == 1
    assert [t["node"] for t in result_set["trace"]] == ["supervisor", "forecast_agent", "writer"]


def test_both_route_chains_sql_into_forecast(monkeypatch, stub):
    monkeypatch.setattr(G, "chat", _classify_intent("both"))
    final_out = G.ask("compare churn and capacity in North?")
    assert stub["sql"] == 1 and stub["fc"] == 1
    nodes = [t["node"] for t in final_out["trace"]]
    assert nodes == ["supervisor", "sql_agent", "forecast_agent", "writer"]
    assert final_out["grounded"] is True


def test_both_passes_sql_rows_to_forecast(monkeypatch):
    seen = {}
    monkeypatch.setattr(G, "chat", _classify_intent("both"))
    monkeypatch.setattr(G, "sql_answer", lambda q: dict(sql="SELECT 7", ok=True,
                                                        error=None, rows=[{"n": 7}]))
    def fake_fc(q):
        seen["q"] = q
        return dict(answer="ok", grounded=True, trace=[], turns=1)
    monkeypatch.setattr(G, "forecast_run", fake_fc)
    G.ask("compare X and Y?")
    assert "SQL agent" in seen["q"] and '"n": 7' in seen["q"]


def test_writer_grounding_flags_invented_number(monkeypatch, stub):
    def chat_(msgs, **kw):
        if "Route the user question" in msgs[0]["content"]:
            return {"text": json.dumps({"route": "sql"})}
        return {"text": json.dumps({"answer": "There were 999 sites."})}  # 999 not in outputs
    monkeypatch.setattr(G, "chat", chat_)
    out = G.ask("how many sites?")
    assert out["grounded"] is False


def test_bad_supervisor_output_defaults_to_sql(monkeypatch, stub):
    def chat_(msgs, **kw):
        if "Route the user question" in msgs[0]["content"]:
            return {"text": "I think maybe SQL?"}  # not JSON
        return {"text": json.dumps({"answer": "7 sites."})}
    monkeypatch.setattr(G, "chat", chat_)
    out = G.ask("hmm")
    assert out["route"] == "sql"


@pytest.mark.parametrize("answer,expected", [("70", False), ("7.00", True),
                                             ("1,344", True), ("344", False)])
def test_writer_checks_values_not_digits(monkeypatch, answer, expected):
    monkeypatch.setattr(G, "chat", lambda *a, **k: {"text": json.dumps({"answer": answer})})
    out = G.writer_node({"sql_result": {"ok": True, "sql": "LIMIT 70", "rows": [[7, 1344]]}})
    assert out["grounded"] is expected


def test_writer_preserves_specialist_failure(monkeypatch):
    monkeypatch.setattr(G, "chat", lambda *a, **k: {"text": '{"answer":"120 hours"}'})
    out = G.writer_node({"forecast_result": {"answer": "120 hours", "grounded": False}})
    assert out["grounded"] is False
