"""TelcoNova sample-data code for multiagent (graph).

LangGraph multi-agent analyst over the TelcoNova warehouse + planning history.

Graph:
    START => supervisor (LLM routes: sql | forecast | both)
              ├─ sql_agent      = text-to-SQL agent (schema RAG + guard + repair)
              ├─ forecast_agent = forecast copilot tool-calling agent (repeatable tools)
              └─ both: sql runs first, its result is passed to the forecast agent
          => writer (synthesize a final business answer, numbers only from
             agent outputs - same evidence-checking discipline as the forecast copilot, checked offline)

Honest scope: each "agent" is one specialised sub-system (its own prompt,
tools and guardrails), orchestrated by LangGraph - not separate models.

No real subscriber or network records are used."""
# --- multiagent / graph -----------------------------------------
import json
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from shared.llm_client import chat
from text2sql.src.agent import answer as sql_answer
from forecast_copilot.src.agent import run as forecast_run


class State(TypedDict, total=False):
    question: str
    route: str
    sql_result: dict
    forecast_result: dict
    answer: str
    grounded: bool
    trace: list


SUPERVISOR_SYS = """You are the supervisor of a telecom analytics team.
Route the user question to the right specialist:
- "sql": questions about current/historical warehouse facts: sites, work orders,
  incidents, technicians, monthly KPI values (churn rate, availability, NPS).
- "forecast": questions about construction planning: forecast accuracy, labour
  hour estimates, capacity gaps, delay reasons (planning history).
- "both": questions that need a warehouse fact AND a planning analysis together
  (e.g. compare KPI trend vs capacity gap for the same region).
Reply JSON only: {"route": "sql"|"forecast"|"both", "reason": "<short>"}"""


def supervisor_node(state: State) -> State:
    got = chat([{"role": "system", "content": SUPERVISOR_SYS},
              {"role": "user", "content": state["question"]}],
             temperature=0.0, json_mode=True)
    try:
        route = json.loads(got["text"])["route"]
    except Exception:
        route = "sql"
    if route not in ("sql", "forecast", "both"):
        route = "sql"
    return {"route": route, "trace": [{"node": "supervisor", "route": route}]}


def sql_node(state: State) -> State:
    reply = sql_answer(state["question"])
    return {"sql_result": reply,
            "trace": state.get("trace", []) + [{"node": "sql_agent",
                                                "sql": reply.get("sql"), "ok": reply.get("ok")}]}


def forecast_node(state: State) -> State:
    query_txt = state["question"]
    if state.get("sql_result", {}).get("ok"):
        query_txt += ("\nContext from the SQL agent (you may rely on these numbers): "
              + json.dumps(state["sql_result"]["rows"][:10]))
    response_obj = forecast_run(query_txt)
    return {"forecast_result": response_obj,
            "trace": state.get("trace", []) + [{"node": "forecast_agent",
                                                "turns": response_obj.get("turns"),
                                                "grounded": response_obj.get("grounded")}]}


WRITER_SYS = """You write the final answer for a telecom manager from the
specialists' outputs below. Rules:
- Use ONLY numbers that appear in the specialist outputs. Never invent numbers.
- Max 4 sentences, plain business language.
- If a specialist failed, say what could not be answered.
Reply JSON only: {"answer": "..."}"""


def _pull_numbers_from(text):
    import re
    from decimal import Decimal
    tokens = re.findall(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", text)
    return {Decimal(token.replace(",", "")) for token in tokens}


def writer_node(state: State) -> State:
    parts = {}
    if state.get("sql_result"):
        parts["sql"] = {k: state["sql_result"].get(k) for k in ("sql", "ok", "error", "rows")}
    if state.get("forecast_result"):
        parts["forecast"] = {"answer": state["forecast_result"].get("answer"),
                             "trace": state["forecast_result"].get("trace")}
    hit = chat([{"role": "system", "content": WRITER_SYS},
              {"role": "user", "content": json.dumps(parts, default=str)}],
             temperature=0.0, json_mode=True)
    try:
        ans = json.loads(hit["text"])["answer"]
    except Exception:
        ans = (state.get("forecast_result", {}).get("answer")
               or (state.get("sql_result", {}).get("rows") and "See query result.")
               or "I could not produce an answer.")
    # SQL text and error messages are not evidence. A failed specialist check
    # must not be erased just because the writer repeated the same number.
    sql = state.get("sql_result")
    forecast = state.get("forecast_result")
    evidence = [sql.get("rows") if sql and sql.get("ok") else None, parts.get("forecast")]
    allowed = _pull_numbers_from(json.dumps(evidence, default=str))
    missing = _pull_numbers_from(ans) - allowed
    specialists_ok = (sql is None or sql.get("ok") is True) and (
        forecast is None or forecast.get("grounded") is True)
    return {"answer": ans, "grounded": specialists_ok and not missing,
            "trace": state.get("trace", []) + [{"node": "writer",
                                                "ungrounded_number": str(min(missing)) if missing else None,
                                                "specialists_ok": specialists_ok}]}


def dispatch(state: State) -> Literal["sql_agent", "forecast_agent", "forecast_agent_direct"]:
    return {"sql": "sql_agent", "forecast": "forecast_agent_direct",
            "both": "sql_agent"}[state["route"]]


def after_sql(state: State) -> Literal["forecast_agent", "writer"]:
    return "forecast_agent" if state["route"] == "both" else "writer"


def build_graph():
    graph_obj = StateGraph(State)
    graph_obj.add_node("supervisor", supervisor_node)
    graph_obj.add_node("sql_agent", sql_node)
    graph_obj.add_node("forecast_agent", forecast_node)
    graph_obj.add_node("writer", writer_node)
    graph_obj.add_edge(START, "supervisor")
    graph_obj.add_conditional_edges("supervisor", dispatch,
                            {"sql_agent": "sql_agent",
                             "forecast_agent_direct": "forecast_agent",
                             "both": "sql_agent"})
    graph_obj.add_conditional_edges("sql_agent", after_sql,
                            {"forecast_agent": "forecast_agent", "writer": "writer"})
    graph_obj.add_edge("forecast_agent", "writer")
    graph_obj.add_edge("writer", END)
    return graph_obj.compile()


GRAPH = build_graph()


def ask(question: str) -> dict:
    payload = GRAPH.invoke({"question": question})
    return {k: payload.get(k) for k in ("route", "answer", "grounded", "trace",
                                    "sql_result", "forecast_result")}
