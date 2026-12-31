import json

from telconova.agent.copilot import Copilot
from telconova.agent.intake import rule_based
from telconova.agent.tools import ActionStore, execute
from telconova.llm import LLMResponse, ToolCall


def call(name, **arguments):
    return LLMResponse(text="", tool_calls=[ToolCall(f"c-{name}", name, arguments)])


def test_tool_loop_feeds_results_back(built_platform, scripted):
    llm = scripted(call("run_sql", sql="SELECT COUNT(*) AS n FROM accounts"),
                   LLMResponse(text="There are 99999 accounts."))
    turn = Copilot(built_platform, llm).ask("How many accounts?", "t1")
    tool_message = llm.requests[1][-1]
    assert tool_message["role"] == "tool" and json.loads(tool_message["content"])["row_count"] == 1
    assert turn.unsupported_numbers == ["99999"]


def test_sql_attack_is_returned_to_the_model(built_platform):
    result = execute(built_platform, "run_sql", {"sql": "DROP TABLE accounts"})
    assert "only SELECT" in result["error"]
    assert execute(built_platform, "nope", {})["error"].startswith("unknown tool")


def test_actions_wait_for_human_approval(built_platform, scripted):
    store = ActionStore(built_platform.settings.var_dir)
    for approved, thread in ((False, "no"), (True, "yes")):
        llm = scripted(call("create_campaign_list", budget_eur=3000), LLMResponse(text="Done."))
        copilot = Copilot(built_platform, llm)
        before = len(store.batches())
        turn = copilot.ask("Create a campaign list with 3000 EUR", thread)
        assert turn.pending["tool"] == "create_campaign_list" and len(store.batches()) == before
        final = copilot.resume(thread, approved)
        assert final.answer == "Done." and len(store.batches()) == before + int(approved)


def test_offline_planner_and_new_question_clears_pending(built_platform):
    copilot = Copilot(built_platform)
    assert copilot.mode == "offline"
    assert copilot.ask("Create a campaign list for SME with 5000 EUR", "o").pending
    turn = copilot.ask("Show churn by region", "o")
    assert turn.pending is None and turn.events[-1]["tool"] == "run_sql"
    assert len(turn.events[-1]["result"]["rows"]) == 5


def test_history_keeps_tool_pairs(built_platform):
    copilot = Copilot(built_platform)
    for n in range(7):
        copilot.ask("Show churn by segment", "h")
    messages = copilot.graph.get_state(copilot._config("h")).values["messages"]
    assert messages[0]["role"] == "user" and sum(m["role"] == "user" for m in messages) <= 5


def test_rule_intake():
    ticket = rule_based("Our line is down again. Blueline is cheaper, we may switch.")
    assert ticket.category == "outage" and ticket.competitor == "Blueline" and ticket.churn_signals
