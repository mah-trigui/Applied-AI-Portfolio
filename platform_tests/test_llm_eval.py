from telconova.evals import llm_eval
from telconova.llm import LLMResponse, ToolCall


class FakeModel:
    available = True
    chain = ["fake:model"]

    def chat(self, messages, tools=None, **_):
        if tools:
            return LLMResponse(text="", tool_calls=[ToolCall("1", "run_sql", {})])
        if messages[0]["content"].startswith("Write one DuckDB"):
            return LLMResponse(text="```sql\nSELECT COUNT(*) FROM accounts\n```")
        return LLMResponse(text="The figure is 7% [POL-DISCOUNT].")

    def structured(self, messages, schema):
        answer = messages[-1]["content"].split("ANSWER:")[1]
        return schema(correct="7%" in answer, faithful=True)


def test_report_scores_and_planted_errors(built_platform):
    report = llm_eval.run(built_platform, FakeModel(), FakeModel(), log=lambda *_: None)
    assert report["sql"]["correct"] == 1 and report["sql"]["total"] == len(llm_eval.SQL_CASES)
    assert report["tools"]["correct"] == sum(tool == "run_sql" for _, tool in llm_eval.TOOL_CASES)
    answers = report["answers"]
    assert answers["planted"] > 0 and answers["planted_caught"] == answers["planted"]
    assert not report["independent_judge"]


def test_swap_number_leaves_ids_and_years():
    assert llm_eval.swap_number("In 2026 churn was 2.50% [RPT-2026-09].") == "In 2026 churn was 8.50% [RPT-2026-09]."
    assert llm_eval.swap_number("See [CMP-04].") is None


def test_kappa_needs_both_classes():
    items = [{"id": str(n), "judge_correct": n < 3} for n in range(6)]
    one_class = llm_eval.agreement(items, {"0": True, "1": True})
    assert one_class["kappa"] is None and one_class["raw_agreement"] == 1.0
    assert llm_eval.agreement(items, {str(n): n < 3 for n in range(6)})["kappa"] == 1.0
    assert llm_eval.agreement(items, {str(n): n < 2 for n in range(6)})["kappa"] < 1.0
