"""Part of the Applied AI Portfolio (llm eval / test_eval).

Unit tests for the eval harness itself (without network calls: pure logic).

Uses only generated TelcoNova sample data."""
# Portfolio code: llm_eval/tests/test_eval.py
import pytest
from llm_eval.src.judge import _extract_json, gold_text
from llm_eval.src.stats import bootstrap_ci, paired_diff, mcnemar, human_judge_agreement
from llm_eval.src.perturb import mutate


def test_extract_json_plain():
    assert _extract_json('{"correct": 1, "faithful": 1, "cited": 0, "reason": "ok"}') == \
        dict(correct=1, faithful=1, cited=0, reason="ok")


def test_extract_json_fenced():
    txt = 'Sure!\n```json\n{"correct": 0, "faithful": 1, "cited": 1, "reason": "wrong number"}\n```'
    assert _extract_json(txt)["correct"] == 0


def test_extract_json_missing():
    with pytest.raises(ValueError):
        _extract_json("no json here")


def test_gold_text_numeric():
    graph_obj = gold_text(dict(type="numeric", expected_number=0.42, expected_keywords=[]))
    assert "0.42" in graph_obj


def test_gold_text_unanswerable():
    assert "refuse" in gold_text(dict(type="unanswerable"))


def test_mutate_number_swap_changes_number():
    payload = mutate("churn was 0.62% [RPT-2025-09]", {}, "number_swap")
    assert "0.62" not in payload and "[RPT-2025-09]" in payload


def test_mutate_wrong_cite():
    result_set = mutate("answer text [CMP-01]", {}, "wrong_cite")
    assert "[CMP-01]" not in result_set and "[RPT-2024-01]" in result_set


def test_bootstrap_ci_contains_mean_of_constant():
    ci = bootstrap_ci([1] * 30)
    assert ci["mean"] == 1 and ci["ci_lo"] == 1 and ci["ci_hi"] == 1


def test_bootstrap_ci_wider_for_smaller_n():
    lhs = bootstrap_ci([1, 0] * 50)
    rhs = bootstrap_ci([1, 0] * 5)
    assert (lhs["ci_hi"] - lhs["ci_lo"]) < (rhs["ci_hi"] - rhs["ci_lo"])


def test_paired_diff_identical_is_zero():
    doc = paired_diff([1, 0, 1, 1, 0], [1, 0, 1, 1, 0])
    assert doc["diff"] == 0 and doc["p_boot"] == 1.0


def test_mcnemar_detects_asymmetry():
    alpha = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    beta = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    got = mcnemar(alpha, beta)
    assert got["n01"] == 5 and got["n10"] == 0 and got["p"] < 0.1


def test_mcnemar_symmetric_not_significant():
    left_v = [1, 0, 1, 0]
    right_v = [0, 1, 1, 0]
    assert mcnemar(left_v, right_v)["p"] > 0.5


def test_kappa_requires_both_human_classes():
    got = human_judge_agreement([1, 1, 1], [1, 1, 1])
    assert got["raw_agreement"] == 1.0
    assert got["kappa"] is None
    assert got["ci"] is None


def test_kappa_reports_agreement_and_interval():
    got = human_judge_agreement([1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 1])
    assert got["n"] == 6
    assert got["raw_agreement"] == 0.667
    assert got["kappa"] is not None
