# Portfolio: applied AI project module
"""Unit tests for the eval harness itself (no API calls: pure logic)."""
import pytest
from m2_llm_eval.src.judge import _extract_json, gold_text
from m2_llm_eval.src.stats import bootstrap_ci, paired_diff, mcnemar
from m2_llm_eval.src.perturb import mutate


def test_extract_json_plain():
    assert _extract_json('{"correct": 1, "faithful": 1, "cited": 0, "reason": "ok"}') == \
        dict(correct=1, faithful=1, cited=0, reason="ok")


def test_extract_json_fenced():
    s = 'Sure!\n```json\n{"correct": 0, "faithful": 1, "cited": 1, "reason": "wrong number"}\n```'
    assert _extract_json(s)["correct"] == 0


def test_extract_json_missing():
    with pytest.raises(ValueError):
        _extract_json("no json here")


def test_gold_text_numeric():
    g = gold_text(dict(type="numeric", expected_number=0.42, expected_keywords=[]))
    assert "0.42" in g


def test_gold_text_unanswerable():
    assert "refuse" in gold_text(dict(type="unanswerable"))


def test_mutate_number_swap_changes_number():
    out = mutate("churn was 0.62% [RPT-2025-09]", {}, "number_swap")
    assert "0.62" not in out and "[RPT-2025-09]" in out


def test_mutate_wrong_cite():
    out = mutate("answer text [CMP-01]", {}, "wrong_cite")
    assert "[CMP-01]" not in out and "[RPT-2024-01]" in out


def test_bootstrap_ci_contains_mean_of_constant():
    ci = bootstrap_ci([1] * 30)
    assert ci["mean"] == 1 and ci["ci_lo"] == 1 and ci["ci_hi"] == 1


def test_bootstrap_ci_wider_for_smaller_n():
    a = bootstrap_ci([1, 0] * 50)
    b = bootstrap_ci([1, 0] * 5)
    assert (a["ci_hi"] - a["ci_lo"]) < (b["ci_hi"] - b["ci_lo"])


def test_paired_diff_identical_is_zero():
    d = paired_diff([1, 0, 1, 1, 0], [1, 0, 1, 1, 0])
    assert d["diff"] == 0 and d["p_boot"] == 1.0


def test_mcnemar_detects_asymmetry():
    a = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    b = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    r = mcnemar(a, b)
    assert r["n01"] == 5 and r["n10"] == 0 and r["p"] < 0.1


def test_mcnemar_symmetric_not_significant():
    a = [1, 0, 1, 0]
    b = [0, 1, 1, 0]
    assert mcnemar(a, b)["p"] > 0.5
