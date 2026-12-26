# Portfolio code: rag_assistant/tests/test_eval.py

from rag_assistant.src.quick_eval import answer_correct


def test_numeric_tolerance():
    ask = {"type": "numeric", "expected_number": 1.85}
    assert answer_correct(ask, {"answer": "1.85% [RPT-2025-03]"})
    assert not answer_correct(ask, {"answer": "1.9%"})


def test_keywords_and_refusal():
    assert answer_correct({"type": "factual", "expected_keywords": ["8%"]}, {"answer": "Up to 8% alone."})
    assert not answer_correct({"type": "factual", "expected_keywords": ["8%"]}, {"answer": "15%"})
    assert answer_correct({"type": "unanswerable"}, {"answer": "I don't know based on the available documents."})
