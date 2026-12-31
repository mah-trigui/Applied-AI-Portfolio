# Portfolio code: rag_assistant/tests/test_eval.py

from rag_assistant.src.quick_eval import answer_correct
from rag_assistant.src.answer import verify_answer


def test_numeric_tolerance():
    ask = {"type": "numeric", "expected_number": 1.85}
    assert answer_correct(ask, {"answer": "1.85% [RPT-2025-03]"})
    assert not answer_correct(ask, {"answer": "1.9%"})


def test_keywords_and_refusal():
    assert answer_correct({"type": "factual", "expected_keywords": ["8%"]}, {"answer": "Up to 8% alone."})
    assert not answer_correct({"type": "factual", "expected_keywords": ["8%"]}, {"answer": "15%"})
    assert answer_correct({"type": "unanswerable"}, {"answer": "I don't know based on the available documents."})


def test_answer_verification_flags_unknown_citations_and_numbers():
    chunks = [{"doc_id": "RPT-2025-03", "text": "The SME churn rate was 8.2%."}]
    unknown, unsupported = verify_answer(
        "The answer is 99.9% [NOT-REAL].", chunks)
    assert unknown == ["NOT-REAL"]
    assert "99.9%" in unsupported
