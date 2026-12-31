import re

from fastapi.testclient import TestClient

from telconova import api
from telconova.llm import LLMResponse
from telconova.rag.answer import ABSTAIN, Answerer
from telconova.rag.retriever import months_in


def test_month_parsing():
    assert months_in("churn in March 2026 and q3 2025") == {(2026, 3), (2025, 7), (2025, 8), (2025, 9)}


def test_retrieval_and_verification(built_platform, scripted):
    chunks = built_platform.answerer.retrieve("What discount can an account manager grant without approval?")
    assert "POL-DISCOUNT" in {c.doc_id for c in chunks}
    llm = scripted(LLMResponse(text="Up to 99% [POL-FAKE]."))
    llm.available = True
    answer = Answerer(built_platform.retriever, llm).ask("What discount can a manager grant?")
    assert answer.unknown_citations == ["POL-FAKE"] and "99" in answer.unsupported_numbers
    assert not answer.verified
    llm2 = scripted(LLMResponse(text=ABSTAIN))
    llm2.available = True
    assert Answerer(built_platform.retriever, llm2).ask("Who is the CEO?").abstained


def test_extractive_fallback_quotes_whole_sentences(built_platform):
    question = "What discount can an account manager grant without approval?"
    text = built_platform.answerer.extractive(question, built_platform.answerer.retrieve(question))
    quoted = [part.strip() for part in re.split(r"\[[A-Z0-9-]+\]", text) if part.strip()]
    assert quoted and all(sentence.endswith(".") for sentence in quoted)


def test_api(built_platform, monkeypatch):
    api.app.dependency_overrides[api.get_platform] = lambda: built_platform
    monkeypatch.setattr(built_platform.settings, "api_key", "secret")
    try:
        client = TestClient(api.app)
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/v1/retention/plan").status_code == 401
        headers = {"X-API-Key": "secret"}
        assert client.get("/v1/retention/plan?budget=5000", headers=headers).json()["cost"] <= 5000
        assert client.get("/v1/accounts/ACC-99999", headers=headers).status_code == 404
        body = client.post("/v1/inbox", headers=headers, json={"message": "Invoice charged twice"}).json()
        assert body["category"] == "billing"
    finally:
        api.app.dependency_overrides.clear()
