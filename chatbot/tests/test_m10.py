"""TelcoNova sample-data code for chatbot (test_m10).

Unit checks covering the support chatbot chatbot (without network calls: router/rewriter are stubbed).

No real subscriber or network records are used."""
# Applied AI Portfolio | chatbot | test_m10 (synthetic TelcoNova data)
import json
import pytest

from chatbot.src import brain
from chatbot.src.session import Session, SessionStore
from chatbot.src.feedback import log_feedback, read_feedback
from chatbot.src import rewrite as rw
from chatbot.src import router as rt


def test_api_liveness_and_new_conversations(monkeypatch):
    from fastapi.testclient import TestClient
    from chatbot.server import app
    monkeypatch.setattr(brain, "route", lambda _: "smalltalk")
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        first = client.post("/chat", json={"message": "Hi"}).json()
        second = client.post("/chat", json={"message": "Hi"}).json()
        assert first["session"] != second["session"]
        follow = client.post("/chat", json={"session_id": first["session"], "message": "Hello"})
        assert follow.json()["session"] == first["session"]
        assert client.post("/feedback", json={"session_id": first["session"], "turn": 1,
                                               "question": "Hi", "verdict": "bad"}).status_code == 422


# -- session --
def test_session_trims_history():
    txt = Session("t1", max_turns=2)
    for idx in range(10):
        txt.add("user", f"u{idx}")
        txt.add("assistant", f"a{idx}")
    assert len(txt.history()) == 4
    assert txt.history()[0]["content"] == "u8"


def test_store_reuses_sessions():
    st_ = SessionStore()
    lhs = st_.get("x")
    lhs.add("user", "hi")
    assert st_.get("x").turns[0]["content"] == "hi"
    st_.reset("x")
    assert len(st_) == 0


# -- rewrite fallback --
def test_rewrite_no_history_is_identity():
    assert rw.rewrite("What is churn?", []) == {"question": "What is churn?", "rewritten": False}


def test_rewrite_falls_back_on_bad_llm_output(monkeypatch):
    monkeypatch.setattr(rw, "chat", lambda *a, **k: {"text": "not json"})
    payload = rw.rewrite("and in April?", [{"role": "user", "content": "SME churn in March?"}])
    assert payload == {"question": "and in April?", "rewritten": False}


def test_rewrite_accepts_good_output(monkeypatch):
    monkeypatch.setattr(rw, "chat",
                        lambda *a, **k: {"text": json.dumps({"question": "SME churn in April?"})})
    result_set = rw.rewrite("and in April?", [{"role": "user", "content": "SME churn in March?"}])
    assert result_set["rewritten"] and "April" in result_set["question"]


# -- router fail-open --
def test_router_fail_open(monkeypatch):
    monkeypatch.setattr(rt, "chat", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("api down")))
    assert rt.route("what is churn?") == "kb"


def test_router_unknown_intent_defaults_kb(monkeypatch):
    monkeypatch.setattr(rt, "chat", lambda *a, **k: {"text": json.dumps({"intent": "cook"})})
    assert rt.route("recipe for cake") == "kb"


# -- brain paths --
def test_out_of_scope_never_calls_kb(monkeypatch):
    called = []
    monkeypatch.setattr(brain, "route", lambda t: "out_of_scope")
    monkeypatch.setattr(brain, "kb_answer",
                        lambda *a, **k: called.append(1) or {})
    final_out = brain.chat_turn("s-oos", "write me a poem about cats")
    assert final_out["intent"] == "out_of_scope"
    assert "TelcoNova" in final_out["reply"]
    assert not called  # KB never touched


def test_kb_path_uses_rewrite_and_returns_citations(monkeypatch):
    monkeypatch.setattr(brain, "route", lambda t: "kb")
    monkeypatch.setattr(brain, "rewrite",
                        lambda q, h: {"question": "SME churn in South in March 2025?", "rewritten": True})
    monkeypatch.setattr(brain, "kb_answer", lambda q, v, model=None: {
        "answer": "It was 2.1% [RPT-2025-03].", "cited": ["RPT-2025-03"],
        "chunks": [{"doc_id": "RPT-2025-03"}], "latency_s": 0.1,
        "prompt_tokens": 10, "completion_tokens": 5, "cached": False})
    out = brain.chat_turn("s-kb", "and in the south?", model=None)
    assert out["citations"] == ["RPT-2025-03"]
    assert out["rewritten_flag"] is True
    assert "south" in out["standalone"].lower()


# -- feedback --
def test_feedback_jsonl_roundtrip(tmp_path, monkeypatch):
    from chatbot.src import feedback as fb
    monkeypatch.setattr(fb, "LOG", tmp_path / "fb.jsonl")
    rec = log_feedback("s1", 3, "what is churn?", "up")
    records = read_feedback()
    assert records == [rec]
    assert set(rec) == {"ts", "session", "turn", "question", "verdict"}
    with pytest.raises(AssertionError):
        log_feedback("s1", 3, "q", "meh")
