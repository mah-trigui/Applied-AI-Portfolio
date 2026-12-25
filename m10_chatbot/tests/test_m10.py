"""Offline tests for the M10 chatbot (no API calls: router/rewriter are stubbed)."""
import json
import pytest

from m10_chatbot.src import brain
from m10_chatbot.src.session import Session, SessionStore
from m10_chatbot.src.feedback import log_feedback, read_feedback
from m10_chatbot.src import rewrite as rw
from m10_chatbot.src import router as rt


def test_api_liveness_and_new_conversations(monkeypatch):
    from fastapi.testclient import TestClient
    from m10_chatbot.server import app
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


# ---------------- session ----------------
def test_session_trims_history():
    s = Session("t1", max_turns=2)
    for i in range(10):
        s.add("user", f"u{i}")
        s.add("assistant", f"a{i}")
    assert len(s.history()) == 4
    assert s.history()[0]["content"] == "u8"


def test_store_reuses_sessions():
    st_ = SessionStore()
    a = st_.get("x")
    a.add("user", "hi")
    assert st_.get("x").turns[0]["content"] == "hi"
    st_.reset("x")
    assert len(st_) == 0


# ---------------- rewrite fallback ----------------
def test_rewrite_no_history_is_identity():
    assert rw.rewrite("What is churn?", []) == {"question": "What is churn?", "rewritten": False}


def test_rewrite_falls_back_on_bad_llm_output(monkeypatch):
    monkeypatch.setattr(rw, "chat", lambda *a, **k: {"text": "not json"})
    out = rw.rewrite("and in April?", [{"role": "user", "content": "SME churn in March?"}])
    assert out == {"question": "and in April?", "rewritten": False}


def test_rewrite_accepts_good_output(monkeypatch):
    monkeypatch.setattr(rw, "chat",
                        lambda *a, **k: {"text": json.dumps({"question": "SME churn in April?"})})
    out = rw.rewrite("and in April?", [{"role": "user", "content": "SME churn in March?"}])
    assert out["rewritten"] and "April" in out["question"]


# ---------------- router fail-open ----------------
def test_router_fail_open(monkeypatch):
    monkeypatch.setattr(rt, "chat", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("api down")))
    assert rt.route("what is churn?") == "kb"


def test_router_unknown_intent_defaults_kb(monkeypatch):
    monkeypatch.setattr(rt, "chat", lambda *a, **k: {"text": json.dumps({"intent": "cook"})})
    assert rt.route("recipe for cake") == "kb"


# ---------------- brain paths ----------------
def test_out_of_scope_never_calls_kb(monkeypatch):
    called = []
    monkeypatch.setattr(brain, "route", lambda t: "out_of_scope")
    monkeypatch.setattr(brain, "kb_answer",
                        lambda *a, **k: called.append(1) or {})
    out = brain.chat_turn("s-oos", "write me a poem about cats")
    assert out["intent"] == "out_of_scope"
    assert "TelcoNova" in out["reply"]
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


# ---------------- feedback ----------------
def test_feedback_jsonl_roundtrip(tmp_path, monkeypatch):
    from m10_chatbot.src import feedback as fb
    monkeypatch.setattr(fb, "LOG", tmp_path / "fb.jsonl")
    rec = log_feedback("s1", 3, "what is churn?", "up")
    rows = read_feedback()
    assert rows == [rec]
    assert set(rec) == {"ts", "session", "turn", "question", "verdict"}
    with pytest.raises(AssertionError):
        log_feedback("s1", 3, "q", "meh")
