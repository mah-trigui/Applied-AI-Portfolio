"""Thumbs up/down feedback, appended to a JSONL log (mini production-feedback loop)."""
import json, pathlib, time

ROOT = pathlib.Path(__file__).resolve().parents[2]
LOG = ROOT / "m10_chatbot" / "results" / "feedback.jsonl"


def log_feedback(session_id: str, turn_n: int, question: str, verdict: str):
    assert verdict in ("up", "down"), f"bad verdict {verdict!r}"
    LOG.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": round(time.time(), 3), "session": session_id, "turn": turn_n,
           "question": question, "verdict": verdict}
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def read_feedback():
    if not LOG.exists():
        return []
    return [json.loads(l) for l in LOG.read_text(encoding="utf-8").splitlines() if l.strip()]
