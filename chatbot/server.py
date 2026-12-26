"""Part of the Applied AI Portfolio (chatbot / server).

FastAPI service for the TelcoNova support chatbot (deployable in API deployment).

Run from repo root:
    uvicorn chatbot.server:app --port 8090

All data in this workspace is fictitious TelcoNova data."""
# --- chatbot / server -------------------------------------------
import pathlib
import sys
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chatbot.src.brain import chat_turn  # noqa: E402
from chatbot.src.feedback import log_feedback  # noqa: E402
from chatbot.src.session import STORE  # noqa: E402

app = FastAPI(title="TelcoNova Support Chatbot (POC)", version="0.1.0")


class ChatIn(BaseModel):
    session_id: str = Field(default_factory=lambda: uuid4().hex)
    message: str
    variant: str = "v8_two_hop_k4"


class FeedbackIn(BaseModel):
    session_id: str
    turn: int
    question: str
    verdict: Literal["up", "down"]


@app.get("/health")
def health():
    return {"status": "ok", "sessions": len(STORE)}


@app.post("/chat")
def chat(b: ChatIn):
    return chat_turn(b.session_id, b.message, variant=b.variant)


@app.post("/feedback")
def feedback(b: FeedbackIn):
    return log_feedback(b.session_id, b.turn, b.question, b.verdict)
