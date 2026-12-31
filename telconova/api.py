"""REST API.

    uvicorn telconova.api:app --port 8600

Set TELCONOVA_API_KEY to require the X-API-Key header.
"""
import secrets
import uuid
from functools import lru_cache

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from .agent.copilot import Copilot
from .agent.intake import TicketIntake, extract_ticket
from .platform import Platform


@lru_cache(maxsize=1)
def get_platform() -> Platform:
    platform = Platform()
    if not platform.ready:
        raise HTTPException(503, "Run `python -m telconova.build` first")
    return platform


@lru_cache(maxsize=1)
def get_copilot() -> Copilot:
    return Copilot(get_platform())


def authorise(x_api_key: str | None = Header(None), platform: Platform = Depends(get_platform)):
    expected = platform.settings.api_key
    if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(401, "invalid API key")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class CopilotRequest(Question):
    thread_id: str | None = Field(None, max_length=64)


class Approval(BaseModel):
    thread_id: str
    approved: bool


class Message(BaseModel):
    message: str = Field(min_length=3, max_length=5000)


app = FastAPI(title="TelcoNova Decision Intelligence", version="2.0.0",
              description="Synthetic data only.")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready(platform: Platform = Depends(get_platform)):
    return {"ready": True, "model_configured": platform.gateway.available}


def _turn(thread_id, turn):
    return {"thread_id": thread_id, "answer": turn.answer, "pending_approval": turn.pending,
            "tools": [{"tool": e["tool"], "arguments": e["arguments"]} for e in turn.events],
            "unsupported_numbers": turn.unsupported_numbers, "mode": turn.mode}


@app.post("/v1/copilot", dependencies=[Depends(authorise)])
def ask_copilot(request: CopilotRequest, copilot: Copilot = Depends(get_copilot)):
    thread = request.thread_id or uuid.uuid4().hex
    return _turn(thread, copilot.ask(request.question, thread))


@app.post("/v1/copilot/approve", dependencies=[Depends(authorise)])
def approve(request: Approval, copilot: Copilot = Depends(get_copilot)):
    if not copilot.pending(request.thread_id):
        raise HTTPException(409, "nothing is waiting for approval")
    return _turn(request.thread_id, copilot.resume(request.thread_id, request.approved))


@app.post("/v1/knowledge/ask", dependencies=[Depends(authorise)])
def ask_knowledge(request: Question, platform: Platform = Depends(get_platform)):
    answer = platform.answerer.ask(request.question)
    return {"answer": answer.text, "verified": answer.verified, "abstained": answer.abstained,
            "mode": answer.mode, "sources": sorted({c.doc_id for c in answer.sources})}


@app.post("/v1/inbox", dependencies=[Depends(authorise)], response_model=TicketIntake)
def inbox(request: Message, platform: Platform = Depends(get_platform)):
    return extract_ticket(platform, request.message)[0]


@app.get("/v1/accounts/{account_id}", dependencies=[Depends(authorise)])
def account(account_id: str, platform: Platform = Depends(get_platform)):
    profile = platform.account_profile(account_id)
    if "error" in profile:
        raise HTTPException(404, profile["error"])
    return profile


@app.get("/v1/retention/plan", dependencies=[Depends(authorise)])
def plan(budget: float = 20000, platform: Platform = Depends(get_platform)):
    if not 0 < budget <= 1_000_000:
        raise HTTPException(422, "budget must be between 0 and 1,000,000")
    chosen = platform.plan(budget)
    return {"accounts": len(chosen), "cost": float(chosen.cost.sum()),
            "expected_value": float(chosen.expected_value.sum()),
            "rows": chosen.head(100).to_dict("records")}
