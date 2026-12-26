# TelcoNova Support Chatbot (POC)

**Goal:** a real customer-support *chatbot* whose brain is the RAG assistant system.
This adds the "chatbot" keyword with an honest architecture story: the chat
layer is new, the retrieval/answering is reused from `rag_assistant`.

> ⚠️ All data synthetic (fictive operator "TelcoNova"). Free-tier LLM only.
> POC, not production.

## What makes this a chatbot (and not just another RAG form)

| Feature | Module |
|---|---|
| Multi-turn conversation memory (last N turns) | `src/session.py` |
| **Follow-up rewriting**: "and in the South?" → standalone question | `src/rewrite.py` |
| Intent routing: small talk / out-of-scope / knowledge question | `src/router.py` |
| Grounded answers with citations (from the RAG assistant) | reuse `rag_assistant.src.answer.answer()` |
| 👍/👎 feedback logged to JSONL (mini "production feedback" story) | `src/feedback.py` |
| FastAPI backend `/chat` + `/health` (deployable service) | `server.py` |
| Chat UI (Streamlit `st.chat_message`) | `app.py` |
| Eval: multi-turn golden set + rewrite accuracy | `src/make_golden.py`, `src/eval.py` |

## Design decisions

- **Rewriter is an LLM call** (temp 0, JSON out) but validated: if the rewrite
  is empty or just echoes the raw follow-up, we fall back to the raw question.
  Rewrites are cached like every other LLM call (`shared/llm_client`).
- **Router** is one cheap LLM call returning `{"intent": "kb|smalltalk|out_of_scope"}`.
  Out-of-scope gets a polite refusal; small talk gets a short friendly reply
  that steers back to telecom topics. Router failure → default `kb` (fail-open
  into the grounded path, never into an ungrounded answer).
- Session state lives in memory (dict keyed by session id). Honest limitation:
  no persistence, single process — fine for a POC, stated in README.
- The FastAPI server exists so the deploy folder can Dockerize/deploy it unchanged.

## Build steps (do in order, verify each)

1. `src/session.py` — SessionStore: add user msg, add assistant msg, last 6 turns.
   Test: trimming works, ids unique.
2. `src/rewrite.py` — `rewrite(question, history) -> str`. Prompt: "rewrite the
   follow-up as a standalone question or return it unchanged". Test with 3
   canned histories (no API needed if cached; else 3 API calls).
3. `src/router.py` — `route(text) -> intent`. Test with canned examples.
4. `src/feedback.py` — append JSONL `{ts, session, turn, question, verdict}`.
5. `src/brain.py` — orchestration:
   route → (smalltalk/out) reply directly, else rewrite → `rag_assistant.src.answer.answer()` →
   return answer + citations + rewritten question + intent.
6. `server.py` — FastAPI: `POST /chat {session_id, message}` → JSON;
   `POST /feedback`; `GET /health`. Run: `uvicorn chatbot.server:app`.
7. `app.py` — Streamlit chat UI: `st.chat_message`, history in
   `st.session_state`, thumbs buttons calling `feedback.py`, sidebar showing
   the *rewritten* question + retrieved doc ids (great for screenshots).
8. `src/make_golden.py` — ~12 multi-turn conversations (2–3 turns each) built
   on the RAG golden facts: follow-ups with pronouns/ellipsis ("and in April?",
   "what about the LARGE segment?", "why did it fail?"), small-talk openers,
   out-of-scope questions ("write me a poem about cats").
9. `src/eval.py` — metrics:
   - **rewrite accuracy**: rewritten question contains the right entities
     (segment/month/region) — rule-based check, no API;
   - **routing accuracy** on the golden intents;
   - **end-to-end answer correctness** reusing the RAG assistant's gold answers for the
     final turn.
10. `tests/test_m10.py` — offline tests: session trimming, rewrite fallback,
    router fail-open, feedback JSONL schema, out-of-scope path never calls KB.
11. Run eval, write results into `results/`, screenshot the UI:
    - `01_chat_followup.png` — conversation where a follow-up is resolved
      (sidebar shows the standalone rewrite + citations),
    - `02_refusal_scope.png` — out-of-scope refusal + small talk handled,
    - `03_feedback_eval.png` — feedback bar + eval summary table.
12. README with CV line + honesty notes. Copy screenshots to
      `ai-portfolio-profile/screenshots/chatbot__*.png`.

## Definition of done

- `pytest chatbot/tests -q` green (offline).
- Eval script prints rewrite/routing/answer accuracy; results CSV saved.
- 3 screenshots exist and show chat bubbles, rewrite, citations, feedback.
- `server.py` answers `POST /chat` locally (curl test) — ready for Docker deployment.

## CV line (draft)

> **Support chatbot (POC)** — multi-turn customer-support chatbot over a RAG
> backend: LLM follow-up rewriting, intent routing with safe refusals, cited
> answers and feedback logging; FastAPI service + Streamlit UI.
> Keywords: chatbot, multi-turn, RAG, query rewriting, intent routing, FastAPI.
