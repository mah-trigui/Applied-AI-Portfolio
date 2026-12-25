# 🤖 TelcoNova Support Chatbot (POC)

A multi-turn **customer-support chatbot** whose brain is the P1 RAG system.
The chat layer is new (memory, follow-up rewriting, intent routing, feedback);
retrieval and grounded answering are reused from `p1_rag_assistant` — an
honest "chatbot on top of RAG" architecture.

> ⚠️ All data synthetic (fictive operator "TelcoNova"). Free-tier LLM.
> POC, not production: in-memory sessions, small eval set (13 turns).

## Architecture

```
user message
   ├─ router (LLM, JSON) ── smalltalk ──► fixed friendly reply
   │                    └─ out_of_scope ─► fixed refusal (KB never touched)
   └─ kb ─► rewriter (LLM: follow-up -> standalone question, validated)
              └─► P1 RAG (hybrid BM25+vector, two-hop) ─► cited answer / refusal
every reply -> session memory; 👍/👎 -> feedback.jsonl (mini feedback loop)
```

Guardrail-style choices:
- Router **fails open into the grounded kb path** (never into free-form text).
- Non-kb replies are fixed strings — the bot cannot hallucinate outside RAG.
- Rewrites are validated; a bad rewrite falls back to the raw question.
- Mid-conversation follow-ups misrouted as out-of-scope are re-routed once
  with history context (found by the eval, fixed in `brain.py`).

## Evaluation (13-turn multi-turn golden set, 6 conversations)

| metric | score |
|---|---|
| intent routing accuracy | **13/13 = 1.00** |
| later knowledge turns containing required terms | **6/6** |
| replies containing a percent sign (format only) | **2/2** |

These checks do not establish answer correctness. Six of the ten knowledge
turns returned "I don't know". Screenshots 01-03 replay selected evaluation
replies in the Streamlit UI; 04 is the original scope and small-talk capture.

The eval drove two real fixes: the router prompt now treats "Did it work?" as
a kb follow-up, and the rewriter prompt uses the corpus vocabulary
("logo churn rate"), which fixed a retrieval miss. See `results/eval_turns.csv`.

## Usage

First run the synthetic corpus and index preparation in the root README.

```bash
python -m m10_chatbot.src.make_golden     # golden conversations (no API)
python -m m10_chatbot.src.eval            # eval (LLM calls, cached)
python -m pytest m10_chatbot/tests -q

# API service (used later by M12 Docker/GCP deployment)
uvicorn m10_chatbot.server:app --port 8090
#   GET /health · POST /chat {session_id, message} · POST /feedback

# chat UI
streamlit run m10_chatbot/app.py
```

For fresh captures, start Streamlit on port 8590, install Playwright and its
Chromium browser and run `python -m m10_chatbot.make_screenshots`. This
requires live model access. Review the answers before replacing any evidence.
