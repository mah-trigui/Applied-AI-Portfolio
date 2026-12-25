"""Chatbot brain: route -> (rewrite -> P1 RAG answer) with safe non-KB paths.

Flow per user message:
  1. router.route() -> intent
  2. smalltalk / out_of_scope -> fixed friendly replies (no LLM free-form text,
     so the bot can never hallucinate outside the kb path)
  3. kb -> rewrite follow-up against session history -> p1.answer() (grounded,
     cited, refuses when unsupported)
Every reply is recorded in the session so follow-ups see it.
"""
from p1_rag_assistant.src.answer import answer as kb_answer
from m10_chatbot.src.session import STORE
from m10_chatbot.src.rewrite import rewrite
from m10_chatbot.src.router import route

DEFAULT_VARIANT = "v8_two_hop_k4"

SMALLTALK = ("Hi! I'm the TelcoNova assistant. I can answer questions about "
             "churn, retention campaigns, KPIs and network sites. What would "
             "you like to know?")
OUT_OF_SCOPE = ("I can only answer questions about TelcoNova business data "
                "(churn, campaigns, KPIs, sites, forecasts). I can't help "
                "with that topic.")


# follow-ups like "Did it work?" are meaningless without history; if the
# router calls them out_of_scope but we are mid-conversation, retry once
# with the history attached (fixes the conv02-style miss found in eval).
_OUT_RE = ("did it", "and ", "what about", "why did", "how about", "tell me more", "more details")


def _looks_like_followup(message: str) -> bool:
    m = message.lower().strip()
    return len(m) < 40 and any(m.startswith(p) or p in m for p in _OUT_RE)


def chat_turn(session_id: str, message: str, variant: str = DEFAULT_VARIANT,
              model=None) -> dict:
    sess = STORE.get(session_id)
    intent = route(message)
    if intent == "out_of_scope" and sess.turns and _looks_like_followup(message):
        ctx = " | ".join(f"{m['role']}: {m['content'][:80]}" for m in sess.history()[-2:])
        intent = route(f"(context: {ctx}) follow-up: {message}")
    out = {"session": session_id, "intent": intent, "question": message}

    if intent == "smalltalk":
        reply, cited, rewritten = SMALLTALK, [], message
    elif intent == "out_of_scope":
        reply, cited, rewritten = OUT_OF_SCOPE, [], message
    else:
        rw = rewrite(message, sess.history())
        rewritten = rw["question"]
        r = kb_answer(rewritten, variant, model=model)
        reply, cited = r["answer"], r["cited"]
        out.update(rewritten_flag=rw["rewritten"], latency_s=r["latency_s"],
                   prompt_tokens=r["prompt_tokens"], completion_tokens=r["completion_tokens"],
                   cached=r["cached"],
                   sources=[c["doc_id"] for c in r["chunks"]])

    user_msg = sess.add("user", message)
    sess.add("assistant", reply)
    out.update(reply=reply, citations=cited, standalone=rewritten,
               turn=user_msg["n"])
    return out
