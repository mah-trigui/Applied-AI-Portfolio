"""Part of the Applied AI Portfolio (chatbot / brain).

Chatbot brain: route => (rewrite => RAG assistant RAG answer) with safe non-KB paths.

Flow per user message:
  1. router.route() => intent
  2. smalltalk / out_of_scope => fixed friendly replies (no LLM free-form text,
     so the bot can never hallucinate outside the kb path)
  3. kb => rewrite follow-up against session history => the RAG answer function (grounded,
     cited, refuses when unsupported)
Every reply is recorded in the session so follow-ups see it.

No real subscriber or network records are used."""
# Applied AI Portfolio | chatbot | brain (synthetic TelcoNova data)
from rag_assistant.src.answer import answer as kb_answer
from chatbot.src.session import STORE
from chatbot.src.rewrite import rewrite
from chatbot.src.router import route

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


def _is_followup_turn(message: str) -> bool:
    match_obj = message.lower().strip()
    return len(match_obj) < 40 and any(match_obj.startswith(p) or p in match_obj for p in _OUT_RE)


def chat_turn(session_id: str, message: str, variant: str = DEFAULT_VARIANT,
              model=None) -> dict:
    sess = STORE.get(session_id)
    intent = route(message)
    if intent == "out_of_scope" and sess.turns and _is_followup_turn(message):
        ctx = " | ".join(f"{m['role']}: {m['content'][:80]}" for m in sess.history()[-2:])
        intent = route(f"(context: {ctx}) follow-up: {message}")
    payload = {"session": session_id, "intent": intent, "question": message}

    if intent == "smalltalk":
        reply, cited, rewritten = SMALLTALK, [], message
    elif intent == "out_of_scope":
        reply, cited, rewritten = OUT_OF_SCOPE, [], message
    else:
        rw = rewrite(message, sess.history())
        rewritten = rw["question"]
        got = kb_answer(rewritten, variant, model=model)
        reply, cited = got["answer"], got["cited"]
        payload.update(rewritten_flag=rw["rewritten"], latency_s=got["latency_s"],
                   prompt_tokens=got["prompt_tokens"], completion_tokens=got["completion_tokens"],
                   cached=got["cached"],
                   sources=[c["doc_id"] for c in got["chunks"]])

    user_msg = sess.add("user", message)
    sess.add("assistant", reply)
    payload.update(reply=reply, citations=cited, standalone=rewritten,
               turn=user_msg["n"])
    return payload
