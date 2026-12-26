"""Part of the Applied AI Portfolio (chatbot / app).

TelcoNova Support Chatbot — Streamlit chat UI.

Run from repo root:
    .venv/Scripts/streamlit.exe run chatbot/app.py

No real subscriber or network records are used."""
# Applied AI Portfolio | chatbot | app (synthetic TelcoNova data)
import pathlib
import sys
from uuid import uuid4

import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chatbot.src.brain import chat_turn  # noqa: E402
from chatbot.src.feedback import log_feedback  # noqa: E402
from chatbot.src.session import STORE  # noqa: E402

st.set_page_config(page_title="TelcoNova Support Chatbot", page_icon="🤖", layout="centered")

st.title("🤖 TelcoNova Support Chatbot")
st.caption("Multi-turn chatbot grounded on the hybrid RAG knowledge base (synthetic data — TelcoNova is fictive). "
           "Try a follow-up like *and in April?* to see query rewriting.")

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.sid = uuid4().hex


def record_vote(turn, question, verdict):
    log_feedback(st.session_state.sid, turn, question, verdict)
    st.session_state[f"vote_{turn}"] = verdict

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            if m.get("citations"):
                st.caption("Sources: " + " ".join(f"`[{d}]`" for d in m["citations"]))
            if m.get("standalone") and m["standalone"] != m["question"]:
                st.caption(f"🔎 searched as: *{m['standalone']}*")
            turn = m["turn"]
            if f"vote_{turn}" in st.session_state:
                st.caption("Feedback recorded. Thank you!")
            else:
                c1, c2, _ = st.columns([1, 1, 6])
                for col, label, verdict in ((c1, "👍", "up"), (c2, "👎", "down")):
                    col.button(label, key=f"{verdict}_{turn}", on_click=record_vote,
                               args=(turn, m["question"], verdict))

prompt = st.chat_input("Ask about churn, campaigns, KPIs...")
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            r = chat_turn(st.session_state.sid, prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append(
        {"role": "assistant", "content": r["reply"], "citations": r["citations"],
         "standalone": r["standalone"], "question": prompt, "turn": r["turn"]})
    st.rerun()

with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1. **Intent router** — small talk and out-of-scope questions are "
        "handled without touching the knowledge base.\n"
        "2. **Follow-up rewriting** — elliptical questions are rewritten into "
        "standalone ones using the chat history.\n"
        "3. **Hybrid RAG** — hybrid BM25+vector retrieval, grounded answer with "
        "citations, safe refusal when unsupported.\n"
        "4. **Feedback loop** — 👍/👎 logged to JSONL.")
    if st.button("Reset conversation"):
        STORE.reset(st.session_state.sid)
        st.session_state.messages = []
        st.rerun()
