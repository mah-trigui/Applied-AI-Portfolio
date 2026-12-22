# Portfolio: applied AI project module
"""TelcoNova Retention RAG Assistant — Streamlit UI.

Run from the repo root:
    .venv/Scripts/streamlit.exe run p1_rag_assistant/app.py
"""
import pathlib
import sys

import pandas as pd
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from p1_rag_assistant.src.answer import answer  # noqa: E402
from p1_rag_assistant.src.docs import load_docs  # noqa: E402
from p1_rag_assistant.src.index import get_client  # noqa: E402
from p1_rag_assistant.src.retrieve import VARIANTS  # noqa: E402

st.set_page_config(page_title="TelcoNova Retention RAG", page_icon="📡", layout="wide")

RESULTS = ROOT / "p1_rag_assistant" / "results"

EXAMPLES = [
    "What was the SME churn rate in March 2025?",
    "Which campaign targeted the Public sector and what was its result?",
    "How did the LARGE segment churn trend over 2025?",
    "What is TelcoNova's definition of gross churn?",
    "Who is the CEO of TelcoNova?",  # unanswerable on purpose
]


@st.cache_resource
def index_status():
    try:
        col = get_client().get_collection("chunks_sections")
        return col.count()
    except Exception:
        return 0


@st.cache_data
def load_corpus():
    return load_docs()


@st.cache_data
def load_eval():
    p = RESULTS / "retrieval_summary_dev.csv"
    return pd.read_csv(p) if p.exists() else None


st.title("📡 TelcoNova Retention RAG Assistant")
st.caption("Grounded Q&A over a synthetic corpus of B2B churn reports, campaign post-mortems and KPI policies. "
           "All data is fictive — TelcoNova does not exist.")

n_chunks = index_status()
if n_chunks == 0:
    st.warning("Index not found. Build it first: `python -m p1_rag_assistant.src.index`")
    st.stop()

tab_qa, tab_corpus, tab_eval = st.tabs(["💬 Ask", "📚 Corpus", "📊 Evaluation"])

# ---------------------------------------------------------------- Ask tab
with tab_qa:
    left, right = st.columns([2, 1])
    with left:
        question = st.text_input("Question", placeholder="Ask about churn, campaigns, KPIs...", key="q")
        ask = st.button("Ask", type="primary", key="ask_top")
    with right:
        variant = st.selectbox("Retrieval variant", list(VARIANTS), index=len(VARIANTS) - 1,
                               help="v7 = hybrid BM25+vector with id-aware tokenizer (best on dev).")

    if not ask:
        with st.expander("Try an example"):
            for ex in EXAMPLES:
                if st.button(ex, key=f"ex_{ex}", use_container_width=True):
                    st.session_state["q"] = ex
                    st.session_state["ask_top"] = True
                    st.rerun()

    if ask and question:
        with st.spinner("Retrieving + generating..."):
            r = answer(question, variant)
        st.subheader("Answer")
        st.markdown(f"**{r['answer']}**")
        m1, m2, m3 = st.columns(3)
        m1.metric("Latency", f"{r['latency_s']} s")
        m2.metric("Prompt tokens", r["prompt_tokens"] or "?")
        m3.metric("Citations", len(r["cited"]))
        if r["cited"]:
            st.markdown("**Sources:** " + " ".join(f"`[{d}]`" for d in r["cited"]))
        with st.expander(f"Retrieved chunks ({len(r['chunks'])})"):
            for c in r["chunks"]:
                st.markdown(f"**{c['chunk_id']}** · {c['title']} · score `{c['score']}`")
                st.text(c["text"][:400] + ("..." if len(c["text"]) > 400 else ""))
                st.divider()

# ---------------------------------------------------------------- Corpus tab
with tab_corpus:
    docs = load_corpus()
    st.caption(f"{len(docs)} documents · {n_chunks} indexed chunks (sections chunker)")
    types = sorted({d["type"] for d in docs})
    t = st.selectbox("Document type", ["(all)"] + types)
    shown = docs if t == "(all)" else [d for d in docs if d["type"] == t]
    pick = st.selectbox("Document", [f"{d['doc_id']} — {d['title']}" for d in shown])
    if pick:
        d = shown[[f"{x['doc_id']} — {x['title']}" for x in shown].index(pick)]
        st.markdown(f"`{d['doc_id']}` · {d['type']} · {d['date']}")
        st.markdown(d["body"])

# ---------------------------------------------------------------- Eval tab
with tab_eval:
    st.subheader("Retrieval variants — dev split")
    ev = load_eval()
    if ev is None:
        st.info("No eval results yet. Run `python -m p1_rag_assistant.src.quick_eval retrieval dev`.")
    else:
        st.dataframe(ev, hide_index=True, use_container_width=True)
        st.caption("hit_any = at least one gold doc in top-k · recall_all = all gold docs in top-k · "
                   "MRR = mean reciprocal rank of the best gold hit.")
    st.divider()
    st.subheader("Why hybrid + id-aware tokenizer wins")
    st.markdown(
        "- **BM25 alone** misses paraphrase; **vectors alone** blur exact ids like `CMP-05`.\n"
        "- **RRF fusion** (Reciprocal Rank Fusion) keeps both strengths.\n"
        "- **id-aware tokenizer** keeps `CMP-05` as one token so campaign ids match exactly.\n"
        "- Section chunking + title/date prefix gives every chunk enough context to stand alone."
    )
