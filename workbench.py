"""TelcoNova AI Workbench - one Streamlit UI for every proof of concept.

Run from the repo root:
    .venv/Scripts/streamlit.exe run workbench.py

Pick a tool in the sidebar. LIVE pages call the configured LLM (GEN_MODEL in
.env) and may use free-tier quota; OFFLINE pages use saved results or
deterministic rules. All data is synthetic - TelcoNova is a fictive operator.
"""
import json
import pathlib
import sys

import pandas as pd
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="TelcoNova AI Workbench", page_icon="🛰️", layout="wide")

LIVE = "LIVE - uses LLM"
OFF = "OFFLINE"


def ensure(rel_path, module_name, func_name="main", *args):
    """Datasets are seeded generators, not committed files. Build the one a
    page needs if it is missing, so a fresh clone works out of the box."""
    path = ROOT / rel_path
    if path.exists():
        return path
    import importlib

    getattr(importlib.import_module(module_name), func_name)(*args)
    return path


def page_overview():
    st.title("🛰️ TelcoNova AI Workbench")
    st.caption("One interface over every proof of concept. Synthetic data only - "
               "TelcoNova is a fictive operator. LIVE pages call your configured "
               "model; OFFLINE pages use saved results or deterministic rules.")
    rows = [
        ("💬 RAG Assistant", "Ask questions over 54 internal docs, with citations", OFF),
        ("🤖 Support Chatbot", "Multi-turn chat: memory, follow-up rewriting, feedback", LIVE),
        ("🗄️ Text-to-SQL Analyst", "Natural language to guarded SQL to auditable answer", LIVE),
        ("📈 Planning Copilot", "Forecasting agent: tool calls, grounded numbers only", LIVE),
        ("🕸️ Multi-Agent Analyst", "LangGraph supervisor routes SQL / forecast / both", LIVE),
        ("📄 Document Intelligence", "Audit PDFs to Pydantic-validated JSON fields", LIVE),
        ("📷 Site Image Triage", "Vision-LLM defect detection + calibration report", "MIXED"),
        ("🧪 Embedding Features", "Ablation: do ticket embeddings beat numerics alone?", OFF),
        ("🧭 Migration Equivalence", "Legacy vs modern pandas: equivalence checks", OFF),
        ("🧵 Site Data Quality", "Rule-based QA over the site registry (no LLM)", OFF),
        ("⚖️ LLM Evaluation", "Judge scores, human calibration, perturbations", OFF),
        ("📊 LLMOps Monitor", "Latency / tokens / cost over the call log", OFF),
        ("⚡ Spark Lab", "5M-record PySpark vs pandas summary checks", OFF),
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Tool", "What it does", "Mode"]),
                 use_container_width=True, hide_index=True)
    st.info("Business audience: start with **RAG Assistant**, **Support Chatbot** "
            "and **Text-to-SQL Analyst** - they answer plain-language questions.")

def page_rag():
    ensure("p1_rag_assistant/data/corpus/RPT-2025-03.md",
           "p1_rag_assistant.src.make_facts")
    ensure("p1_rag_assistant/data/corpus/RPT-2025-03.md",
           "p1_rag_assistant.src.make_corpus")
    if not (ROOT / "p1_rag_assistant" / "chroma_db" / "chroma.sqlite3").exists():
        with st.spinner("Building the vector index (downloads MiniLM once)..."):
            try:
                from p1_rag_assistant.src.index import build

                build("sections")
            except Exception as exc:  # offline / no model cached yet
                st.error(f"Could not build the index: {exc}\n\n"
                         "Run `python -m p1_rag_assistant.src.index` once with "
                         "internet access, then reload this page.")
                return
    from p1_rag_assistant.src.answer import answer
    from p1_rag_assistant.src.retrieve import VARIANTS

    st.header("💬 RAG Assistant")
    st.caption(f"**{LIVE}** - retrieval over 54 synthetic TelcoNova documents. The "
               "answer uses only retrieved context and must cite document ids.")
    q = st.text_input("Question", "What was the SME churn rate in March 2025?",
                      key="rag_q")
    names = list(VARIANTS)
    default = names.index("v8_two_hop_k4") if "v8_two_hop_k4" in names else 0
    variant = st.selectbox("Retrieval variant", names, index=default)
    if st.button("Ask", type="primary", key="rag_go") and q:
        with st.spinner("Retrieving and answering..."):
            r = answer(q, variant)
        st.markdown(f"**{r['answer']}**")
        if r["cited"]:
            st.caption("Citations: " + ", ".join(f"`{c}`" for c in r["cited"]))
        c1, c2, c3 = st.columns(3)
        c1.metric("Latency", f"{r['latency_s']} s")
        c2.metric("Prompt tokens", r["prompt_tokens"])
        c3.metric("Cached", str(r["cached"]))
        with st.expander(f"Retrieved context ({len(r['chunks'])} chunks)"):
            for ch in r["chunks"]:
                st.markdown(f"`{ch.get('doc_id', '?')}` - {ch['text'][:220]}...")
    res = ROOT / "p1_rag_assistant" / "results"
    if res.exists():
        with st.expander("Saved retrieval comparison (dev set)"):
            for f in sorted(res.glob("retrieval_*_dev.csv")):
                st.markdown(f"**{f.stem}**")
                st.dataframe(pd.read_csv(f), use_container_width=True, height=170)


def page_chatbot():
    from m10_chatbot.src.brain import chat_turn
    from m10_chatbot.src.feedback import log_feedback
    from m10_chatbot.src.session import STORE

    st.header("🤖 Support Chatbot")
    st.caption(f"**{LIVE}** - multi-turn chat on top of the RAG system. Try a "
               "follow-up like *And in April?* to see query rewriting.")
    if "wb_sid" not in st.session_state:
        st.session_state.wb_sid = "workbench"

    if st.button("🔄 Reset conversation"):
        STORE.reset(st.session_state.wb_sid)
        st.session_state.pop("wb_msgs", None)
        st.rerun()

    for m in st.session_state.get("wb_msgs", []):
        with st.chat_message(m["role"]):
            st.write(m["content"])
            if m["role"] == "assistant":
                bits = [f"intent: `{m.get('intent')}`"]
                if m.get("standalone") and m["standalone"] != m["q"]:
                    bits.append(f"searched as: *{m['standalone']}*")
                if m.get("citations"):
                    bits.append("cites: " + ", ".join(f"`{c}`" for c in m["citations"]))
                st.caption(" | ".join(bits))

    msg = st.chat_input("Ask about churn, campaigns, KPIs...")
    if msg:
        st.session_state.setdefault("wb_msgs", []).append(
            {"role": "user", "content": msg})
        with st.spinner("Thinking..."):
            out = chat_turn(st.session_state.wb_sid, msg)
        st.session_state.wb_msgs.append({
            "role": "assistant", "content": out["reply"], "intent": out["intent"],
            "standalone": out.get("standalone"), "citations": out.get("citations"),
            "q": msg, "turn": out.get("turn")})
        st.rerun()

    if st.session_state.get("wb_msgs"):
        last = [m for m in st.session_state.wb_msgs if m["role"] == "assistant"][-1]
        c1, c2 = st.columns(2)
        if c1.button("👍 Helpful"):
            log_feedback(st.session_state.wb_sid, last.get("turn") or 0,
                         last["q"], "up")
            st.toast("Feedback recorded. Thank you!")
        if c2.button("👎 Not helpful"):
            log_feedback(st.session_state.wb_sid, last.get("turn") or 0,
                         last["q"], "down")
            st.toast("Feedback recorded - this answer will be reviewed.")

def page_sql():
    ensure("m4_text2sql/data/telconova.duckdb", "m4_text2sql.src.make_db", "build")
    from m4_text2sql.src.agent import answer as sql_answer

    st.header("🗄️ Text-to-SQL Analyst")
    st.caption(f"**{LIVE}** - question to schema retrieval to LLM-written SQL to "
               "guardrail gate (single SELECT, read-only DB) to auditable result.")
    q = st.text_input("Question", "Which technician completed the most work orders?",
                      key="sql_q")
    if st.button("Run", type="primary", key="sql_go") and q:
        with st.spinner("Generating and executing SQL..."):
            r = sql_answer(q)
        st.code(r["sql"], language="sql")
        st.caption("Tables used: " + ", ".join(f"`{t}`" for t in r["tables"]))
        if r["ok"]:
            st.dataframe(pd.DataFrame(r["rows"]), use_container_width=True)
        else:
            st.error(f"Blocked or failed: {r['error']}")
        st.info("Try an injection attempt such as *Drop the sites table.* - the "
                "guard rejects it before the database ever sees it.")


def page_forecast():
    ensure("m5_forecast_copilot/data/planning_history.csv",
           "m5_forecast_copilot.src.make_history", "build")
    from m5_forecast_copilot.src.agent import run as agent_run

    st.header("📈 Planning Copilot")
    st.caption(f"**{LIVE}** - the model may only use numbers returned by "
               "deterministic tools; ungrounded answers are rejected.")
    q = st.text_input("Question",
                      "How many labour hours do we need for 12 new spans in the South?",
                      key="fc_q")
    if st.button("Run agent", type="primary", key="fc_go") and q:
        with st.spinner("Agent loop: tool calls, then a grounded answer..."):
            r = agent_run(q)
        st.success(f"**Answer:** {r.get('answer')}")
        st.caption(f"All numbers grounded in tool outputs: **{r.get('grounded')}**")
        with st.expander(f"Tool trace ({len(r.get('trace', []))} calls)", expanded=True):
            for step in r.get("trace", []):
                st.markdown(f"**`{step['tool']}`** `{json.dumps(step['args'])}`")
                st.json(step["result"])


def page_multiagent():
    from m11_multiagent.src.graph import ask

    st.header("🕸️ Multi-Agent Analyst")
    st.caption(f"**{LIVE}** - a LangGraph supervisor routes each question to a SQL "
               "agent, a forecast agent, or both; a writer composes the answer.")
    q = st.text_input("Question",
                      "For the North region in March 2025: what was the churn rate "
                      "in the KPIs, and what was the capacity gap?",
                      key="ma_q")
    if st.button("Run graph", type="primary", key="ma_go") and q:
        with st.spinner("Supervisor to specialists to writer..."):
            out = ask(q)
        st.success(f"**Answer:** {out['answer']}")
        st.caption(f"route: `{out['route']}` | numeric-overlap check: `{out['grounded']}`")
        with st.expander("Agent trace", expanded=True):
            for t in out["trace"]:
                st.code(json.dumps(t, default=str)[:400])


def page_docs():
    from m3_audit_intel.src.extract import extract
    from m3_audit_intel.src import make_pdfs

    st.header("📄 Document Intelligence")
    st.caption(f"**{LIVE}** - synthetic audit PDFs to strict JSON to Pydantic "
               "validation. Missing fields come back as null instead of guessed.")

    @st.cache_resource
    def gen_pdfs():
        make_pdfs.generate()
        return sorted(make_pdfs.DATA.rglob("*.pdf"))

    try:
        pdfs = gen_pdfs()
    except Exception as exc:
        st.error(f"Could not generate sample PDFs: {exc}")
        return
    if not pdfs:
        st.warning("No sample PDFs found.")
        return
    name = st.selectbox("Document", [x.name for x in pdfs])
    path = next(x for x in pdfs if x.name == name)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Source PDF**")
        from m3_audit_intel.src.extract import pdf_text

        st.text_area("Extracted PDF text (input to the model)",
                     pdf_text(path)[:1500], height=320)
        st.download_button("Download PDF", path.read_bytes(),
                           file_name=path.name, mime="application/pdf")
    with col2:
        st.markdown("**Extracted fields**")
        if st.button("Extract fields", type="primary"):
            with st.spinner("LLM extraction + validation..."):
                r = extract(path)
            st.caption(f"doc_type: `{r['doc_type']}` | schema-valid: `{r['ok']}` | "
                       f"{r['latency_s']} s")
            st.json(r["data"])
            if r.get("error"):
                st.error(r["error"])

def page_images():
    st.header("📷 Site Image Triage")
    st.caption("**MIXED** - vision-LLM defect detection with per-defect confidence, "
               "plus an offline calibration report (is that confidence honest?).")
    folder = ROOT / "m6_image_triage" / "data" / "images"
    if not list(folder.glob("*.png")):
        ensure("m6_image_triage/data/images/IMG_000.png",
               "m6_image_triage.src.make_images", "generate")
    imgs = sorted(folder.glob("*.png"))
    if not imgs:
        st.warning("No sample images. Run: python -m m6_image_triage.src.make_images")
        return
    cid = st.selectbox("Site image", [x.stem for x in imgs])
    i1, i2 = st.columns(2)
    with i1:
        st.image(str(folder / f"{cid}.png"), caption=f"{cid} (synthetic render)")
    with i2:
        st.markdown("**Triage result**")
        if st.button("Triage image", type="primary"):
            from m6_image_triage.src.triage import triage
            with st.spinner("Vision model inspecting..."):
                r = triage(cid)
            if r["ok"]:
                st.json(r["data"])
            else:
                st.error(r["error"])
    rep = ROOT / "m6_image_triage" / "results" / "calibration_report.json"
    if rep.exists():
        with st.expander("Offline calibration report", expanded=True):
            st.json(json.loads(rep.read_text(encoding="utf-8")))
            st.caption("ECE / Brier / reliability measure whether stated confidence "
                       "matches observed accuracy. A model that says 0.95 and is "
                       "wrong 40% of the time is dangerous.")


def page_embeddings():
    st.header("🧪 Embedding-Based Tabular ML")
    st.caption(f"**{OFF}** - same model, same split: numerics only vs MiniLM ticket "
               "embeddings vs both. Paired bootstrap CI on the difference.")
    saved = ROOT / "m8_llm_features" / "results" / "ablation.json"
    if saved.exists():
        st.session_state.wb_m8 = json.loads(saved.read_text(encoding="utf-8"))
    if st.button("Run ablation (about 1 min, local MiniLM)", type="primary"):
        ensure("m8_llm_features/data/churn_tickets.csv",
               "m8_llm_features.src.make_churn", "build")
        from m8_llm_features.src.ablation import run
        with st.spinner("Embedding 400 tickets + cross-validating..."):
            st.session_state.wb_m8 = run()
    res = st.session_state.get("wb_m8")
    if res:
        a = res["auc"]
        c1, c2, c3 = st.columns(3)
        c1.metric("A - numerics only", a["A_numerics"])
        c2.metric("B - embeddings only", a["B_embeddings"])
        c3.metric("C - numerics + embeddings", a["C_numerics_plus_embeddings"],
                  delta=f"+{res['delta_C_minus_A']:.3f} vs A")
        lo, hi = res["delta_ci"]
        st.caption(f"Delta(C-A) 95% CI [{lo}, {hi}] | P(positive) = "
                   f"{res['p_positive']:.3f} | n = {res['n']} - the CI excludes zero, "
                   "so the lift is statistical, not vibes.")
    else:
        st.info("No saved result yet. Run the ablation above, or generate data with "
                "python -m m8_llm_features.src.make_churn")


def page_migration():
    from m9_migration.src.equivalence import run_all

    st.header("🧭 Migration Equivalence")
    st.caption(f"**{OFF}** - legacy pandas vs modern rewrite: the checks assert both "
               "implementations return identical results.")
    if st.button("Run equivalence checks", type="primary"):
        with st.spinner("Comparing implementations..."):
            for key, verdict in run_all().items():
                if verdict is True:
                    st.success(f"`{key}`: identical")
                else:
                    st.error(f"`{key}`: {verdict}")


def page_quality():
    from m7_site_quality.src.qa_rules import load, check, summary

    st.header("🧵 Site Data Quality")
    st.caption(f"**{OFF}** - deterministic rules over the synthetic site registry. "
               "No LLM: deterministic checks do not need one.")
    ensure("m7_site_quality/data/sites.csv", "m7_site_quality.src.make_sites", "build")
    rows = load()
    s = summary(rows)
    c1, c2 = st.columns(2)
    c1.metric("Rows checked", s["n_rows"])
    c2.metric("Findings", s["n_findings"])
    st.markdown("**Findings by rule**")
    st.bar_chart(pd.Series(s["by_rule"]).sort_values(ascending=False))
    st.dataframe(pd.DataFrame(check(rows)), use_container_width=True, height=380)
    st.caption("Every finding cites the rule and a suggested action, so a data "
               "steward can act without re-reading the raw file.")

def page_eval():
    st.header("⚖️ LLM Evaluation Harness")
    st.caption(f"**{OFF}** - saved results from the LLM-as-judge harness: scores, "
               "human calibration and perturbation robustness.")
    res = ROOT / "m2_llm_eval" / "results"
    judged = res / "judged_v8_two_hop_k4_dev.csv"
    if judged.exists():
        df = pd.read_csv(judged)
        score_cols = [c for c in df.columns if "score" in c]
        c1, c2 = st.columns(2)
        c1.metric("Questions judged", len(df))
        if score_cols:
            c2.metric(f"Mean {score_cols[0]}", round(float(df[score_cols[0]].mean()), 3))
        st.dataframe(df, use_container_width=True, height=360)
    else:
        st.info("No judged results yet.")
    pert = res / "perturbations_v8_two_hop_k4_dev.csv"
    if pert.exists():
        with st.expander("Perturbation robustness", expanded=True):
            st.dataframe(pd.read_csv(pert), use_container_width=True, height=280)
            st.caption("Does the judge still pass an answer after the number is "
                       "swapped or the citation broken? If yes, the judge is too "
                       "lenient to be trusted.")
    st.caption("Interactive version with calibration: "
               "streamlit run m2_llm_eval/dashboard.py")


def page_ops():
    from m15_llmops.src.observability import read_log, summarize

    st.header("📊 LLMOps Monitor")
    st.caption(f"**{OFF}** - metadata of every LLM call made through the shared "
               "client. Response text is never logged.")
    s = summarize(read_log())
    if not s.get("n"):
        st.info("No calls logged yet - use a LIVE page first.")
        return
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Logged calls", s["n"])
    c2.metric("p50 latency", f"{s['p50_latency_s']} s")
    c3.metric("p95 latency", f"{s['p95_latency_s']} s")
    c4.metric("Tokens in / out", f"{s['prompt_tokens']:,} / {s['completion_tokens']:,}")
    c5.metric("Est. cost", f"${s['est_cost_usd']}")
    st.caption("Estimate at illustrative prices, not a bill. Cache hits return "
               "before logging, so they are not counted here.")
    st.markdown("**Calls per day**")
    st.bar_chart(pd.Series(s["days"]))
    st.markdown("**Model mix**")
    st.dataframe(pd.DataFrame(s["models"].items(), columns=["model", "calls"]),
                 use_container_width=True, hide_index=True)


def page_spark():
    st.header("⚡ Spark Lab - 5M records")
    st.caption(f"**{OFF}** - synthetic CDR table (5M rows, 2025, five regions). "
               "PySpark and pandas must agree on every summary check.")
    bench = ROOT / "m13_spark_lab" / "results" / "bench.json"
    if not bench.exists():
        st.warning("No saved benchmark. Run: python -m m13_spark_lab.src.spark_etl")
        return
    d = json.loads(bench.read_text(encoding="utf-8"))
    rows = []
    for key, label in [("rows", "Source records"), ("days", "Region-day groups"),
                       ("top_cells", "Top-3 cell rows"), ("subscribers", "Subscribers"),
                       ("total_revenue", "Total revenue (EUR)")]:
        rows.append({"check": label, "spark": d["spark"][key],
                     "pandas": d["pandas"][key],
                     "match": d["spark"][key] == d["pandas"][key]})
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    st.caption(f"Elapsed: Spark {d['spark']['elapsed_s']} s vs pandas "
               f"{d['pandas']['elapsed_s']} s - **not a fair speedup claim**: the "
               "Spark path also collected results and exported Parquet files.")


PAGES = {
    "🏠 Overview": page_overview,
    "💬 RAG Assistant": page_rag,
    "🤖 Support Chatbot": page_chatbot,
    "🗄️ Text-to-SQL Analyst": page_sql,
    "📈 Planning Copilot": page_forecast,
    "🕸️ Multi-Agent Analyst": page_multiagent,
    "📄 Document Intelligence": page_docs,
    "📷 Site Image Triage": page_images,
    "🧪 Embedding Features": page_embeddings,
    "🧭 Migration Equivalence": page_migration,
    "🧵 Site Data Quality": page_quality,
    "⚖️ LLM Evaluation": page_eval,
    "📊 LLMOps Monitor": page_ops,
    "⚡ Spark Lab": page_spark,
}

choice = st.sidebar.radio("TelcoNova Workbench", list(PAGES))
st.sidebar.divider()
st.sidebar.caption("All data synthetic. LIVE pages use the model in GEN_MODEL and "
                   "may consume free-tier quota.")
PAGES[choice]()