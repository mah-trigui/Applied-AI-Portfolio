"""Applied AI Portfolio - Portfolio Root / workbench.

TelcoNova AI Workbench - one Streamlit UI for every proof of concept.

Run from the repo root:
    .venv/Scripts/streamlit.exe run workbench.py

Pick a tool in the sidebar. LIVE pages call the configured LLM (GEN_MODEL in
.env) and may use free-tier quota; OFFLINE pages use saved results or
repeatable rules. All data is fictitious - TelcoNova is a fictive operator.

No real subscriber or network records are used."""
# Applied AI Portfolio | portfolio root | workbench (synthetic TelcoNova data)
import json
import pathlib
import runpy
import sys

import pandas as pd
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="TelcoNova AI Workbench", page_icon="🛰️", layout="wide")
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] [role="radiogroup"] label {
        align-items: center;
        margin-left: 0;
        padding-left: 0;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label p {
        margin: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

LIVE = "LIVE - uses LLM"
OFF = "OFFLINE"


def ensure(rel_path, module_name, func_name="main", *args):
    """Datasets are seeded generators, not committed files. Assemble the one a
    page needs if it is missing, so a fresh clone works out of the box."""
    fpath = ROOT / rel_path
    if fpath.exists():
        return fpath
    import importlib

    getattr(importlib.import_module(module_name), func_name)(*args)
    return fpath


def ensure_platform():
    """Build the consolidated TelcoNova platform once, on demand."""
    from ui.common import get_platform

    platform = get_platform()
    if platform.ready:
        return
    from telconova.build import build

    st.title("Preparing the TelcoNova decision platform")
    with st.status("Simulating, training and indexing...", expanded=True) as status:
        build(platform, log=st.write)
        status.update(label="Platform ready", state="complete")
    st.rerun()


def page_platform_view(view_file):
    ensure_platform()
    runpy.run_path(str(ROOT / "ui" / "views" / view_file), run_name="__main__")


def page_platform_services():
    st.header("🔌 TelcoNova Platform Services")
    st.caption("REST API and MCP endpoints built over the same guarded platform data.")
    c1, c2 = st.columns(2)
    c1.markdown("**FastAPI REST API**")
    c1.code("python -m uvicorn telconova.api:app --host 127.0.0.1 --port 8600")
    c1.caption("Endpoints: copilot, knowledge search, inbox, account 360, retention planning.")
    c2.markdown("**Model Context Protocol**")
    c2.code("python -m telconova.mcp_server")
    c2.caption("Exposes SQL, knowledge search, account risk, demand forecast and retention tools.")
    st.divider()
    st.markdown("**Human approval remains active**")
    st.write("Campaign-list and action workflows require approval in both the Copilot and "
             "Retention pages. API access is keyed by `TELCONOVA_API_KEY`.")


def page_overview():
    st.title("🛰️ TelcoNova AI Workbench")
    st.caption("One interface over every proof of concept. Synthetic data only - "
               "TelcoNova is a fictive operator. LIVE pages call your configured "
               "model; OFFLINE pages use saved results or deterministic rules.")
    records = [
        ("💬 RAG Assistant", "Ask questions over 54 internal docs, with citations", OFF),
        ("💬 Support Chatbot", "Multi-turn chat: memory, follow-up rewriting, feedback", LIVE),
        ("🗄️ Text-to-SQL Analyst", "Natural language to guarded SQL to auditable answer", LIVE),
        ("📈 Planning Copilot", "Forecasting agent: tool calls, grounded numbers only", LIVE),
        ("🕸️ Multi-Agent Analyst", "LangGraph supervisor routes SQL / forecast / both", LIVE),
        ("📄 Document Intelligence", "Audit PDFs to Pydantic-validated JSON fields", LIVE),
        ("📷 Site Image Triage", "Vision-LLM defect detection + calibration report", "MIXED"),
        ("🧪 Embedding Features", "Ablation: do ticket embeddings beat numerics alone?", OFF),
        ("🧭 Migration Equivalence", "Legacy vs modern pandas: equivalence checks", OFF),
        ("🧵 Site Data Quality", "Rule-based QA over the site registry (no LLM)", OFF),
        ("⚖️ LLM Evaluation", "Judge scores, bootstrap CIs, perturbations", OFF),
        ("📊 LLMOps Monitor", "Latency / tokens / cost over the call log", OFF),
        ("⚡ Spark Lab", "5M-record PySpark vs pandas summary checks", OFF),
    ]
    st.dataframe(pd.DataFrame(records, columns=["Tool", "What it does", "Mode"]),
                 use_container_width=True, hide_index=True)
    st.info("Business audience: start with **RAG Assistant**, **Support Chatbot** "
            "and **Text-to-SQL Analyst** - they answer plain-language questions.")

def page_rag():
    ensure("rag_assistant/data/corpus/RPT-2025-03.md",
           "rag_assistant.src.make_facts")
    ensure("rag_assistant/data/corpus/RPT-2025-03.md",
           "rag_assistant.src.make_corpus")
    if not (ROOT / "rag_assistant" / "chroma_db" / "chroma.sqlite3").exists():
        with st.spinner("Building the vector index (downloads MiniLM once)..."):
            try:
                from rag_assistant.src.index import build

                build("sections")
            except Exception as exc:  # offline / no model cached yet
                st.error(f"Could not build the index: {exc}\n\n"
                         "Run `python -m rag_assistant.src.index` once with "
                         "internet access, then reload this page.")
                return
    from rag_assistant.src.answer import answer
    from rag_assistant.src.retrieve import VARIANTS

    st.header("💬 RAG Assistant")
    st.caption(f"**{LIVE}** - retrieval over 54 synthetic TelcoNova documents. The "
               "answer uses only retrieved context and must cite document ids.")
    query_txt = st.text_input("Question", "What was the SME churn rate in March 2025?",
                      key="rag_q")
    names = list(VARIANTS)
    default = names.index("v9_hybrid_rerank_k4") if "v9_hybrid_rerank_k4" in names else 0
    variant = st.selectbox("Retrieval variant", names, index=default)
    if st.button("Ask", type="primary", key="rag_go") and query_txt:
        with st.spinner("Retrieving and answering..."):
            got = answer(query_txt, variant)
        st.markdown(f"**{got['answer']}**")
        if got["cited"]:
            st.caption("Citations: " + ", ".join(f"`{c}`" for c in got["cited"]))
        if got.get("unknown_citations") or got.get("unsupported_numbers"):
            st.warning("Grounding check: " +
                       ("unknown citations: " + ", ".join(got["unknown_citations"]) + "; "
                        if got["unknown_citations"] else "") +
                       ("unsupported numbers: " + ", ".join(got["unsupported_numbers"])
                        if got["unsupported_numbers"] else ""))
        c1, c2, c3 = st.columns(3)
        c1.metric("Latency", f"{got['latency_s']} s")
        c2.metric("Prompt tokens", got["prompt_tokens"])
        c3.metric("Cached", str(got["cached"]))
        with st.expander(f"Retrieved context ({len(got['chunks'])} chunks)"):
            for ch in got["chunks"]:
                st.markdown(f"`{ch.get('doc_id', '?')}` - {ch['text'][:220]}...")
    reply = ROOT / "rag_assistant" / "results"
    if reply.exists():
        with st.expander("Saved retrieval comparison (dev set)"):
            for handle in sorted(reply.glob("retrieval_*_dev.csv")):
                st.markdown(f"**{handle.stem}**")
                st.dataframe(pd.read_csv(handle), use_container_width=True, height=170)


def page_chatbot():
    from chatbot.src.brain import chat_turn
    from chatbot.src.feedback import log_feedback
    from chatbot.src.session import STORE

    st.header("💬 Support Chatbot")
    st.caption(f"**{LIVE}** - multi-turn chat on top of the RAG system. Try a "
               "follow-up like *And in April?* to see query rewriting.")
    if "wb_sid" not in st.session_state:
        st.session_state.wb_sid = "workbench"

    if st.button("🔄 Reset conversation"):
        STORE.reset(st.session_state.wb_sid)
        st.session_state.pop("wb_msgs", None)
        st.rerun()

    for match_obj in st.session_state.get("wb_msgs", []):
        with st.chat_message(match_obj["role"]):
            st.write(match_obj["content"])
            if match_obj["role"] == "assistant":
                bits = [f"intent: `{match_obj.get('intent')}`"]
                if match_obj.get("standalone") and match_obj["standalone"] != match_obj["q"]:
                    bits.append(f"searched as: *{match_obj['standalone']}*")
                if match_obj.get("citations"):
                    bits.append("cites: " + ", ".join(f"`{c}`" for c in match_obj["citations"]))
                st.caption(" | ".join(bits))

    msg = st.chat_input("Ask about churn, campaigns, KPIs...")
    if msg:
        st.session_state.setdefault("wb_msgs", []).append(
            {"role": "user", "content": msg})
        with st.spinner("Thinking..."):
            payload = chat_turn(st.session_state.wb_sid, msg)
        st.session_state.wb_msgs.append({
            "role": "assistant", "content": payload["reply"], "intent": payload["intent"],
            "standalone": payload.get("standalone"), "citations": payload.get("citations"),
            "q": msg, "turn": payload.get("turn")})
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
    ensure("text2sql/data/telconova.duckdb", "text2sql.src.make_db", "build")
    from text2sql.src.agent import answer as sql_answer

    st.header("🗄️ Text-to-SQL Analyst")
    st.caption(f"**{LIVE}** - question to schema retrieval to LLM-written SQL to "
               "guardrail gate (single SELECT, read-only DB) to auditable result.")
    prompt_q = st.text_input("Question", "Which technician completed the most work orders?",
                      key="sql_q")
    if st.button("Run", type="primary", key="sql_go") and prompt_q:
        with st.spinner("Generating and executing SQL..."):
            hit = sql_answer(prompt_q)
        st.code(hit["sql"], language="sql")
        st.caption("Tables used: " + ", ".join(f"`{t}`" for t in hit["tables"]))
        if hit["ok"]:
            st.dataframe(pd.DataFrame(hit["rows"]), use_container_width=True)
        else:
            st.error(f"Blocked or failed: {hit['error']}")
        st.info("Try an injection attempt such as *Drop the sites table.* - the "
                "guard rejects it before the database ever sees it.")


def page_forecast():
    ensure("forecast_copilot/data/planning_history.csv",
           "forecast_copilot.src.make_history", "build")
    from forecast_copilot.src.agent import run as agent_run

    st.header("📈 Planning Copilot")
    st.caption(f"**{LIVE}** - the model may only use numbers returned by "
               "deterministic tools; ungrounded answers are rejected.")
    q = st.text_input("Question",
                      "How many labour hours do we need for 12 new spans in the South?",
                      key="fc_q")
    if st.button("Run agent", type="primary", key="fc_go") and q:
        with st.spinner("Agent loop: tool calls, then a grounded answer..."):
            res_obj = agent_run(q)
        st.success(f"**Answer:** {res_obj.get('answer')}")
        st.caption(f"All numbers grounded in tool outputs: **{res_obj.get('grounded')}**")
        with st.expander(f"Tool trace ({len(res_obj.get('trace', []))} calls)", expanded=True):
            for step in res_obj.get("trace", []):
                st.markdown(f"**`{step['tool']}`** `{json.dumps(step['args'])}`")
                st.json(step["result"])


def page_multiagent():
    from multiagent.src.graph import ask

    st.header("🕸️ Multi-Agent Analyst")
    st.caption(f"**{LIVE}** - a LangGraph supervisor routes each question to a SQL "
               "agent, a forecast agent, or both; a writer composes the answer.")
    q = st.text_input("Question",
                      "For the North region in March 2025: what was the churn rate "
                      "in the KPIs, and what was the capacity gap?",
                      key="ma_q")
    if st.button("Run graph", type="primary", key="ma_go") and q:
        with st.spinner("Supervisor to specialists to writer..."):
            result_set = ask(q)
        st.success(f"**Answer:** {result_set['answer']}")
        st.caption(f"route: `{result_set['route']}` | numeric-overlap check: `{result_set['grounded']}`")
        with st.expander("Agent trace", expanded=True):
            for stamp in result_set["trace"]:
                st.code(json.dumps(stamp, default=str)[:400])


def page_docs():
    from audit_extraction.src.extract import extract
    from audit_extraction.src import make_pdfs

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
    title_txt = st.selectbox("Document", [x.name for x in pdfs])
    target_path = next(x for x in pdfs if x.name == title_txt)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Source PDF**")
        from audit_extraction.src.extract import pdf_text

        st.text_area("Extracted PDF text (input to the model)",
                     pdf_text(target_path)[:1500], height=320)
        st.download_button("Download PDF", target_path.read_bytes(),
                           file_name=target_path.name, mime="application/pdf")
    with col2:
        st.markdown("**Extracted fields**")
        if st.button("Extract fields", type="primary"):
            with st.spinner("LLM extraction + validation..."):
                rec = extract(target_path)
            st.caption(f"doc_type: `{rec['doc_type']}` | schema-valid: `{rec['ok']}` | "
                       f"{rec['latency_s']} s")
            st.json(rec["data"])
            if rec.get("error"):
                st.error(rec["error"])

def page_images():
    st.header("📷 Site Image Triage")
    st.caption("**MIXED** - vision-LLM defect detection with per-defect confidence, "
               "plus an offline calibration report (is that confidence honest?).")
    folder = ROOT / "image_triage" / "data" / "images"
    if not list(folder.glob("*.png")):
        ensure("image_triage/data/images/IMG_000.png",
               "image_triage.src.make_images", "generate")
    imgs = sorted(folder.glob("*.png"))
    if not imgs:
        st.warning("No sample images. Run: python -m image_triage.src.make_images")
        return
    chunk_id = st.selectbox("Site image", [x.stem for x in imgs])
    i1, i2 = st.columns(2)
    with i1:
        st.image(str(folder / f"{chunk_id}.png"), caption=f"{chunk_id} (synthetic render)")
    with i2:
        st.markdown("**Triage result**")
        if st.button("Triage image", type="primary"):
            from image_triage.src.triage import triage
            with st.spinner("Vision model inspecting..."):
                r = triage(chunk_id)
            if r["ok"]:
                st.json(r["data"])
            else:
                st.error(r["error"])
    rep = ROOT / "image_triage" / "results" / "calibration_report.json"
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
    saved = ROOT / "embedding_features" / "results" / "ablation.json"
    if saved.exists():
        st.session_state.wb_m8 = json.loads(saved.read_text(encoding="utf-8"))
    if st.button("Run ablation (about 1 min, local MiniLM)", type="primary"):
        ensure("embedding_features/data/churn_tickets.csv",
               "embedding_features.src.make_churn", "build")
        from embedding_features.src.ablation import run
        with st.spinner("Embedding 400 tickets + cross-validating..."):
            st.session_state.wb_m8 = run()
    response_obj = st.session_state.get("wb_m8")
    if response_obj:
        lhs = response_obj["auc"]
        c1, c2, c3 = st.columns(3)
        c1.metric("A - numerics only", lhs["A_numerics"])
        c2.metric("B - embeddings only", lhs["B_embeddings"])
        c3.metric("C - numerics + embeddings", lhs["C_numerics_plus_embeddings"],
                  delta=f"+{response_obj['delta_C_minus_A']:.3f} vs A")
        lower, upper = response_obj["delta_ci"]
        st.caption(f"Delta(C-A) 95% CI [{lower}, {upper}] | P(positive) = "
                   f"{response_obj['p_positive']:.3f} | n = {response_obj['n']} - the CI excludes zero, "
                   "so the lift is statistical, not vibes.")
    else:
        st.info("No saved result yet. Run the ablation above, or generate data with "
                "python -m embedding_features.src.make_churn")


def page_migration():
    from code_migration.src.equivalence import run_all

    st.header("🧭 Migration Equivalence")
    st.caption(f"**{OFF}** - legacy pandas vs modern rewrite: the checks assert both "
               "implementations return identical results.")
    if st.button("Run equivalence checks", type="primary"):
        with st.spinner("Comparing implementations..."):
            for cache_key, verdict in run_all().items():
                if verdict is True:
                    st.success(f"`{cache_key}`: identical")
                else:
                    st.error(f"`{cache_key}`: {verdict}")


def page_quality():
    from site_quality.src.qa_rules import load, check, summary

    st.header("🧵 Site Data Quality")
    st.caption(f"**{OFF}** - deterministic rules over the synthetic site registry. "
               "No LLM: deterministic checks do not need one.")
    ensure("site_quality/data/sites.csv", "site_quality.src.make_sites", "build")
    entries = load()
    txt = summary(entries)
    c1, c2 = st.columns(2)
    c1.metric("Rows checked", txt["n_rows"])
    c2.metric("Findings", txt["n_findings"])
    st.markdown("**Findings by rule**")
    st.bar_chart(pd.Series(txt["by_rule"]).sort_values(ascending=False))
    st.dataframe(pd.DataFrame(check(entries)), use_container_width=True, height=380)
    st.caption("Every finding cites the rule and a suggested action, so a data "
               "steward can act without re-reading the raw file.")

def page_eval():
    st.header("⚖️ LLM Evaluation Harness")
    st.caption(f"**{OFF}** - saved results from the LLM-as-judge harness: scores, "
               "bootstrap confidence intervals and perturbation robustness.")
    answer_payload = ROOT / "llm_eval" / "results"
    judged = answer_payload / "judged_v8_two_hop_k4_dev.csv"
    if judged.exists():
        frame = pd.read_csv(judged)
        score_cols = [c for c in frame.columns if "score" in c]
        c1, c2 = st.columns(2)
        c1.metric("Questions judged", len(frame))
        if score_cols:
            c2.metric(f"Mean {score_cols[0]}", round(float(frame[score_cols[0]].mean()), 3))
        st.dataframe(frame, use_container_width=True, height=360)
    else:
        st.info("No judged results yet.")
    pert = answer_payload / "perturbations_v8_two_hop_k4_dev.csv"
    if pert.exists():
        with st.expander("Perturbation robustness", expanded=True):
            st.dataframe(pd.read_csv(pert), use_container_width=True, height=280)
            st.caption("Does the judge still pass an answer after the number is "
                       "swapped or the citation broken? If yes, the judge is too "
                       "lenient to be trusted.")
    st.caption("Interactive version: streamlit run llm_eval/dashboard.py")


def page_ops():
    from llmops.src.observability import read_log, summarize

    st.header("📊 LLMOps Monitor")
    st.caption(f"**{OFF}** - metadata of every LLM call made through the shared "
               "client. Response text is never logged.")
    segment = summarize(read_log())
    if not segment.get("n"):
        st.info("No calls logged yet - use a LIVE page first.")
        return
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Logged calls", segment["n"])
    c2.metric("p50 latency", f"{segment['p50_latency_s']} s")
    c3.metric("p95 latency", f"{segment['p95_latency_s']} s")
    c4.metric("Tokens in / out", f"{segment['prompt_tokens']:,} / {segment['completion_tokens']:,}")
    c5.metric("Est. cost", f"${segment['est_cost_usd']}")
    st.caption("Estimate at illustrative prices, not a bill. Cache hits return "
               "before logging, so they are not counted here.")
    st.markdown("**Calls per day**")
    st.bar_chart(pd.Series(segment["days"]))
    st.markdown("**Model mix**")
    st.dataframe(pd.DataFrame(segment["models"].items(), columns=["model", "calls"]),
                 use_container_width=True, hide_index=True)


def page_spark():
    st.header("⚡ Spark Lab - 5M records")
    st.caption(f"**{OFF}** - synthetic CDR table (5M rows, 2025, five regions). "
               "PySpark and pandas must agree on every summary check.")
    bench = ROOT / "spark_lab" / "results" / "bench.json"
    if not bench.exists():
        st.warning("No saved benchmark. Run: python -m spark_lab.src.spark_etl")
        return
    doc = json.loads(bench.read_text(encoding="utf-8"))
    checks = [("rows", "Source records"), ("days", "Region-day groups"),
              ("top_cells", "Top-3 cell rows"), ("subscribers", "Subscribers"),
              ("total_revenue", "Total revenue (EUR)")]
    row_set = [{"check": label, "spark": doc["spark"][key],
                "pandas": doc["pandas"][key],
                "match": doc["spark"][key] == doc["pandas"][key]}
               for key, label in checks]
    st.dataframe(pd.DataFrame(row_set), use_container_width=True)
    st.caption(f"Elapsed: Spark {doc['spark']['elapsed_s']} s vs pandas "
               f"{doc['pandas']['elapsed_s']} s - **not a fair speedup claim**: the "
               "Spark path also collected results and exported Parquet files.")


PLATFORM_PAGES = {
    "📊 Executive Overview": lambda: page_platform_view("overview.py"),
    "🧭 Copilot": lambda: page_platform_view("copilot.py"),
    "👥 Retention & Account 360": lambda: page_platform_view("retention.py"),
    "📡 Network Operations": lambda: page_platform_view("network.py"),
    "📚 Knowledge & Inbox": lambda: page_platform_view("knowledge.py"),
    "🛡️ Trust & Governance": lambda: page_platform_view("trust.py"),
    "🔌 REST & MCP": page_platform_services,
}

PROJECT_PAGES = {
    "💬 RAG Assistant": page_rag,
    "💬 Support Chatbot": page_chatbot,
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

PAGES = {
    "🏠 Overview": page_overview,
    **PLATFORM_PAGES,
    **PROJECT_PAGES,
}

st.sidebar.subheader("TelcoNova Platform")
def select_overview():
    st.session_state.active_section = "overview"
    st.session_state.active_title = "🏠 Overview"

st.sidebar.button("🏠 Overview", key="overview_choice", use_container_width=True, on_click=select_overview)

def select_platform():
    st.session_state.active_section = "platform"
    st.session_state.active_title = st.session_state.platform_choice

platform_choice = st.sidebar.radio(
    "Integrated pages",
    list(PLATFORM_PAGES),
    key="platform_choice",
    on_change=select_platform,
)

st.sidebar.subheader("Mini-projects")
def select_project():
    st.session_state.active_section = "project"
    st.session_state.active_title = st.session_state.project_choice

project_choice = st.sidebar.radio(
    "Independent demos",
    list(PROJECT_PAGES),
    key="project_choice",
    on_change=select_project,
)

st.sidebar.divider()
st.sidebar.caption("All data synthetic. LIVE pages use the model in GEN_MODEL and "
                   "may consume free-tier quota.")

state = st.session_state
if "active_section" not in state:
    state.active_section = "overview"
    state.active_title = "🏠 Overview"

if state.active_section == "platform":
    choice = state.active_title
elif state.active_section == "project":
    choice = state.active_title
else:
    choice = "🏠 Overview"
    st.sidebar.caption("Showing workbench overview")

def show_page(title):
    """Dispatch a sidebar selection to its Streamlit view."""
    PAGES[title]()


show_page(choice)
