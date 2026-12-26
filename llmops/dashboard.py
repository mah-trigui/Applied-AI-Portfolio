"""TelcoNova sample-data code for llmops (dashboard).

LLMOps dashboard - Streamlit view over the repo's LLM call log.

Run from repo root:
    streamlit run llmops/dashboard.py

All data in this workspace is fictitious TelcoNova data."""
# --- llmops / dashboard -----------------------------------------
import pathlib
import sys

import pandas as pd
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llmops.src.observability import read_log, summarize  # noqa: E402

st.set_page_config(page_title="LLMOps dashboard (POC)", page_icon="📈", layout="wide")
st.title("📈 LLMOps dashboard (POC)")
st.caption("Observability over every LLM call made by the TelcoNova PoCs "
           "(logged by the shared client: model, latency, tokens). "
           "Costs are rough estimates for free-tier models.")

rows = read_log()
if not rows:
    st.warning("No LLM calls logged yet. Run e.g. `python -m chatbot.src.eval` first.")
    st.stop()

s = summarize(rows)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("LLM calls", s["n"])
c2.metric("Models", len(s["models"]))
c3.metric("p50 latency", f"{s['p50_latency_s']} s")
c4.metric("p95 latency", f"{s['p95_latency_s']} s")
c5.metric("Est. cost", f"${s['est_cost_usd']}")

left, right = st.columns(2)
with left:
    st.subheader("Calls per day")
    st.bar_chart(pd.Series(s["days"]))
with right:
    st.subheader("Model mix")
    st.bar_chart(pd.Series(s["models"]))

st.subheader("Token usage")
t1, t2 = st.columns(2)
t1.metric("Prompt tokens", f"{s['prompt_tokens']:,}")
t2.metric("Completion tokens", f"{s['completion_tokens']:,}")

st.subheader("Recent calls")
df = pd.DataFrame(rows[-50:])[["ts", "model", "latency_s", "prompt_tokens", "completion_tokens", "cached"]]
df["ts"] = pd.to_datetime(df["ts"], unit="s")
st.dataframe(df.sort_values("ts", ascending=False), hide_index=True, use_container_width=True)

st.divider()
st.caption("Successful logged calls only. Cache hits return before logging; "
           "neither cache hit rate nor failure rate can be inferred here.")
