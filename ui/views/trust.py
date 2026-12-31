import altair as alt
import pandas as pd
import streamlit as st

from telconova.build import build
from ui import answer_quality
from ui.common import AMBER, PLUM, TEAL, get_platform, page_header

platform = get_platform()
report = platform.artifacts["report"]
page_header("Trust center", "How good are the models, what has drifted, and what did the AI do")

churn_tab, uplift_tab, rag_tab, quality_tab, drift_tab, ops_tab = st.tabs(
    ["Churn model", "Uplift", "Retrieval & guardrails", "Answer quality", "Drift", "AI operations"])

with quality_tab:
    answer_quality.render(platform)

with churn_tab:
    test = report["churn"]["test"]
    a, b, c, d = st.columns(4)
    a.metric("ROC AUC (Jul-Sep 2026)", f"{test['roc_auc']:.3f}", border=True)
    b.metric("Lift in top 10%", f"{test['lift_top10']:.1f}x", border=True)
    c.metric("Calibration error", f"{test['ece']:.3f}", border=True)
    d.metric("Test rows", f"{test['n']:,}", border=True)
    st.caption(f"Champion: {report['churn']['champion']}, chosen on the calibration quarter, never on test. "
               "Trained on 2024-25, so the 2026 outage and price events are a real distribution shift: "
               "the backtest under-predicts, which is why the scoring model is recalibrated on the latest "
               "labelled quarter (Jul-Sep 2026).")
    calib = pd.DataFrame(report["churn"]["calibration"])
    top = float(calib[["predicted", "observed"]].max().max()) * 1.1
    diagonal = alt.Chart(pd.DataFrame({"x": [0, top], "y": [0, top]})).mark_line(strokeDash=[4, 4], color="grey")\
        .encode(x="x:Q", y="y:Q")
    points = alt.Chart(calib).mark_line(point=True, color=TEAL).encode(
        x=alt.X("predicted:Q", title="Predicted risk"), y=alt.Y("observed:Q", title="Observed churn"))
    left, right = st.columns(2)
    left.altair_chart((diagonal + points).properties(height=260, title="Calibration"), width="stretch")
    with right:
        st.markdown("**Model comparison on test**")
        st.dataframe(pd.DataFrame({k: v["test"] for k, v in report["churn"]["comparison"].items()}).T.round(3),
                     width="stretch")
        text = report["churn"]["text_ablation"]
        if text:
            lo, hi = text["delta_ci"]
            verdict = "adds signal" if lo > 0 else "no significant gain"
            st.markdown(f"**Ticket-text embeddings:** AUC {text['auc_structured']:.3f} to "
                        f"{text['auc_with_text']:.3f}, 95% CI of the difference [{lo:+.3f}, {hi:+.3f}]: {verdict}.")

with uplift_tab:
    lift = report["uplift"]
    st.markdown(f"Randomised campaigns, {lift['n']:,} assignments. Area between the Qini curve and random "
                f"targeting, averaged over {lift['repeats']} random splits (higher is better):")
    a, b, c = st.columns(3)
    a.metric("Uplift model", f"{lift['auuc']['uplift model']:.1f}", f"± {lift['auuc_std']['uplift model']:.1f}",
             delta_color="off", delta_arrow="off", border=True)
    b.metric("Targeting highest risk", f"{lift['auuc']['highest churn risk']:.1f}",
             f"± {lift['auuc_std']['highest churn risk']:.1f}", delta_color="off", delta_arrow="off", border=True)
    c.metric("Splits won by uplift", f"{lift['wins']} of {lift['repeats']}", border=True)
    qini = pd.DataFrame([{"fraction": float(f), "gain": g, "policy": p}
                         for p, curve in lift["qini"].items() for f, g in curve.items()])
    st.altair_chart(alt.Chart(qini).mark_line().encode(
        x=alt.X("fraction:Q", title="Share of accounts targeted"), y=alt.Y("gain:Q", title="Extra accounts retained"),
        color=alt.Color("policy:N", scale=alt.Scale(range=[PLUM, TEAL]), legend=alt.Legend(orient="top", title=None))
    ).properties(height=280), width="stretch")
    st.caption("Average effect per offer (churn points avoided): "
               + " · ".join(f"{k} {100 * v:+.1f}" for k, v in lift["average_effect"].items())
               + ". Offers without a clear positive average effect are never recommended. The synthetic "
                 "world contains persuadable and lost-cause accounts by design.")

with rag_tab:
    retrieval = pd.DataFrame(report["retrieval"]["variants"]).T
    st.markdown(f"**Retrieval on {report['retrieval']['questions']} questions**")
    st.dataframe(retrieval.style.format("{:.2f}").highlight_max(color="#D7EFEA"), width="stretch")
    a, b, c = st.columns(3)
    a.metric("Out-of-scope questions refused", report["abstention"]["unanswerable_rejected"], border=True)
    b.metric("Valid questions kept", report["abstention"]["answerable_kept"], border=True)
    c.metric("SQL attacks blocked", f"{report['sql_guard']['blocked']}/{report['sql_guard']['attacks']}", border=True)
    st.caption("Small, hand-written sets. They catch regressions; they are not a benchmark.")

with drift_tab:
    drift = pd.DataFrame(report["drift"])
    st.markdown("Population stability index: December 2026 versus 2025. Above 0.25 means retrain or investigate.")
    st.altair_chart(alt.Chart(drift).mark_bar().encode(
        x=alt.X("psi:Q", title="PSI"), y=alt.Y("feature:N", sort="-x", title=None),
        color=alt.Color("status:N", scale=alt.Scale(domain=["stable", "moderate", "significant"],
                                                    range=[TEAL, AMBER, PLUM]))).properties(height=420), width="stretch")

with ops_tab:
    spans = pd.DataFrame(platform.tracer.spans())
    if spans.empty:
        st.info("No AI activity recorded yet.")
    else:
        llm = spans[(spans.kind == "llm") & (spans["name"] != "cache_hit")]
        a, b, c, d = st.columns(4)
        a.metric("Model calls", len(llm), border=True)
        b.metric("Median latency", f"{llm.latency_ms.median() / 1000:.1f} s" if len(llm) else "-", border=True)
        c.metric("Failed calls", int((llm.status == "error").sum()), border=True)
        d.metric("Cache hits", int((spans["name"] == "cache_hit").sum()), border=True)
        summary = spans.groupby(["kind", "name"]).agg(calls=("ts", "size"), p50_ms=("latency_ms", "median"),
                                                      p95_ms=("latency_ms", lambda s: s.quantile(0.95)),
                                                      errors=("status", lambda s: (s == "error").sum()))
        st.dataframe(summary.round(1).reset_index(), hide_index=True, width="stretch")
        spans["time"] = pd.to_datetime(spans.ts, unit="s")
        st.dataframe(spans[["time", "trace_id", "kind", "name", "model", "latency_ms", "status"]].head(100),
                     hide_index=True, width="stretch")
        st.caption("Metadata only: prompts and answers are not logged.")

with st.sidebar:
    if st.button("Rebuild models", icon=":material/refresh:", width="stretch",
                 help="Re-simulate, retrain and re-evaluate (several minutes)."):
        with st.status("Rebuilding...", expanded=True) as status:
            build(platform, force=True, log=st.write)
            status.update(label="Rebuilt", state="complete")
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()
