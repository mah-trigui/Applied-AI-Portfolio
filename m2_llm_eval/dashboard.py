# Portfolio: applied AI project module
"""M2 evaluation dashboard: judge scores, calibration, CIs, perturbations.

Run from the repo root:  streamlit run m2_llm_eval/dashboard.py
"""
import json, sys, pathlib
import pandas as pd
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # streamlit puts the script folder, not the repo root, on sys.path
RESULTS = ROOT / "m2_llm_eval" / "results"

st.set_page_config(page_title="LLM Eval Harness", layout="wide")
st.title("LLM Evaluation Harness")
st.caption("LLM-as-judge with human calibration, bootstrap confidence intervals "
           "and perturbation tests. Synthetic TelcoNova corpus.")


def read_jsonl(p):
    return pd.DataFrame([json.loads(l) for l in
                         p.read_text(encoding="utf-8").splitlines()]) if p.exists() else None


tab_scores, tab_calib, tab_perturb, tab_regress = st.tabs(
    ["Judge scores", "Judge calibration", "Perturbation tests", "Regression"])

with tab_scores:
    files = sorted(RESULTS.glob("judged_*.jsonl"))
    if not files:
        st.info("No judged runs yet. Run: `python -m m2_llm_eval.src.harness v8_two_hop_k4 dev`")
    else:
        choice = st.selectbox("Run", [f.stem.replace("judged_", "") for f in files])
        df = read_jsonl(RESULTS / f"judged_{choice}.jsonl")
        df = df[df.correct != -1]
        c1, c2, c3 = st.columns(3)
        c1.metric("Correct", f"{df.correct.mean():.0%}")
        c2.metric("Faithful", f"{df.faithful.mean():.0%}")
        c3.metric("Cited", f"{df.cited.mean():.0%}")
        st.dataframe(df.groupby("type")[["correct", "faithful", "cited"]].mean().round(3))
        st.subheader("Per-question verdicts")
        st.dataframe(df[["id", "type", "correct", "faithful", "cited", "reason", "answer"]],
                     use_container_width=True)

with tab_calib:
    st.markdown("Does the LLM judge agree with a human? Cohen's kappa between judge "
                "verdicts and the human labels in `data/labels.csv`.")
    files = sorted(RESULTS.glob("judged_*.jsonl"))
    if files:
        choice = st.selectbox("Run", [f.stem.replace("judged_", "") for f in files], key="cal")
        df = read_jsonl(RESULTS / f"judged_{choice}.jsonl")
        from m2_llm_eval.src.calibrate import agreement
        stats, cm = agreement(df)
        c1, c2 = st.columns(2)
        c1.metric("Cohen's kappa", stats["cohen_kappa"],
                  help=">0.8 almost perfect, 0.6-0.8 substantial (Landis & Koch)")
        c2.metric("Percent agreement", f"{stats['percent_agreement']:.0%}", f"n={stats['n']}")
        st.subheader("Confusion matrix (human x judge)")
        st.dataframe(cm)

with tab_perturb:
    st.markdown("Known-bad answers (mutated from correct ones). A trustworthy judge "
                "must **catch** them. Low catch rate = the judge is too lenient.")
    pfiles = sorted(RESULTS.glob("perturbations_*.csv"))
    if not pfiles:
        st.info("No perturbation run yet. Run: `python -m m2_llm_eval.src.perturb`")
    else:
        df = pd.read_csv(pfiles[-1])
        st.dataframe(df.groupby("mutation")[["caught"]].mean().round(3))
        st.metric("Overall catch rate", f"{df.caught.mean():.0%}")
        st.dataframe(df[["id", "mutation", "caught", "reason", "bad_answer"]],
                     use_container_width=True)

with tab_regress:
    st.markdown("Baseline stored in `results/baseline.json`. New runs must not drop "
                "below baseline minus tolerance; paired bootstrap + McNemar compare variants.")
    bpath = RESULTS / "baseline.json"
    if not bpath.exists():
        st.info("No baseline yet. Run: `python -m m2_llm_eval.src.regress save v8_two_hop_k4 dev`")
    else:
        st.json(json.loads(bpath.read_text(encoding="utf-8")))
        st.code("python -m m2_llm_eval.src.regress v8_two_hop_k4 dev", language="bash")
