"""Trust center tab: LLM evaluation results and blind human labelling."""
import pandas as pd
import streamlit as st

from telconova.evals.llm_eval import agreement, build_models, load_json, run, save_label
from telconova.llm import LLMError


def render(platform):
    var = platform.settings.var_dir
    report = load_json(var / "llm_eval.json")
    if platform.gateway.available and st.button("Run model evaluation", icon=":material/play_arrow:",
                                                help="Makes about 60 model calls."):
        with st.status("Evaluating...", expanded=True) as status:
            try:
                report = run(platform, *build_models(platform), log=st.write)
                status.update(label="Done", state="complete")
            except LLMError as exc:
                status.update(label=str(exc), state="error")
    if not report:
        st.info("Not measured yet. Configure a model, then use the button above or run "
                "`python -m telconova.evals.llm_eval`.", icon=":material/info:")
        return

    answers = report["answers"]
    st.caption(f"Generator: {report['generator']} · judge: {report['judge']}")
    if not report["independent_judge"]:
        st.warning("The judge is the same model as the generator, which flatters the score. Set JUDGE_MODEL.",
                   icon=":material/warning:")
    a, b, c, d = st.columns(4)
    pct = lambda v: "-" if v is None else f"{v:.0%}"  # noqa: E731
    a.metric("Answer accuracy (judge)", pct(answers["accuracy"]), f"{answers['questions']} questions",
             delta_color="off", delta_arrow="off", border=True)
    b.metric("Planted errors caught", f"{answers['planted_caught']}/{answers['planted']}", border=True,
             help="Deliberately wrong answers the judge rejected. A low number means the judge is too lenient.")
    c.metric("Text-to-SQL accuracy", f"{report['sql']['correct']}/{report['sql']['total']}", border=True)
    d.metric("Right tool chosen", f"{report['tools']['correct']}/{report['tools']['total']}", border=True)
    if answers["errors"]:
        st.caption(f"{answers['errors']} model calls failed and were left out of the scores.")

    st.subheader("Judge versus you")
    labels = load_json(var / "human_labels.json")
    items = sorted(answers["items"], key=lambda i: i["id"])  # hash order hides which answers are planted
    todo = [i for i in items if i["id"] not in labels]
    result = agreement(items, labels)
    x, y, z = st.columns(3)
    x.metric("Labelled by you", f"{result['n']} of {len(items)}", border=True)
    y.metric("Raw agreement", pct(result["raw_agreement"]), border=True)
    z.metric("Cohen's kappa", "-" if result["kappa"] is None else f"{result['kappa']:.2f}", border=True,
             help="Needs at least one answer you marked correct and one you marked incorrect.")
    if result["ci"]:
        st.caption(f"95% bootstrap interval {result['ci'][0]:.2f} to {result['ci'][1]:.2f}. The set includes "
                   "planted errors, which are easier to judge than natural ones.")
    if todo:
        item = todo[0]
        with st.container(border=True):
            st.markdown(f"**Question:** {item['question']}")
            st.markdown(f"**Reference:** {item['reference']}")
            st.markdown("**Answer to grade:**")
            st.write(item["answer"])
            yes, no = st.columns(2)
            if yes.button("Correct", key="label_yes", width="stretch"):
                save_label(var, item["id"], True)
                st.rerun()
            if no.button("Incorrect", key="label_no", width="stretch"):
                save_label(var, item["id"], False)
                st.rerun()
    else:
        judged = [{"yours": labels[i["id"]], "judge": i["judge_correct"], "kind": i["kind"],
                   "question": i["question"], "judge reason": i["reason"]} for i in items]
        st.dataframe(pd.DataFrame(judged), hide_index=True, width="stretch")
