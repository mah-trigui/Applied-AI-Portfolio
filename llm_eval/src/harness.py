# Portfolio: applied AI project module
"""Evaluation harness: run the judge over RAG assistant answer sets, incrementally.

Answers are read from RAG assistant result CSVs (already generated); the retrieved
context is rebuilt locally with the same retriever variant, so re-running
costs nothing unless new judge calls are needed. Per-item verdicts are
stored in results/judged_{variant}_{split}.jsonl and skipped on re-runs.
"""
import json, sys, pathlib
import pandas as pd
from rag_assistant.src.retrieve import search
from rag_assistant.src.answer import build_context
from llm_eval.src.judge import judge, gold_text

ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS = ROOT / "llm_eval" / "results"
RESULTS.mkdir(exist_ok=True)


def load_golden(split):
    qs = [json.loads(l) for l in (ROOT / "rag_assistant" / "data" / "golden_qa.jsonl")
          .read_text(encoding="utf-8").splitlines()]
    return [q for q in qs if q["split"] == split]


def load_answers(variant, split):
    path = ROOT / "rag_assistant" / "results" / f"answers_{variant}_{split}.csv"
    return {r["id"]: r for _, r in pd.read_csv(path).iterrows()}


def judged_path(variant, split):
    return RESULTS / f"judged_{variant}_{split}.jsonl"


def judge_variant(variant, split, model=None):
    answers = load_answers(variant, split)
    path = judged_path(variant, split)
    done = {}
    if path.exists():
        done = {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    rows = []
    for q in load_golden(split):
        if q["id"] in done:
            rows.append(done[q["id"]])
            continue
        a = answers.get(q["id"])
        if a is None:
            continue
        context = build_context(search(q["question"], variant))
        v = judge(q["question"], context, gold_text(q), a["answer"], model=model)
        row = dict(id=q["id"], type=q["type"], rule_correct=bool(a["correct"]), **v,
                   answer=a["answer"])
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        rows.append(row)
        print(f"{q['id']} [{q['type']}] correct={v['correct']} faithful={v['faithful']} "
              f"cited={v['cited']} cached={v['cached']}")
    return pd.DataFrame(rows)


def summarize(df):
    s = dict(n=len(df), correct=df.correct.mean(), faithful=df.faithful.mean(),
             cited=df.cited.mean(),
             judge_parse_failures=int((df.correct == -1).sum()))
    by_type = df[df.correct != -1].groupby("type")[["correct", "faithful", "cited"]].mean().round(3)
    return s, by_type


if __name__ == "__main__":
    variant, split = sys.argv[1], sys.argv[2]  # e.g. v8_two_hop_k4 dev
    df = judge_variant(variant, split)
    s, by_type = summarize(df)
    print("\nSummary:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
    print(by_type)
    df.to_csv(RESULTS / f"judged_{variant}_{split}.csv", index=False)
