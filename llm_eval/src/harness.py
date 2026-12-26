"""Part of the Applied AI Portfolio (llm eval / harness).

Evaluation harness: run the judge over RAG assistant answer sets, incrementally.

Answers are read from RAG assistant result CSVs (already generated); the retrieved
context is rebuilt locally with the same retriever variant, so re-running
costs nothing unless new judge calls are needed. Per-item verdicts are
stored in results/judged_{variant}_{split}.jsonl and skipped on re-runs.

All data in this workspace is fictitious TelcoNova data."""
# Applied AI Portfolio | llm_eval | harness (synthetic TelcoNova data)
import json
import pathlib
import sys
import pandas as pd
from rag_assistant.src.retrieve import search
from rag_assistant.src.answer import build_context
from llm_eval.src.judge import judge, gold_text

ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS = ROOT / "llm_eval" / "results"
RESULTS.mkdir(exist_ok=True)


def load_golden(split):
    questions = [json.loads(l) for l in (ROOT / "rag_assistant" / "data" / "golden_qa.jsonl")
          .read_text(encoding="utf-8").splitlines()]
    return [q for q in questions if q["split"] == split]


def load_answers(variant, split):
    fpath = ROOT / "rag_assistant" / "results" / f"answers_{variant}_{split}.csv"
    return {r["id"]: r for _, r in pd.read_csv(fpath).iterrows()}


def judged_path(variant, split):
    return RESULTS / f"judged_{variant}_{split}.jsonl"


def judge_variant(variant, split, model=None):
    answers = load_answers(variant, split)
    target_path = judged_path(variant, split)
    done = {}
    if target_path.exists():
        done = {r["id"]: r for r in map(json.loads, target_path.read_text(encoding="utf-8").splitlines())}
    records = []
    for ask in load_golden(split):
        if ask["id"] in done:
            records.append(done[ask["id"]])
            continue
        lhs = answers.get(ask["id"])
        if lhs is None:
            continue
        context = build_context(search(ask["question"], variant))
        val = judge(ask["question"], context, gold_text(ask), lhs["answer"], model=model)
        entry = dict(id=ask["id"], type=ask["type"], rule_correct=bool(lhs["correct"]), **val,
                   answer=lhs["answer"])
        with target_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        records.append(entry)
        print(f"{ask['id']} [{ask['type']}] correct={val['correct']} faithful={val['faithful']} "
              f"cited={val['cited']} cached={val['cached']}")
    return pd.DataFrame(records)


def summarize(df):
    txt = dict(n=len(df), correct=df.correct.mean(), faithful=df.faithful.mean(),
             cited=df.cited.mean(),
             judge_parse_failures=int((df.correct == -1).sum()))
    by_type = df[df.correct != -1].groupby("type")[["correct", "faithful", "cited"]].mean().round(3)
    return txt, by_type


if __name__ == "__main__":
    variant, split = sys.argv[1], sys.argv[2]  # e.g. v8_two_hop_k4 dev
    df = judge_variant(variant, split)
    s, by_type = summarize(df)
    print("\nSummary:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
    print(by_type)
    df.to_csv(RESULTS / f"judged_{variant}_{split}.csv", index=False)
