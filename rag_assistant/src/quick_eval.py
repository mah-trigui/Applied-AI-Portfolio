# Portfolio code: rag_assistant/src/quick_eval.py

import json
import pathlib
import re
import sys
import pandas as pd
from rag_assistant.src.retrieve import search, VARIANTS
from rag_assistant.src.answer import answer, REFUSAL

RAG_ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_golden(split):
    questions = [json.loads(l) for l in (RAG_ROOT / "data" / "golden_qa.jsonl").read_text(encoding="utf-8").splitlines()]
    return [q for q in questions if q["split"] == split]


def retrieval_metrics(variant, split):
    records = []
    for ask in load_golden(split):
        if ask["type"] == "unanswerable":
            continue
        ids = [c["doc_id"] for c in search(ask["question"], variant)]
        reference = set(ask["source_doc_ids"])
        ranks = [ids.index(g) + 1 for g in reference if g in ids]
        records.append(dict(id=ask["id"], type=ask["type"], hit_any=bool(ranks),
                         recall_all=len(ranks) == len(reference), rr=1 / min(ranks) if ranks else 0.0))
    return pd.DataFrame(records)


def numbers_in(text):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))]


def answer_correct(q, a):
    body = a["answer"]
    if q["type"] == "unanswerable":
        return REFUSAL.lower() in body.lower()
    if "expected_number" in q:
        e = q["expected_number"]
        return any(abs(n - e) <= max(0.011, 0.005 * abs(e)) for n in numbers_in(body))
    return all(k.lower() in body.lower() for k in q["expected_keywords"])


def answer_metrics(variant, split, model=None):
    entries = []
    for query_txt in load_golden(split):
        lhs = answer(query_txt["question"], variant, model=model)
        entries.append(dict(id=query_txt["id"], type=query_txt["type"], correct=answer_correct(query_txt, lhs),
                         cited_gold=bool(set(lhs["cited"]) & set(query_txt["source_doc_ids"])) if query_txt["source_doc_ids"] else None,
                         latency_s=lhs["latency_s"], prompt_tokens=lhs["prompt_tokens"], answer=lhs["answer"]))
    return pd.DataFrame(entries)


if __name__ == "__main__":
    mode, split = sys.argv[1], sys.argv[2]  # e.g. retrieval dev | answers test <variant>
    out = RAG_ROOT / "results"
    if mode == "retrieval":
        summary = []
        for v in VARIANTS:
            df = retrieval_metrics(v, split)
            summary.append(dict(variant=v, hit_any=df.hit_any.mean(), recall_all=df.recall_all.mean(), mrr=df.rr.mean()))
            df.to_csv(out / f"retrieval_{v}_{split}.csv", index=False)
        s = pd.DataFrame(summary).round(3)
        s.to_csv(out / f"retrieval_summary_{split}.csv", index=False)
        print(s.to_string(index=False))
    else:
        v = sys.argv[3]
        df = answer_metrics(v, split)
        df.to_csv(out / f"answers_{v}_{split}.csv", index=False)
        print(df.groupby("type")[["correct"]].mean().round(2), "\nOverall correct:", round(df.correct.mean(), 3))
