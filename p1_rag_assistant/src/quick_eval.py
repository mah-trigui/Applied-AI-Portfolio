# Portfolio: applied AI project module
import json, re, sys, pathlib
import pandas as pd
from p1_rag_assistant.src.retrieve import search, VARIANTS
from p1_rag_assistant.src.answer import answer, REFUSAL

P1 = pathlib.Path(__file__).resolve().parents[1]


def load_golden(split):
    qs = [json.loads(l) for l in (P1 / "data" / "golden_qa.jsonl").read_text(encoding="utf-8").splitlines()]
    return [q for q in qs if q["split"] == split]


def retrieval_metrics(variant, split):
    rows = []
    for q in load_golden(split):
        if q["type"] == "unanswerable":
            continue
        ids = [c["doc_id"] for c in search(q["question"], variant)]
        gold = set(q["source_doc_ids"])
        ranks = [ids.index(g) + 1 for g in gold if g in ids]
        rows.append(dict(id=q["id"], type=q["type"], hit_any=bool(ranks),
                         recall_all=len(ranks) == len(gold), rr=1 / min(ranks) if ranks else 0.0))
    return pd.DataFrame(rows)


def numbers_in(text):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))]


def answer_correct(q, a):
    text = a["answer"]
    if q["type"] == "unanswerable":
        return REFUSAL.lower() in text.lower()
    if "expected_number" in q:
        e = q["expected_number"]
        return any(abs(n - e) <= max(0.011, 0.005 * abs(e)) for n in numbers_in(text))
    return all(k.lower() in text.lower() for k in q["expected_keywords"])


def answer_metrics(variant, split, model=None):
    rows = []
    for q in load_golden(split):
        a = answer(q["question"], variant, model=model)
        rows.append(dict(id=q["id"], type=q["type"], correct=answer_correct(q, a),
                         cited_gold=bool(set(a["cited"]) & set(q["source_doc_ids"])) if q["source_doc_ids"] else None,
                         latency_s=a["latency_s"], prompt_tokens=a["prompt_tokens"], answer=a["answer"]))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    mode, split = sys.argv[1], sys.argv[2]  # e.g. retrieval dev | answers test <variant>
    out = P1 / "results"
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
