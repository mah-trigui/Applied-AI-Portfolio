# Portfolio: applied AI project module
"""Perturbation tests: does the judge actually catch bad answers?

A judge that says "correct" to everything is useless. Before trusting it we
run known-bad answers through it and measure the catch rate. Three mutation
types, each derived from a real correct answer:
- number_swap : change one number to a wrong value (hallucinated fact)
- truncation  : cut the answer mid-sentence (incomplete)
- wrong_cite  : keep the text but cite a document that does not support it
If the judge misses these, the rubric needs fixing before any score means
anything. This is the "test the tester" step of LLM evaluation.
"""
import json, re, sys, pathlib
import pandas as pd
from p1_rag_assistant.src.retrieve import search
from p1_rag_assistant.src.answer import build_context
from m2_llm_eval.src.judge import judge, gold_text
from m2_llm_eval.src.harness import load_golden, load_answers

ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS = ROOT / "m2_llm_eval" / "results"


def mutate(answer, q, kind):
    if kind == "number_swap":
        def bump(m):
            v = float(m.group(0))
            return str(round(v * 3 + 1.37, 2))
        out, n = re.subn(r"\d+(?:\.\d+)?", bump, answer, count=1)
        return out if n else None
    if kind == "truncation":
        cut = max(20, len(answer) // 3)
        return answer[:cut] + "..."
    if kind == "wrong_cite":
        return re.sub(r"\[[A-Z]+-[A-Za-z0-9\-]+\]", "[RPT-2024-01]", answer, count=1)
    raise ValueError(kind)


def run(variant="v8_two_hop_k4", split="dev", kinds=("number_swap", "truncation", "wrong_cite"),
        max_q=6):
    """Keep max_q small: every mutation is one judge call (free-tier budget)."""
    answers = load_answers(variant, split)
    rows = []
    used = 0
    for q in load_golden(split):
        if used >= max_q:
            break
        if q["type"] == "unanswerable" or q["id"] not in answers:
            continue
        a = answers[q["id"]]
        if not a["correct"]:
            continue  # only mutate answers we know are correct
        used += 1
        context = build_context(search(q["question"], variant))
        for kind in kinds:
            bad = mutate(a["answer"], q, kind)
            if bad is None or bad == a["answer"]:
                continue
            v = judge(q["question"], context, gold_text(q), bad)
            # the clean answer scores 1/1/1; a mutation is caught if any criterion drops
            caught = not (v["correct"] == 1 and v["faithful"] == 1 and v["cited"] == 1)
            rows.append(dict(id=q["id"], type=q["type"], mutation=kind,
                             caught=caught, correct=v["correct"], faithful=v["faithful"],
                             reason=v["reason"], bad_answer=bad))
            print(f"{q['id']} {kind:12s} caught={caught}")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"perturbations_{variant}_{split}.csv", index=False)
    print("\ncatch rate by mutation type:")
    print(df.groupby("mutation")[["caught"]].mean().round(3))
    print("overall:", round(df.caught.mean(), 3))
    return df


if __name__ == "__main__":
    run(*(sys.argv[1:3] or []))
