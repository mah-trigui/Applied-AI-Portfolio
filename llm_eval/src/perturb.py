"""Part of the Applied AI Portfolio (llm eval / perturb).

Perturbation tests: does the judge actually catch bad answers?

A judge that says "correct" to everything is useless. Before trusting it we
run known-bad answers through it and measure the catch rate. Three mutation
types, each derived from a real correct answer:
- number_swap : change one number to a wrong value (hallucinated fact)
- truncation  : cut the answer mid-sentence (incomplete)
- wrong_cite  : keep the text but cite a document that does not support it
If the judge misses these, the rubric needs fixing before any score means
anything. This is the "test the tester" step of LLM evaluation.

No real subscriber or network records are used."""
# --- llm_eval / perturb -----------------------------------------
import json
import pathlib
import re
import sys
import pandas as pd
from rag_assistant.src.retrieve import search
from rag_assistant.src.answer import build_context
from llm_eval.src.judge import judge, gold_text
from llm_eval.src.harness import load_golden, load_answers

ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS = ROOT / "llm_eval" / "results"


def mutate(answer, q, kind):
    if kind == "number_swap":
        def bump(m):
            val = float(m.group(0))
            return str(round(val * 3 + 1.37, 2))
        payload, cnt = re.subn(r"\d+(?:\.\d+)?", bump, answer, count=1)
        return payload if cnt else None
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
    records = []
    used = 0
    for ask in load_golden(split):
        if used >= max_q:
            break
        if ask["type"] == "unanswerable" or ask["id"] not in answers:
            continue
        lhs = answers[ask["id"]]
        if not lhs["correct"]:
            continue  # only mutate answers we know are correct
        used += 1
        context = build_context(search(ask["question"], variant))
        for kind in kinds:
            bad = mutate(lhs["answer"], ask, kind)
            if bad is None or bad == lhs["answer"]:
                continue
            value_v = judge(ask["question"], context, gold_text(ask), bad)
            # the clean answer scores 1/1/1; a mutation is caught if any criterion drops
            caught = not (value_v["correct"] == 1 and value_v["faithful"] == 1 and value_v["cited"] == 1)
            records.append(dict(id=ask["id"], type=ask["type"], mutation=kind,
                             caught=caught, correct=value_v["correct"], faithful=value_v["faithful"],
                             reason=value_v["reason"], bad_answer=bad))
            print(f"{ask['id']} {kind:12s} caught={caught}")
    frame = pd.DataFrame(records)
    frame.to_csv(RESULTS / f"perturbations_{variant}_{split}.csv", index=False)
    print("\ncatch rate by mutation type:")
    print(frame.groupby("mutation")[["caught"]].mean().round(3))
    print("overall:", round(frame.caught.mean(), 3))
    return frame


if __name__ == "__main__":
    run(*(sys.argv[1:3] or []))
