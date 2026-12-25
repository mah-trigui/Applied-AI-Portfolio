"""Chatbot evaluation: routing accuracy, rewrite accuracy, end-to-end answers.

Run from repo root:
    python -m m10_chatbot.src.eval

Metrics
- routing: intent from router == golden intent (LLM calls, cached).
- rewrite: for kb follow-up turns, the standalone question must contain the
  golden entities (rule-based, case-insensitive; no extra API).
- percentage_present: format check only, NOT answer correctness.
"""
import csv, pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from m10_chatbot.src.brain import chat_turn  # noqa: E402
from m10_chatbot.src.session import STORE  # noqa: E402

import json

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"
RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"

PERCENTAGE_TURNS = {("conv01", 1), ("conv05", 1)}


def check_entities(text, entities):
    t = text.lower()
    return all(e.lower() in t for e in entities)


def main():
    convs = json.loads((DATA / "golden_conversations.json").read_text(encoding="utf-8"))
    rows, route_ok, rw_total, rw_ok, ans_total, ans_ok = [], 0, 0, 0, 0, 0

    for conv in convs:
        sid = f"eval-{conv['id']}"
        STORE.reset(sid)
        for i, turn in enumerate(conv["turns"]):
            r = chat_turn(sid, turn["q"])
            got_intent = r["intent"] == turn["intent"]
            route_ok += got_intent
            ent_ok = None
            if turn["intent"] == "kb" and i > 0:
                rw_total += 1
                ent_ok = check_entities(r["standalone"], turn.get("entities", []))
                rw_ok += ent_ok
            fact_ok = None
            if (conv["id"], i) in PERCENTAGE_TURNS:
                ans_total += 1
                fact_ok = "%" in r["reply"]
                ans_ok += fact_ok
            rows.append(dict(conv=conv["id"], turn=i, q=turn["q"], intent=turn["intent"],
                             got=r["intent"], intent_ok=got_intent,
                             standalone=r["standalone"], entities_ok=ent_ok,
                             percentage_present=fact_ok, reply=r["reply"][:120]))
            print(f"[{conv['id']} t{i}] intent {turn['intent']}->{r['intent']} "
                  f"{'OK' if got_intent else 'MISS'}"
                  + (f" | rewrite entities {'OK' if ent_ok else 'MISS'}" if ent_ok is not None else "")
                  + (f" | percent sign {'OK' if fact_ok else 'MISS'}" if fact_ok is not None else ""))

    n = len(rows)
    summary = dict(routing=f"{route_ok}/{n} = {route_ok/n:.2f}",
                   rewrite=f"{rw_ok}/{rw_total} = {rw_ok/max(rw_total,1):.2f}",
                   percentage_present=f"{ans_ok}/{ans_total} = {ans_ok/max(ans_total,1):.2f}")
    print("\nSUMMARY", summary)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "eval_turns.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (RESULTS / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"saved -> {RESULTS/'eval_turns.csv'}")


if __name__ == "__main__":
    main()
