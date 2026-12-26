"""Part of the Applied AI Portfolio (chatbot / eval).

Chatbot evaluation: routing accuracy, rewrite accuracy, end-to-end answers.

Run from repo root:
    python -m chatbot.src.eval

Metrics
- routing: intent from router == golden intent (LLM calls, cached).
- rewrite: for kb follow-up turns, the standalone question must contain the
  golden entities (rule-based, case-insensitive; no extra API).
- percentage_present: format check only, NOT answer correctness.

All data in this workspace is fictitious TelcoNova data."""
# --- chatbot / eval ---------------------------------------------
import csv
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chatbot.src.brain import chat_turn  # noqa: E402
from chatbot.src.session import STORE  # noqa: E402

import json

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"
RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"

PERCENTAGE_TURNS = {("conv01", 1), ("conv05", 1)}


def check_entities(text, entities):
    stamp = text.lower()
    return all(e.lower() in stamp for e in entities)


def main():
    convs = json.loads((DATA / "golden_conversations.json").read_text(encoding="utf-8"))
    records, route_ok, rw_total, rw_ok, ans_total, ans_ok = [], 0, 0, 0, 0, 0

    for conv in convs:
        sid = f"eval-{conv['id']}"
        STORE.reset(sid)
        for idx, turn in enumerate(conv["turns"]):
            got = chat_turn(sid, turn["q"])
            got_intent = got["intent"] == turn["intent"]
            route_ok += got_intent
            ent_ok = None
            if turn["intent"] == "kb" and idx > 0:
                rw_total += 1
                ent_ok = check_entities(got["standalone"], turn.get("entities", []))
                rw_ok += ent_ok
            fact_ok = None
            if (conv["id"], idx) in PERCENTAGE_TURNS:
                ans_total += 1
                fact_ok = "%" in got["reply"]
                ans_ok += fact_ok
            records.append(dict(conv=conv["id"], turn=idx, q=turn["q"], intent=turn["intent"],
                             got=got["intent"], intent_ok=got_intent,
                             standalone=got["standalone"], entities_ok=ent_ok,
                             percentage_present=fact_ok, reply=got["reply"][:120]))
            print(f"[{conv['id']} t{idx}] intent {turn['intent']}->{got['intent']} "
                  f"{'OK' if got_intent else 'MISS'}"
                  + (f" | rewrite entities {'OK' if ent_ok else 'MISS'}" if ent_ok is not None else "")
                  + (f" | percent sign {'OK' if fact_ok else 'MISS'}" if fact_ok is not None else ""))

    cnt = len(records)
    summary = dict(routing=f"{route_ok}/{cnt} = {route_ok/cnt:.2f}",
                   rewrite=f"{rw_ok}/{rw_total} = {rw_ok/max(rw_total,1):.2f}",
                   percentage_present=f"{ans_ok}/{ans_total} = {ans_ok/max(ans_total,1):.2f}")
    print("\nSUMMARY", summary)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "eval_turns.csv").open("w", newline="", encoding="utf-8") as handle:
        width_v = csv.DictWriter(handle, fieldnames=list(records[0]))
        width_v.writeheader()
        width_v.writerows(records)
    (RESULTS / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"saved -> {RESULTS/'eval_turns.csv'}")


if __name__ == "__main__":
    main()
