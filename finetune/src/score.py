"""Shared prompt, fixed split and strict three-line evaluation. No ML imports."""
import json
from pathlib import Path
import random
import sys

SYSTEM = (
    "Summarize a synthetic churn record in exactly three lines. "
    "RISK: <band> (score <score to two decimals>)\nDRIVER: <top adverse factor>\n"
    "ACTION: <action>\nHigh starts at 0.70: retention call + tailored discount. "
    "Medium starts at 0.40: proactive check-in. Low: no action. "
    "Use 'none significant' if no driver stands out."
)


def split(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    if len(rows) != 1500 or len({r["input"] for r in rows}) != len(rows):
        raise ValueError("Expected 1,500 distinct input records")
    random.Random(42).shuffle(rows)
    return rows[:1200], rows[1200:]


def score_one(gold, pred):
    return pred.strip().splitlines() == gold.strip().splitlines()


def evaluate(held_out, predictions):
    gold = {r["input"]: r["output"] for r in held_out}
    if not gold or len(predictions) != len(gold) or {p["input"] for p in predictions} != set(gold):
        raise ValueError("Provide exactly one prediction per held-out input")
    correct = sum(score_one(gold[p["input"]], p["pred"]) for p in predictions)
    return {"n": len(gold), "correct": correct, "exact_match": correct / len(gold)}


if __name__ == "__main__":
    _, test = split(Path(__file__).resolve().parents[1] / "dataset.jsonl")
    predictions = [json.loads(line) for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()]
    print(json.dumps(evaluate(test, predictions), indent=2))
