"""Applied AI Portfolio - Finetune / score.

Shared prompt, fixed split and strict three-line evaluation. No ML imports.

Uses only generated TelcoNova sample data."""
# --- finetune / score -------------------------------------------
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
    records = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    if len(records) != 1500 or len({r["input"] for r in records}) != len(records):
        raise ValueError("Expected 1,500 distinct input records")
    random.Random(42).shuffle(records)
    return records[:1200], records[1200:]


def score_one(gold, pred):
    return pred.strip().splitlines() == gold.strip().splitlines()


def evaluate(held_out, predictions):
    reference = {r["input"]: r["output"] for r in held_out}
    if not reference or len(predictions) != len(reference) or {p["input"] for p in predictions} != set(reference):
        raise ValueError("Provide exactly one prediction per held-out input")
    correct = sum(score_one(reference[p["input"]], p["pred"]) for p in predictions)
    return {"n": len(reference), "correct": correct, "exact_match": correct / len(reference)}


if __name__ == "__main__":
    _, test = split(Path(__file__).resolve().parents[1] / "dataset.jsonl")
    predictions = [json.loads(line) for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()]
    print(json.dumps(evaluate(test, predictions), indent=2))
