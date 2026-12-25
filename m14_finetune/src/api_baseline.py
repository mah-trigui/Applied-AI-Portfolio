"""Optional hosted baseline. Explicit opt-in: 300 synthetic prompts may exceed free quota."""
import argparse
import json
from pathlib import Path

from m14_finetune.src.score import SYSTEM, evaluate, split
from shared.llm_client import chat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-300", action="store_true", required=True)
    parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    _, test = split(root / "dataset.jsonl")
    predictions = []
    for row in test:
        result = chat([{"role": "system", "content": SYSTEM},
                       {"role": "user", "content": row["input"]}], temperature=0.0)
        predictions.append({"input": row["input"], "pred": result["text"]})
    print(evaluate(test, predictions))
    with (root / "results_api.jsonl").open("w", encoding="utf-8") as output:
        for item in predictions:
            output.write(json.dumps(item) + "\n")


if __name__ == "__main__":
    main()
