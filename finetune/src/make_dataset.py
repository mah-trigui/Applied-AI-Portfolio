"""Applied AI Portfolio - Finetune / make_dataset.

Assembles the fine-tuning fine-tuning dataset: churn feature row -> gold 3-line analyst summary.

Deterministic rule-based gold labels (no LLM in the loop) so the eval is honest.

Usage (repo root):
    python -X utf8 -m finetune.src.make_dataset

Uses only generated TelcoNova sample data."""
# Portfolio code: finetune/src/make_dataset.py
from __future__ import annotations

import json
import pathlib
import random

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(__file__).resolve().parents[1] / "dataset.jsonl"

DRIVERS = {
    "tenure_months": ("tenure", "short tenure ({v} months)"),
    "monthly_charges": ("billing", "high monthly charge ({v} EUR)"),
    "complaints_90d": ("service", "{v} complaints in 90 days"),
    "outage_minutes_90d": ("network", "{v} min of outage exposure in 90 days"),
    "late_payments_180d": ("billing", "{v} late payments in 180 days"),
    "data_used_gb": ("usage", "low data usage ({v} GB)"),
    "contract_days_left": ("contract", "only {v} days left on contract"),
}
SEGMENTS = ["SME", "consumer-postpaid", "consumer-prepaid", "wholesale"]


def gold_summary(row: dict) -> str:
    """3 deterministic lines: risk band | top driver | recommended action."""
    band = "high" if row["churn_score"] >= 0.7 else ("medium" if row["churn_score"] >= 0.4 else "low")
    # only genuinely adverse values can be a driver
    adverse = [(k, row[k]) for k in DRIVERS if _standardize(k, row[k]) > 0.5]
    adverse.sort(key=lambda kv: -_standardize(kv[0], kv[1]))
    text_lines = [f"RISK: {band} (score {row['churn_score']:.2f})"]
    if adverse:
        cache_key, val = adverse[0]
        _, tmpl = DRIVERS[cache_key]
        value_v = int(val) if float(val).is_integer() else round(float(val), 1)
        text_lines.append("DRIVER: " + tmpl.format(v=value_v))
    else:
        text_lines.append("DRIVER: none significant")
    action = ("retention call + tailored discount" if band == "high"
              else "proactive check-in" if band == "medium"
              else "no action")
    text_lines.append(f"ACTION: {action}")
    return "\n".join(text_lines)


_ZSTATS = {"tenure_months": (30, 20), "monthly_charges": (48, 18),
           "complaints_90d": (1.2, 1.5), "outage_minutes_90d": (90, 120),
           "late_payments_180d": (0.8, 1.1), "data_used_gb": (9, 6),
           "contract_days_left": (200, 120)}


def _standardize(key: str, val: float) -> float:
    mu, sd = _ZSTATS[key]
    direction = -1 if key in {"tenure_months", "contract_days_left", "data_used_gb"} else 1
    return direction * (val - mu) / sd


def main(n: int = 1500, seed: int = 42):
    gen = random.Random(seed)
    records = []
    for idx in range(n):
        entry = {
            "subscriber_id": f"SUB-{idx:05d}",
            "segment": gen.choice(SEGMENTS),
            "tenure_months": round(gen.uniform(1, 90), 1),
            "monthly_charges": max(0, round(gen.gauss(48, 18), 2)),
            "complaints_90d": max(0, int(gen.gauss(1.2, 1.5))),
            "outage_minutes_90d": max(0, int(gen.gauss(90, 120))),
            "late_payments_180d": max(0, int(gen.gauss(0.8, 1.1))),
            "data_used_gb": round(max(0.1, gen.gauss(9, 6)), 1),
            "contract_days_left": max(0, int(gen.gauss(200, 120))),
        }
        # fictitious score driven by the features (so drivers and score agree)
        z = sum(_standardize(k, v) for k, v in entry.items() if k in DRIVERS)
        entry["churn_score"] = round(min(0.98, max(0.02, 0.55 + z / 10 + gen.gauss(0, 0.08))), 2)
        records.append(entry)

    frame = pd.DataFrame(records)
    with OUT.open("w", encoding="utf-8") as fh:
        for _, got in frame.iterrows():
            doc = got.to_dict()
            user = json.dumps({k: doc[k] for k in list(DRIVERS) + ["segment", "churn_score"]})
            fh.write(json.dumps({"input": user, "output": gold_summary(doc)}, ensure_ascii=False) + "\n")
    print(f"wrote {len(frame)} examples -> {OUT}")


if __name__ == "__main__":
    main()
