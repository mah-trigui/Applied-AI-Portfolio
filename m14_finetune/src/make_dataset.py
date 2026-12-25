"""Builds the M14 fine-tuning dataset: churn feature row -> gold 3-line analyst summary.

Deterministic rule-based gold labels (no LLM in the loop) so the eval is honest.

Usage (repo root):
    python -X utf8 -m m14_finetune.src.make_dataset
"""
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
    adverse = [(k, row[k]) for k in DRIVERS if _z(k, row[k]) > 0.5]
    adverse.sort(key=lambda kv: -_z(kv[0], kv[1]))
    lines = [f"RISK: {band} (score {row['churn_score']:.2f})"]
    if adverse:
        key, val = adverse[0]
        _, tmpl = DRIVERS[key]
        v = int(val) if float(val).is_integer() else round(float(val), 1)
        lines.append("DRIVER: " + tmpl.format(v=v))
    else:
        lines.append("DRIVER: none significant")
    action = ("retention call + tailored discount" if band == "high"
              else "proactive check-in" if band == "medium"
              else "no action")
    lines.append(f"ACTION: {action}")
    return "\n".join(lines)


_ZSTATS = {"tenure_months": (30, 20), "monthly_charges": (48, 18),
           "complaints_90d": (1.2, 1.5), "outage_minutes_90d": (90, 120),
           "late_payments_180d": (0.8, 1.1), "data_used_gb": (9, 6),
           "contract_days_left": (200, 120)}


def _z(key: str, val: float) -> float:
    mu, sd = _ZSTATS[key]
    direction = -1 if key in {"tenure_months", "contract_days_left", "data_used_gb"} else 1
    return direction * (val - mu) / sd


def main(n: int = 1500, seed: int = 42):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        row = {
            "subscriber_id": f"SUB-{i:05d}",
            "segment": rng.choice(SEGMENTS),
            "tenure_months": round(rng.uniform(1, 90), 1),
            "monthly_charges": max(0, round(rng.gauss(48, 18), 2)),
            "complaints_90d": max(0, int(rng.gauss(1.2, 1.5))),
            "outage_minutes_90d": max(0, int(rng.gauss(90, 120))),
            "late_payments_180d": max(0, int(rng.gauss(0.8, 1.1))),
            "data_used_gb": round(max(0.1, rng.gauss(9, 6)), 1),
            "contract_days_left": max(0, int(rng.gauss(200, 120))),
        }
        # synthetic score driven by the features (so drivers and score agree)
        z = sum(_z(k, v) for k, v in row.items() if k in DRIVERS)
        row["churn_score"] = round(min(0.98, max(0.02, 0.55 + z / 10 + rng.gauss(0, 0.08))), 2)
        rows.append(row)

    df = pd.DataFrame(rows)
    with OUT.open("w", encoding="utf-8") as fh:
        for _, r in df.iterrows():
            d = r.to_dict()
            user = json.dumps({k: d[k] for k in list(DRIVERS) + ["segment", "churn_score"]})
            fh.write(json.dumps({"input": user, "output": gold_summary(d)}, ensure_ascii=False) + "\n")
    print(f"wrote {len(df)} examples -> {OUT}")


if __name__ == "__main__":
    main()
