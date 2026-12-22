# Portfolio: applied AI project module
"""Synthetic planning history for the forecast copilot (Tier C, fictive TelcoNova).

One CSV per region-month: planned vs actual construction spans, planned vs
actual labour hours, crew count, and delay reasons. The copilot answers
questions like "how accurate were North region forecasts last quarter?" and
"estimate hours for 40 new FTTH spans in the South" using tools over this data.
"""
import csv, pathlib, random

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"
REGIONS = ["North", "South", "East", "West", "Metro-Central"]
REASONS = [None, None, None, "permit delay", "weather", "third-party damage", "crew shortage"]


def build(seed=5):
    rng = random.Random(seed)
    DATA.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in range(1, 13):
        for r in REGIONS:
            planned_spans = rng.randint(30, 120)
            # systematic optimism bias: actuals usually exceed plan (the lesson the agent should find)
            bias = rng.uniform(1.0, 1.25)
            actual_spans = max(5, int(planned_spans * rng.uniform(0.75, 1.05)))
            hours_per_span = rng.uniform(6.5, 9.5)
            planned_hours = round(planned_spans * 7.5, 1)
            actual_hours = round(actual_spans * hours_per_span * bias, 1)
            rows.append(dict(month=f"2025-{m:02d}", region=r,
                             planned_spans=planned_spans, actual_spans=actual_spans,
                             planned_hours=planned_hours, actual_hours=actual_hours,
                             crews=rng.randint(2, 8),
                             delay_reason=rng.choice(REASONS)))
    path = DATA / "planning_history.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}")
    return rows


if __name__ == "__main__":
    build()
