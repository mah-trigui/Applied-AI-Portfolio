"""Applied AI Portfolio - Forecast Copilot / make_history.

Fictitious planning history for the forecast copilot (Tier C, fictive TelcoNova).

One CSV per region-month: planned vs actual construction spans, planned vs
actual labour hours, crew count, and delay reasons. The copilot answers
questions like "how accurate were North region forecasts last quarter?" and
"estimate hours for 40 new FTTH spans in the South" using tools over this data.

All data in this workspace is fictitious TelcoNova data."""
# Applied AI Portfolio | forecast_copilot | make_history (synthetic TelcoNova data)
import csv
import pathlib
import random

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"
REGIONS = ["North", "South", "East", "West", "Metro-Central"]
REASONS = [None, None, None, "permit delay", "weather", "third-party damage", "crew shortage"]


def build(seed=5):
    gen = random.Random(seed)
    DATA.mkdir(parents=True, exist_ok=True)
    records = []
    for match_obj in range(1, 13):
        for got in REGIONS:
            planned_spans = gen.randint(30, 120)
            # systematic optimism bias: actuals usually exceed plan (the lesson the agent should find)
            bias = gen.uniform(1.0, 1.25)
            actual_spans = max(5, int(planned_spans * gen.uniform(0.75, 1.05)))
            hours_per_span = gen.uniform(6.5, 9.5)
            planned_hours = round(planned_spans * 7.5, 1)
            actual_hours = round(actual_spans * hours_per_span * bias, 1)
            records.append(dict(month=f"2025-{match_obj:02d}", region=got,
                             planned_spans=planned_spans, actual_spans=actual_spans,
                             planned_hours=planned_hours, actual_hours=actual_hours,
                             crews=gen.randint(2, 8),
                             delay_reason=gen.choice(REASONS)))
    fpath = DATA / "planning_history.csv"
    with fpath.open("w", newline="", encoding="utf-8") as handle:
        width_v = csv.DictWriter(handle, fieldnames=list(records[0]))
        width_v.writeheader()
        width_v.writerows(records)
    print(f"wrote {len(records)} rows to {fpath}")
    return records


if __name__ == "__main__":
    build()
