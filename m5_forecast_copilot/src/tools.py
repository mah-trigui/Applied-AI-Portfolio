# Portfolio: applied AI project module
"""Deterministic tools the copilot may call. The LLM never computes numbers —
it only chooses a tool and arguments; every number in an answer must come from
a tool result (verified in agent.py). This is the core guardrail for a
forecasting assistant: no invented arithmetic.
"""
import csv, pathlib
import statistics

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "planning_history.csv"


def _rows():
    with DATA.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def forecast_accuracy(region=None, months=None):
    """MAPE-style accuracy of span and hour forecasts over history."""
    rows = _rows()
    if region:
        rows = [r for r in rows if r["region"].lower() == region.lower()]
    if months:
        rows = [r for r in rows if r["month"] in months]
    if not rows:
        return {"error": "no rows match those filters"}
    span_err = [abs(int(r["actual_spans"]) - int(r["planned_spans"])) / int(r["planned_spans"])
                for r in rows]
    hour_err = [abs(float(r["actual_hours"]) - float(r["planned_hours"])) / float(r["planned_hours"])
                for r in rows]
    bias = [float(r["actual_hours"]) - float(r["planned_hours"]) for r in rows]
    return dict(n=len(rows),
                mape_spans=round(statistics.mean(span_err), 3),
                mape_hours=round(statistics.mean(hour_err), 3),
                mean_hours_bias=round(statistics.mean(bias), 1),
                note="positive bias = actuals exceed plan (systematic under-planning)")


def estimate_hours(spans, region=None):
    """Estimate labour hours for new spans from historical hours-per-span."""
    rows = _rows()
    if region:
        rows = [r for r in rows if r["region"].lower() == region.lower()]
    if not rows or spans <= 0 or spans > 10000:
        return {"error": "invalid spans or no history"}
    hps = [float(r["actual_hours"]) / int(r["actual_spans"]) for r in rows]
    hps.sort()
    lo, med, hi = hps[0], statistics.median(hps), hps[-1]
    return dict(spans=spans, region=region or "all",
                est_hours_low=round(spans * lo, 0), est_hours_mid=round(spans * med, 0),
                est_hours_high=round(spans * hi, 0),
                basis=f"{len(rows)} historical region-months")


def capacity_gap(region, month):
    """Planned vs actual hours for one region-month + crew utilisation."""
    r = next((x for x in _rows() if x["region"].lower() == region.lower() and x["month"] == month), None)
    if not r:
        return {"error": f"no data for {region} {month}"}
    gap = round(float(r["actual_hours"]) - float(r["planned_hours"]), 1)
    return dict(region=region, month=month, planned_hours=float(r["planned_hours"]),
                actual_hours=float(r["actual_hours"]), gap_hours=gap,
                crews=int(r["crews"]), hours_per_crew=round(float(r["actual_hours"]) / int(r["crews"]), 1),
                delay_reason=r["delay_reason"] or None)


def top_delay_reasons(region=None):
    rows = _rows()
    if region:
        rows = [r for r in rows if r["region"].lower() == region.lower()]
    counts = {}
    for r in rows:
        if r["delay_reason"]:
            counts[r["delay_reason"]] = counts.get(r["delay_reason"], 0) + 1
    return dict(counts=sorted(counts.items(), key=lambda kv: -kv[1]))


TOOLS = {
    "forecast_accuracy": forecast_accuracy,
    "estimate_hours": estimate_hours,
    "capacity_gap": capacity_gap,
    "top_delay_reasons": top_delay_reasons,
}

TOOL_DOCS = """Tools:
- forecast_accuracy(region?, months?) -> MAPE of span/hour forecasts + bias. months = list like ["2025-01","2025-02"].
- estimate_hours(spans, region?) -> low/mid/high labour-hour estimate for new spans.
- capacity_gap(region, month) -> planned vs actual hours, crews, delay reason for one month.
- top_delay_reasons(region?) -> most frequent delay reasons."""
