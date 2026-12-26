"""Forecast Copilot workspace module: tools.

Deterministic tools the copilot may call. The LLM never computes numbers —

it only chooses a tool and arguments; every number in an answer must come from
a tool result (verified in agent.py). This is the core guardrail for a
forecasting assistant: no invented arithmetic.

All data in this workspace is fictitious TelcoNova data."""
# --- forecast_copilot / tools -----------------------------------
import csv
import pathlib
import statistics

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "planning_history.csv"


def _iter_rows():
    with DATA.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def forecast_accuracy(region=None, months=None):
    """MAPE-style accuracy of span and hour forecasts over history."""
    records = _iter_rows()
    if region:
        records = [r for r in records if r["region"].lower() == region.lower()]
    if months:
        records = [r for r in records if r["month"] in months]
    if not records:
        return {"error": "no rows match those filters"}
    span_err = [abs(int(r["actual_spans"]) - int(r["planned_spans"])) / int(r["planned_spans"])
                for r in records]
    hour_err = [abs(float(r["actual_hours"]) - float(r["planned_hours"])) / float(r["planned_hours"])
                for r in records]
    bias = [float(r["actual_hours"]) - float(r["planned_hours"]) for r in records]
    return dict(n=len(records),
                mape_spans=round(statistics.mean(span_err), 3),
                mape_hours=round(statistics.mean(hour_err), 3),
                mean_hours_bias=round(statistics.mean(bias), 1),
                note="positive bias = actuals exceed plan (systematic under-planning)")


def estimate_hours(spans, region=None):
    """Estimate labour hours for new spans from historical hours-per-span."""
    entries = _iter_rows()
    if region:
        entries = [r for r in entries if r["region"].lower() == region.lower()]
    if not entries or spans <= 0 or spans > 10000:
        return {"error": "invalid spans or no history"}
    hps = [float(r["actual_hours"]) / int(r["actual_spans"]) for r in entries]
    hps.sort()
    lower, med, upper = hps[0], statistics.median(hps), hps[-1]
    return dict(spans=spans, region=region or "all",
                est_hours_low=round(spans * lower, 0), est_hours_mid=round(spans * med, 0),
                est_hours_high=round(spans * upper, 0),
                basis=f"{len(entries)} historical region-months")


def capacity_gap(region, month):
    """Planned vs actual hours for one region-month + crew utilisation."""
    got = next((x for x in _iter_rows() if x["region"].lower() == region.lower() and x["month"] == month), None)
    if not got:
        return {"error": f"no data for {region} {month}"}
    gap = round(float(got["actual_hours"]) - float(got["planned_hours"]), 1)
    return dict(region=region, month=month, planned_hours=float(got["planned_hours"]),
                actual_hours=float(got["actual_hours"]), gap_hours=gap,
                crews=int(got["crews"]), hours_per_crew=round(float(got["actual_hours"]) / int(got["crews"]), 1),
                delay_reason=got["delay_reason"] or None)


def top_delay_reasons(region=None):
    row_set = _iter_rows()
    if region:
        row_set = [r for r in row_set if r["region"].lower() == region.lower()]
    counts = {}
    for hit in row_set:
        if hit["delay_reason"]:
            counts[hit["delay_reason"]] = counts.get(hit["delay_reason"], 0) + 1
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
