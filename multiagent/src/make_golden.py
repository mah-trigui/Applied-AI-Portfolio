"""TelcoNova sample-data code for multiagent (make_golden).

Golden multi-agent questions: expected route + facts the answer must contain.

Regions/months verified against the actual fictitious data:
- warehouse: regions East/Metro-Central/North/South/West, kpi 2025-01..2025-12
- planning history: same regions, months 2025-01..2025-12

No real subscriber or network records are used."""
# Applied AI Portfolio | multiagent | make_golden (synthetic TelcoNova data)
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]

GOLDEN = [
    {"id": "q01", "route": "sql",
     "q": "How many active FTTH sites are there in the North region?",
     "must_contain": []},
    {"id": "q02", "route": "sql",
     "q": "What is the average MTTR for critical incidents per cause?",
     "must_contain": []},
    {"id": "q03", "route": "forecast",
     "q": "What has been the forecast accuracy (MAPE) in the North region?",
     "must_contain": []},
    {"id": "q04", "route": "forecast",
     "q": "Estimate the labour hours needed for 120 new spans in the South.",
     "must_contain": ["120"]},
    {"id": "q05", "route": "both",
     "q": "For the North region in March 2025: what was the churn rate in the "
          "KPIs, and what was the capacity gap (planned vs actual hours)?",
     "must_contain": []},
    {"id": "q06", "route": "both",
     "q": "Compare the South region: how many open incidents are there, and what "
          "are the top delay reasons in the construction history there?",
     "must_contain": []},
    {"id": "q07", "route": "sql",
     "q": "Which technician has the most completed work orders?",
     "must_contain": []},
    {"id": "q08", "route": "forecast",
     "q": "What are the most frequent delay reasons in the East region?",
     "must_contain": []},
]

if __name__ == "__main__":
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "golden.json").write_text(json.dumps(GOLDEN, indent=2), encoding="utf-8")
    print(f"wrote {len(GOLDEN)} golden questions")
