# Portfolio: applied AI project module
"""Agent-level evaluation: does the copilot call the right tools and stay grounded?

Two metrics, both cheap (no LLM judge needed):
- tool choice: the expected tool appears in the trace (rule-based)
- groundedness: final answer numbers all come from tool results (already
  enforced by the agent; here we MEASURE how often it needed the rejection nudge)
"""
import json, sys, pathlib
import pandas as pd
from m5_forecast_copilot.src.agent import run

ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS = ROOT / "m5_forecast_copilot" / "results"
RESULTS.mkdir(exist_ok=True)

GOLDEN = [
    dict(id="A1", question="How accurate were span forecasts in the North region overall?",
         expect_tool="forecast_accuracy"),
    dict(id="A2", question="Estimate the labour hours needed for 60 new FTTH spans in the South.",
         expect_tool="estimate_hours"),
    dict(id="A3", question="What was the capacity gap in the East region in March 2025?",
         expect_tool="capacity_gap"),
    dict(id="A4", question="What are the most common delay reasons in the West region?",
         expect_tool="top_delay_reasons"),
    dict(id="A5", question="Compare planned vs actual hours in Metro-Central for June 2025.",
         expect_tool="capacity_gap"),
    dict(id="A6", question="How many hours should we plan for 100 spans in North?",
         expect_tool="estimate_hours"),
]


def run_eval():
    rows = []
    for q in GOLDEN:
        r = run(q["question"])
        tools_called = [t["tool"] for t in r["trace"]]
        rows.append(dict(id=q["id"], question=q["question"],
                         tool_ok=q["expect_tool"] in tools_called,
                         grounded=r.get("grounded", False),
                         turns=r["turns"], answer=r.get("answer"),
                         error=r.get("error")))
        print(f"{q['id']} tool_ok={rows[-1]['tool_ok']} grounded={rows[-1]['grounded']} "
              f"turns={r['turns']}")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "agent_eval.csv", index=False)
    print(f"\ntool choice accuracy : {df.tool_ok.mean():.3f}")
    print(f"grounded answers     : {df.grounded.mean():.3f}")
    print(f"mean turns           : {df.turns.mean():.2f}")
    return df


if __name__ == "__main__":
    run_eval()
