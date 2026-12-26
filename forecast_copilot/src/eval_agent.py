"""Applied AI Portfolio - Forecast Copilot / eval_agent.

Agent-level evaluation: does the copilot call the right tools and stay grounded?

Two metrics, both cheap (no LLM judge needed):
- tool choice: the expected tool appears in the trace (rule-based)
- groundedness: final answer numbers all come from tool results (already
  enforced by the agent; here we MEASURE how often it needed the rejection nudge)

Uses only generated TelcoNova sample data."""
# Applied AI Portfolio | forecast_copilot | eval_agent (synthetic TelcoNova data)
import json
import pathlib
import sys
import pandas as pd
from forecast_copilot.src.agent import run

ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS = ROOT / "forecast_copilot" / "results"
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
    records = []
    for ask in GOLDEN:
        got = run(ask["question"])
        tools_called = [t["tool"] for t in got["trace"]]
        records.append(dict(id=ask["id"], question=ask["question"],
                         tool_ok=ask["expect_tool"] in tools_called,
                         grounded=got.get("grounded", False),
                         turns=got["turns"], answer=got.get("answer"),
                         error=got.get("error")))
        print(f"{ask['id']} tool_ok={records[-1]['tool_ok']} grounded={records[-1]['grounded']} "
              f"turns={got['turns']}")
    frame = pd.DataFrame(records)
    frame.to_csv(RESULTS / "agent_eval.csv", index=False)
    print(f"\ntool choice accuracy : {frame.tool_ok.mean():.3f}")
    print(f"grounded answers     : {frame.grounded.mean():.3f}")
    print(f"mean turns           : {frame.turns.mean():.2f}")
    return frame


if __name__ == "__main__":
    run_eval()
