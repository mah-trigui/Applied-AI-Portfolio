"""Applied AI Portfolio - Multiagent / demo.

Demo run: one question through the multi-agent graph, full trace printed.

Run: python -m multiagent.demo ["optional question"]
Also saves the LangGraph mermaid definition to results/graph.mmd.

Uses only generated TelcoNova sample data."""
# --- multiagent / demo ------------------------------------------
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from multiagent.src.graph import GRAPH, ask  # noqa: E402

RESULTS = ROOT / "multiagent" / "results"

Q = sys.argv[1] if len(sys.argv) > 1 else (
    "For the North region in March 2025: what was the churn rate in the KPIs, "
    "and what was the capacity gap (planned vs actual hours)?")


def main():
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "graph.mmd").write_text(GRAPH.get_graph().draw_mermaid(), encoding="utf-8")
    print(f"Q: {Q}\n")
    payload = ask(Q)
    print(f"route: {payload['route']}")
    print("trace:")
    for stamp in payload["trace"]:
        print("  -", json.dumps(stamp, default=str)[:160])
    print(f"\nanswer: {payload['answer']}")
    print(f"grounded: {payload['grounded']}")
    (RESULTS / "demo_run.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"\nsaved -> {RESULTS/'demo_run.json'}")


if __name__ == "__main__":
    main()
