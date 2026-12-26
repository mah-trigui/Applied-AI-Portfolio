"""Applied AI Portfolio - Multiagent / eval.

Evaluate the multi-agent graph: routing accuracy + grounding + node traces.

Run: python -m multiagent.src.eval

Uses only generated TelcoNova sample data."""
# Portfolio code: multiagent/src/eval.py
import csv
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from multiagent.src.graph import ask  # noqa: E402

DATA = ROOT / "multiagent" / "data"
RESULTS = ROOT / "multiagent" / "results"


def main():
    golden = json.loads((DATA / "golden.json").read_text(encoding="utf-8"))
    records, route_ok, ground_ok, answered = [], 0, 0, 0
    for graph_obj in golden:
        payload = ask(graph_obj["q"])
        r_ok = payload["route"] == graph_obj["route"]
        route_ok += r_ok
        ground_ok += bool(payload.get("grounded"))
        has_ans = bool(payload.get("answer"))
        answered += has_ans
        checks = graph_obj["must_contain"]
        contains = all(s in (payload.get("answer") or "") for s in checks) if checks else None
        records.append(dict(id=graph_obj["id"], route_expected=graph_obj["route"], route_got=payload["route"],
                         route_ok=r_ok, grounded=payload.get("grounded"), answered=has_ans,
                         required_terms_present=contains, answer=(payload.get("answer") or "")[:160],
                         trace=json.dumps(payload.get("trace"))))
        print(f"[{graph_obj['id']}] route {graph_obj['route']}->{payload['route']} {'OK' if r_ok else 'MISS'} | "
              f"grounded={payload.get('grounded')} | {(payload.get('answer') or '')[:90]}")

    cnt = len(golden)
    summary = dict(routing=f"{route_ok}/{cnt} = {route_ok/cnt:.2f}",
                   grounded=f"{ground_ok}/{cnt} = {ground_ok/cnt:.2f}",
                   answered=f"{answered}/{cnt}")
    print("\nSUMMARY", summary)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "eval_turns.csv").open("w", newline="", encoding="utf-8") as handle:
        width_v = csv.DictWriter(handle, fieldnames=list(records[0]))
        width_v.writeheader()
        width_v.writerows(records)
    (RESULTS / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("saved ->", RESULTS / "eval_turns.csv")


if __name__ == "__main__":
    main()
