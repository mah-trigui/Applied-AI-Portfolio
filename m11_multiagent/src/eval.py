"""Evaluate the multi-agent graph: routing accuracy + grounding + node traces.

Run: python -m m11_multiagent.src.eval
"""
import csv, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from m11_multiagent.src.graph import ask  # noqa: E402

DATA = ROOT / "m11_multiagent" / "data"
RESULTS = ROOT / "m11_multiagent" / "results"


def main():
    golden = json.loads((DATA / "golden.json").read_text(encoding="utf-8"))
    rows, route_ok, ground_ok, answered = [], 0, 0, 0
    for g in golden:
        out = ask(g["q"])
        r_ok = out["route"] == g["route"]
        route_ok += r_ok
        ground_ok += bool(out.get("grounded"))
        has_ans = bool(out.get("answer"))
        answered += has_ans
        checks = g["must_contain"]
        contains = all(s in (out.get("answer") or "") for s in checks) if checks else None
        rows.append(dict(id=g["id"], route_expected=g["route"], route_got=out["route"],
                         route_ok=r_ok, grounded=out.get("grounded"), answered=has_ans,
                         required_terms_present=contains, answer=(out.get("answer") or "")[:160],
                         trace=json.dumps(out.get("trace"))))
        print(f"[{g['id']}] route {g['route']}->{out['route']} {'OK' if r_ok else 'MISS'} | "
              f"grounded={out.get('grounded')} | {(out.get('answer') or '')[:90]}")

    n = len(golden)
    summary = dict(routing=f"{route_ok}/{n} = {route_ok/n:.2f}",
                   grounded=f"{ground_ok}/{n} = {ground_ok/n:.2f}",
                   answered=f"{answered}/{n}")
    print("\nSUMMARY", summary)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "eval_turns.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (RESULTS / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("saved ->", RESULTS / "eval_turns.csv")


if __name__ == "__main__":
    main()
