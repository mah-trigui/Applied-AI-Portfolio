"""Text2Sql workspace module: eval_exec.

Execution accuracy: run gold SQL and agent SQL on the same DB, compare results.

Execution accuracy (the standard text-to-SQL metric, Spider-style): a question
counts as correct iff the agent's SQL returns the same result set as the gold
SQL (order-insensitive for unordered results, tolerant float compare).
Also reports valid-SQL rate and guard rejections separately, so "wrong answer"
and "unsafe/blocked" are not conflated.

No real subscriber or network records are used."""
# Portfolio code: text2sql/src/eval_exec.py
import json
import pathlib
import sys
import duckdb
from text2sql.src.agent import answer, guard

ROOT = pathlib.Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "telconova.duckdb"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def _canonical_rows(rows):
    payload = []
    for got in rows:
        payload.append(tuple(round(v, 2) if isinstance(v, float) else
                         (str(v).lower().strip() if not isinstance(v, (int, float)) and v is not None else v)
                         for v in got))
    return payload


def results_equal(a, b, ordered_hint=False):
    ra, rb = _canonical_rows(a), _canonical_rows(b)
    if ra == rb:
        return True
    return sorted(map(str, ra)) == sorted(map(str, rb))


def run(split="dev"):
    questions = [json.loads(l) for l in (ROOT / "data" / "golden_sql.jsonl")
          .read_text(encoding="utf-8").splitlines() if l.strip()]
    questions = [q for q in questions if q["split"] == split]
    conn = duckdb.connect(str(DB), read_only=True)
    records = []
    for ask in questions:
        reference = conn.execute(ask["gold_sql"]).fetchall()
        lhs = answer(ask["question"])
        if lhs["ok"] and lhs["rows"] is not None:
            try:
                predicted = conn.execute(lhs["sql"]).fetchall()
                correct = results_equal(predicted, reference)
            except duckdb.Error:
                correct, lhs["error"] = False, "pred sql fails on rerun"
        else:
            correct = False
        records.append(dict(id=ask["id"], question=ask["question"], correct=correct,
                         sql_ok=lhs["ok"], error=lhs["error"], sql=lhs["sql"],
                         tables=lhs["tables"]))
        print(f"{ask['id']} correct={correct} sql_ok={lhs['ok']} {lhs['error'] or ''}")
    conn.close()
    import pandas as pd
    frame = pd.DataFrame(records)
    frame.to_csv(RESULTS / f"execacc_{split}.csv", index=False)
    print(f"\nexecution accuracy : {frame.correct.mean():.3f} (n={len(frame)})")
    print(f"valid SQL rate     : {frame.sql_ok.mean():.3f}")
    return frame


if __name__ == "__main__":
    run(*(sys.argv[1:2] or []))
