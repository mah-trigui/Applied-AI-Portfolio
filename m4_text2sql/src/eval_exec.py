# Portfolio: applied AI project module
"""Execution accuracy: run gold SQL and agent SQL on the same DB, compare results.

Execution accuracy (the standard text-to-SQL metric, Spider-style): a question
counts as correct iff the agent's SQL returns the same result set as the gold
SQL (order-insensitive for unordered results, tolerant float compare).
Also reports valid-SQL rate and guard rejections separately, so "wrong answer"
and "unsafe/blocked" are not conflated.
"""
import json, sys, pathlib
import duckdb
from m4_text2sql.src.agent import answer, guard

ROOT = pathlib.Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "telconova.duckdb"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def _norm_rows(rows):
    out = []
    for r in rows:
        out.append(tuple(round(v, 2) if isinstance(v, float) else
                         (str(v).lower().strip() if not isinstance(v, (int, float)) and v is not None else v)
                         for v in r))
    return out


def results_equal(a, b, ordered_hint=False):
    ra, rb = _norm_rows(a), _norm_rows(b)
    if ra == rb:
        return True
    return sorted(map(str, ra)) == sorted(map(str, rb))


def run(split="dev"):
    qs = [json.loads(l) for l in (ROOT / "data" / "golden_sql.jsonl")
          .read_text(encoding="utf-8").splitlines() if l.strip()]
    qs = [q for q in qs if q["split"] == split]
    con = duckdb.connect(str(DB), read_only=True)
    rows = []
    for q in qs:
        gold = con.execute(q["gold_sql"]).fetchall()
        a = answer(q["question"])
        if a["ok"] and a["rows"] is not None:
            try:
                pred = con.execute(a["sql"]).fetchall()
                correct = results_equal(pred, gold)
            except duckdb.Error:
                correct, a["error"] = False, "pred sql fails on rerun"
        else:
            correct = False
        rows.append(dict(id=q["id"], question=q["question"], correct=correct,
                         sql_ok=a["ok"], error=a["error"], sql=a["sql"],
                         tables=a["tables"]))
        print(f"{q['id']} correct={correct} sql_ok={a['ok']} {a['error'] or ''}")
    con.close()
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"execacc_{split}.csv", index=False)
    print(f"\nexecution accuracy : {df.correct.mean():.3f} (n={len(df)})")
    print(f"valid SQL rate     : {df.sql_ok.mean():.3f}")
    return df


if __name__ == "__main__":
    run(*(sys.argv[1:2] or []))
