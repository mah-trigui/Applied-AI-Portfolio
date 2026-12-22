# Portfolio: applied AI project module
"""Regression tests: fail the build when quality drops.

Compares a new judged run against a stored baseline (results/baseline.json).
Three checks, each with a tolerance:
- absolute: metric must not fall below baseline - tolerance
- paired:   variant-vs-baseline-variant score difference with bootstrap CI
- new failures: list question ids that passed before and fail now
Exit code 1 on regression -> usable from CI or a pre-merge check.
"""
import json, sys, pathlib
import pandas as pd
from m2_llm_eval.src.harness import judged_path
from m2_llm_eval.src.stats import paired_diff, mcnemar

ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS = ROOT / "m2_llm_eval" / "results"
BASELINE = RESULTS / "baseline.json"
METRICS = ("correct", "faithful", "cited")
TOLERANCE = 0.08  # generous at n=25; tighten as the golden set grows


def load_judged(variant, split):
    return pd.DataFrame([json.loads(l) for l in
                         judged_path(variant, split).read_text(encoding="utf-8").splitlines()])


def save_baseline(variant, split):
    df = load_judged(variant, split)
    base = dict(variant=variant, split=split,
                means={m: round(df[m].mean(), 4) for m in METRICS},
                passed_ids=df[df.correct == 1].id.tolist())
    BASELINE.write_text(json.dumps(base, indent=2), encoding="utf-8")
    print("baseline saved:", base["means"])


def check(variant, split):
    if not BASELINE.exists():
        print("no baseline yet - run: python -m m2_llm_eval.src.regress save <variant> <split>")
        return 1
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    df = load_judged(variant, split)
    failures = []
    for m in METRICS:
        now, was = df[m].mean(), base["means"][m]
        ok = now >= was - TOLERANCE
        print(f"{m:9s} now={now:.3f} baseline={was:.3f} {'OK' if ok else 'REGRESSION'}")
        if not ok:
            failures.append(m)
    # paired comparison against the baseline variant if its verdicts exist
    try:
        old = load_judged(base["variant"], base["split"])
        merged = df[["id", "correct"]].merge(old[["id", "correct"]], on="id", suffixes=("_new", "_old"))
        d = paired_diff(merged.correct_new, merged.correct_old)
        p = mcnemar(merged.correct_new, merged.correct_old)
        print(f"paired vs {base['variant']}: diff={d['diff']} CI=[{d['ci_lo']},{d['ci_hi']}] "
              f"p_boot={d['p_boot']} mcnemar p={p['p']}")
    except FileNotFoundError:
        pass
    new_fail = set(base["passed_ids"]) - set(df[df.correct == 1].id)
    if new_fail:
        print("newly failing:", sorted(new_fail))
    return 1 if failures else 0


if __name__ == "__main__":
    if sys.argv[1] == "save":
        save_baseline(sys.argv[2], sys.argv[3])
        sys.exit(0)
    sys.exit(check(sys.argv[1], sys.argv[2]))
