# Portfolio: applied AI project module
"""Calibration, operating thresholds and drift monitoring for image triage.

Three questions this module answers with numbers:

1. CALIBRATION - when the model says p=0.8, is it right 80% of the time?
   Brier score + reliability table + Expected Calibration Error (ECE).
2. THRESHOLDS - the default 0.5 is never the right operating point. For
   field-ops triage we want high recall on visit-worthy sites at a bounded
   review budget (precision). Sweep thresholds, report the PR trade-off,
   and pick the point that maximises recall subject to precision >= target.
3. DRIFT - a week later the camera/lighting changed. Population Stability
   Index (PSI) on the score distribution flags it before accuracy silently
   dies; ECE on the new window quantifies the damage.

All metrics run on the classical baseline's holdout probabilities (offline,
deterministic). The same functions accept vision-LLM confidence scores once
triage.py has been run.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


# ---------- calibration ----------

def brier(y, p) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def ece(y, p, bins=10) -> float:
    """Expected Calibration Error: weighted |accuracy - confidence| per bin."""
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    total, err = 0.0, 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if m.sum() == 0:
            continue
        err += m.mean() * abs(y[m].mean() - p[m].mean())
        total += m.mean()
    return float(err / total) if total else 0.0


def reliability_table(y, p, bins=10) -> pd.DataFrame:
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if m.sum() == 0:
            continue
        rows.append(dict(bin=f"({lo:.1f},{hi:.1f}]", n=int(m.sum()),
                         mean_pred=round(float(p[m].mean()), 3),
                         frac_pos=round(float(y[m].mean()), 3)))
    return pd.DataFrame(rows)


def PlattScaler():
    """Return fit/apply pair: logistic recalibration on holdout scores."""
    from sklearn.linear_model import LogisticRegression

    state = {}

    def fit(p_ref, y_ref):
        m = LogisticRegression(max_iter=1000)
        m.fit(np.asarray(p_ref).reshape(-1, 1), np.asarray(y_ref))
        state["m"] = m

    def apply(p):
        return state["m"].predict_proba(np.asarray(p).reshape(-1, 1))[:, 1]

    return fit, apply


# ---------- thresholds ----------

def threshold_sweep(y, p, grid=None, beta=2.0) -> pd.DataFrame:
    """F-beta with beta>1 weights recall over precision: in field-ops triage a
    missed defect costs a return visit, a false flag costs one wasted inspection."""
    y, p = np.asarray(y), np.asarray(p)
    grid = grid if grid is not None else np.arange(0.05, 0.96, 0.05)
    rows = []
    for t in grid:
        pred = p >= t
        tp = int(((pred) & (y == 1)).sum())
        fp = int(((pred) & (y == 0)).sum())
        fn = int(((~pred) & (y == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        fb = ((1 + beta ** 2) * prec * rec / (beta ** 2 * prec + rec)
              if beta ** 2 * prec + rec else 0.0)
        rows.append(dict(threshold=round(float(t), 2), flag=int(pred.sum()),
                         precision=round(prec, 3), recall=round(rec, 3),
                         f1=round(f1, 3), f2=round(fb, 3)))
    return pd.DataFrame(rows)


def pick_threshold(sweep: pd.DataFrame, min_precision=None, beta=2.0):
    """Default: maximise F-beta (recall-leaning). If min_precision is given,
    maximise recall among thresholds meeting it; fall back to best F-beta."""
    if min_precision is not None:
        ok = sweep[sweep.precision >= min_precision]
        if len(ok):
            return float(ok.sort_values(["recall", "precision"], ascending=False).iloc[0].threshold)
    col = f"f{int(beta)}" if f"f{int(beta)}" in sweep.columns else "f1"
    return float(sweep.sort_values(col, ascending=False).iloc[0].threshold)


# ---------- drift ----------

def psi(ref, cur, bins=10) -> float:
    """Population Stability Index on score distributions.
    Convention: <0.1 stable, 0.1-0.25 moderate, >0.25 severe."""
    ref, cur = np.asarray(ref), np.asarray(cur)
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    rc = np.histogram(ref, edges)[0] / len(ref)
    cc = np.histogram(cur, edges)[0] / len(cur)
    rc, cc = np.clip(rc, 1e-4, None), np.clip(cc, 1e-4, None)
    return float(np.sum((rc - cc) * np.log(rc / cc)))


# ---------- end-to-end report ----------

def run_report(seed=0):
    from m6_image_triage.src.baseline import fit_evaluate, DEFECTS, features
    from m6_image_triage.src.baseline import build_dataset
    res, df, te, probs, models, featmap = fit_evaluate(seed=seed)
    lines, report = [], {}
    for k in DEFECTS:
        y = df[f"y_{k}"].values[te]
        p = probs[k]
        sw = threshold_sweep(y, p)
        t80 = pick_threshold(sw, min_precision=0.8)  # falls back to best F2
        at = sw[sw.threshold == t80].iloc[0]
        report[k] = dict(brier=round(brier(y, p), 4), ece=round(ece(y, p), 3),
                         thr=t80, precision_at_thr=float(at.precision),
                         recall_at_thr=float(at.recall),
                         flag_rate_at_thr=round(float(at.flag) / len(y), 3))
        lines.append(f"{k:12s} brier={report[k]['brier']:.3f} ece={report[k]['ece']:.3f} "
                     f"thr={t80:.2f} P={at.precision:.2f} R={at.recall:.2f} "
                     f"flag%={100*at.flag/len(y):.0f}")

    # drift simulation: lighting shift (dark night batch) on the same corpus,
    # truth unchanged -> any score-distribution shift is pure covariate drift.
    from PIL import Image, ImageEnhance
    import tempfile, shutil
    tmp = Path(tempfile.mkdtemp())
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    shifted = []
    for t in manifest:
        src = ROOT / "data" / "images" / f"{t['image']}.png"
        dst = tmp / src.name
        ImageEnhance.Brightness(Image.open(src)).enhance(0.55).save(dst)
        shifted.append(features(dst))
    shutil.rmtree(tmp)
    Xs_all = pd.DataFrame(shifted)
    drift = {}
    for k in DEFECTS:
        y = df[f"y_{k}"].values[te]
        p_ref = probs[k]
        p_shift = models[k].predict_proba(Xs_all[featmap[k]].values)[:, 1][te]
        drift[k] = dict(psi=round(psi(p_ref, p_shift), 3),
                        ece_before=round(ece(y, p_ref), 3),
                        ece_after=round(ece(y, p_shift), 3))
    out = dict(per_defect=report, drift=drift)
    (RESULTS / "calibration_report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\n".join(lines))
    print("\ndrift (brightness 0.55 batch):")
    for k, d in drift.items():
        print(f"  {k:12s} PSI={d['psi']:.3f}  ECE {d['ece_before']:.3f} -> {d['ece_after']:.3f}")
    return out


if __name__ == "__main__":
    run_report()
