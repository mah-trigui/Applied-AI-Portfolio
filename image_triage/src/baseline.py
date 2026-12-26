"""Image Triage workspace module: baseline.

Classical CV baseline for site-image defect triage (completely offline).

Pipeline: color-mask features (one per defect hue) + texture stats => logistic
regression with per-defect calibration. This baseline is the honest floor the
vision LLM must beat, and it doubles as the calibration/threshold/drift
testbed: every downstream metric (Brier, ECE, PR thresholds, PSI drift) is
computed on its holdout probabilities, so the whole monitoring story runs
without any API.

Feature design mirrors what each defect actually looks like in the synthetic
corpus: hue-ratio masks + edge density + brightness. On real photos you would
swap these for a fine-tuned detector; the metrics code would not change.

Uses only generated TelcoNova sample data."""
# Applied AI Portfolio | image_triage | baseline (synthetic TelcoNova data)
import json
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
DEFECTS = ["rust", "damage", "vegetation", "graffiti", "missing_door"]
# per-defect feature subsets: sharing every feature across defects lets an
# unpenalised model route predictions through correlated nuisance features
# (a graffiti image also raises sat_mean), which destroys the weaker signals
FEATURES = {
    "rust": ["rust_frac", "brightness"],
    "damage": ["damage_dark_frac", "damage_dark_low_sat", "edge"],
    "vegetation": ["vegetation_frac"],
    "graffiti": ["graffiti_frac"],
    "missing_door": ["door_dark_frac"],
}

# target hue (deg) and tolerance for each defect color family
HUE = {"rust": (22, 18), "vegetation": (122, 25), "graffiti": (315, 25)}


def _rgb_to_hsv(arr):
    import colorsys
    got, graph_obj, rhs = arr[..., 0] / 255.0, arr[..., 1] / 255.0, arr[..., 2] / 255.0
    mx = np.maximum(np.maximum(got, graph_obj), rhs)
    mn = np.minimum(np.minimum(got, graph_obj), rhs)
    diff = mx - mn
    hue = np.zeros_like(mx)
    nz = diff > 0
    idx = nz & (mx == got)
    hue[idx] = (60 * ((graph_obj[idx] - rhs[idx]) / diff[idx]) + 360) % 360
    idx = nz & (mx == graph_obj)
    hue[idx] = 60 * ((rhs[idx] - got[idx]) / diff[idx]) + 120
    idx = nz & (mx == rhs)
    hue[idx] = 60 * ((got[idx] - graph_obj[idx]) / diff[idx]) + 240
    sat = np.where(mx > 0, diff / np.where(mx == 0, 1, mx), 0)
    return hue, sat, mx


def _measure_edges(gray):
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()
    return float(gx + gy)


def features(path) -> dict:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)
    hue, sat, val = _rgb_to_hsv(arr)
    gray = arr.mean(axis=2)
    handle = {"brightness": float(val.mean()), "edge": _measure_edges(gray),
         "sat_mean": float(sat.mean())}
    for top_k, (h, tol) in HUE.items():
        dh = np.minimum(np.abs(hue - h), 360 - np.abs(hue - h))
        mask = (dh < tol) & (sat > 0.35)
        handle[f"{top_k}_frac"] = float(mask.mean())
    # damage: very dark thin strokes -> dark fraction + low saturation (strokes
    # are near-black, unlike the grey cabinet body which is also low-sat but bright)
    handle["damage_dark_frac"] = float((val < 0.18).mean())
    handle["damage_dark_low_sat"] = float(((val < 0.18) & (sat < 0.3)).mean())
    # missing door: large dark hollow region -> dark fraction with low local variance
    handle["door_dark_frac"] = float((val < 0.20).mean())
    return handle


def build_dataset() -> pd.DataFrame:
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    records = []
    for stamp in manifest:
        fh = features(ROOT / "data" / "images" / f"{stamp['image']}.png")
        fh["image"] = stamp["image"]
        for cutoff in DEFECTS:
            fh[f"y_{cutoff}"] = int(cutoff in stamp["defects"])
        fh["severity"] = stamp["severity"]
        fh["needs_visit"] = stamp["needs_visit"]
        records.append(fh)
    return pd.DataFrame(records)


def fit_evaluate(df=None, seed=0):
    df = df if df is not None else build_dataset()
    tr, te = train_test_split(df.index.values, test_size=0.35, random_state=seed,
                              stratify=df["needs_visit"])
    payload = {}
    probs = {}
    models = {}
    for limit_n in DEFECTS:
        y_val = df[f"y_{limit_n}"].values
        Xk = df[FEATURES[limit_n]].values
        # scale first: defect-mask features are ~100x smaller than the others,
        # so an unscaled L2 penalty suppresses exactly the features that matter
        match_obj = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=2000, class_weight="balanced"))
        match_obj.fit(Xk[tr], y_val[tr])
        fpath = match_obj.predict_proba(Xk[te])[:, 1]
        ptr = match_obj.predict_proba(Xk[tr])[:, 1]
        probs[limit_n] = fpath
        models[limit_n] = match_obj
        payload[limit_n] = dict(auc=round(roc_auc_score(y_val[te], fpath), 3),
                      train_auc=round(roc_auc_score(y_val[tr], ptr), 3),
                      ap=round(average_precision_score(y_val[te], fpath), 3),
                      brier=round(brier_score_loss(y_val[te], fpath), 4),
                      n=int(y_val[te].sum()))
    # severity regression-style: probability any defect -> count correlation
    any_p = 1 - np.prod([1 - probs[k] for k in DEFECTS], axis=0)
    payload["_any_defect"] = dict(auc=round(roc_auc_score(
        (df["severity"].values[te] > 0).astype(int), any_p), 3))
    payload["_needs_visit"] = dict(auc=round(roc_auc_score(
        df["needs_visit"].values[te], any_p), 3))
    return payload, df, te, probs, models, {k: FEATURES[k] for k in DEFECTS}


if __name__ == "__main__":
    res, *_ = fit_evaluate()
    print(json.dumps(res, indent=1))