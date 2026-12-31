"""Churn risk: time-based split, baseline vs boosting, calibration, drivers."""
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import CATEGORICAL, FEATURES, LABELS, NUMERIC

SPLITS = {"train": ("2024-04-01", "2025-09-01"), "calibration": ("2026-01-01", "2026-03-01"),
          "test": ("2026-07-01", "2026-09-01")}


def split(df, name):
    lo, hi = SPLITS[name]
    return df[(df.month >= lo) & (df.month <= hi) & df.churn_3m.notna()]


def logistic():
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)], remainder="passthrough")
    return make_pipeline(prep, LogisticRegression(C=0.5, max_iter=2000))


def boosting():
    return HistGradientBoostingClassifier(categorical_features="from_dtype", learning_rate=0.03,
                                          max_iter=300, max_depth=3, min_samples_leaf=200,
                                          l2_regularization=2.0, random_state=0)


def ece(y, p, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def evaluate(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    top = np.argsort(-p)[: max(1, len(p) // 10)]
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "ece": ece(y, p),
            "lift_top10": float(y[top].mean() / y.mean()), "base_rate": float(y.mean()), "n": len(y)}


def calibration_table(y, p, bins=8) -> list[dict]:
    frame = pd.DataFrame({"y": y, "p": p})
    frame["bin"] = pd.qcut(frame.p.rank(method="first"), bins, labels=False)
    return frame.groupby("bin")[["p", "y"]].mean().rename(
        columns={"p": "predicted", "y": "observed"}).to_dict("records")


def text_features(df, warehouse, embed, n_components=8):
    """Mean ticket embedding over the last three months (zeros when silent)."""
    tickets = warehouse.query("SELECT account_id, date_trunc('month', created)::TIMESTAMP AS month, text FROM tickets")
    unique = tickets.text.drop_duplicates().tolist()
    vectors = dict(zip(unique, embed(unique)))
    dim = len(next(iter(vectors.values())))
    matrix = np.vstack(tickets.text.map(vectors))
    frame = pd.concat([tickets[["account_id", "month"]],
                       pd.DataFrame(matrix, columns=range(dim))], axis=1)
    sums = []
    for lag in range(3):
        shifted = frame.assign(month=frame.month + pd.DateOffset(months=lag), n=1)
        sums.append(shifted)
    agg = pd.concat(sums).groupby(["account_id", "month"]).sum()
    agg = agg[list(range(dim))].div(agg["n"], axis=0)
    joined = df[["account_id", "month"]].join(agg, on=["account_id", "month"]).fillna(0.0)
    return joined[list(range(dim))].to_numpy(), n_components


def ablation(df, warehouse, embed, n_boot=200) -> dict:
    """Do ticket-text embeddings add signal beyond structured features?"""
    matrix, k = text_features(df, warehouse, embed)
    train, test = split(df, "train"), split(df, "test")
    pca = PCA(k, random_state=0).fit(matrix[train.index])
    text = pd.DataFrame(pca.transform(matrix), index=df.index, columns=[f"text_{i}" for i in range(k)])
    base = boosting().fit(train[FEATURES], train.churn_3m)
    extra = boosting().fit(pd.concat([train[FEATURES], text.loc[train.index]], axis=1), train.churn_3m)
    p0 = base.predict_proba(test[FEATURES])[:, 1]
    p1 = extra.predict_proba(pd.concat([test[FEATURES], text.loc[test.index]], axis=1))[:, 1]
    y = test.churn_3m.to_numpy()
    rng = np.random.default_rng(0)
    ids = test.account_id.to_numpy()
    groups = [np.flatnonzero(ids == a) for a in np.unique(ids)]
    diffs = []
    for _ in range(n_boot):  # resample accounts, not rows: an account appears in several months
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if y[idx].min() != y[idx].max():
            diffs.append(roc_auc_score(y[idx], p1[idx]) - roc_auc_score(y[idx], p0[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"auc_structured": roc_auc_score(y, p0), "auc_with_text": roc_auc_score(y, p1),
            "delta_ci": [float(lo), float(hi)]}


def train_churn(df) -> dict:
    train, calib, test = split(df, "train"), split(df, "calibration"), split(df, "test")
    models = {"logistic regression": logistic(), "gradient boosting": boosting()}
    comparison = {}
    for name, model in models.items():
        model.fit(train[FEATURES], train.churn_3m)
        comparison[name] = {
            "calibration_pr_auc": average_precision_score(calib.churn_3m, model.predict_proba(calib[FEATURES])[:, 1]),
            "test": evaluate(test.churn_3m, model.predict_proba(test[FEATURES])[:, 1])}
    champion = max(comparison, key=lambda n: comparison[n]["calibration_pr_auc"])  # never chosen on test
    backtest = CalibratedClassifierCV(FrozenEstimator(models[champion]), method="sigmoid")
    backtest.fit(calib[FEATURES], calib.churn_3m)
    p_test = backtest.predict_proba(test[FEATURES])[:, 1]

    # Deployment model: same recipe, refit up to March 2026 and recalibrated on the latest
    # labelled quarter so current probabilities reflect current churn levels.
    history = df[(df.month <= "2026-03-01") & (df.month >= SPLITS["train"][0]) & df.churn_3m.notna()]
    fitted = (logistic() if champion == "logistic regression" else boosting()).fit(history[FEATURES], history.churn_3m)
    production = CalibratedClassifierCV(FrozenEstimator(fitted), method="sigmoid").fit(test[FEATURES], test.churn_3m)
    reference = {c: float(history[c].median()) for c in NUMERIC}
    reference.update({c: history[c].mode()[0] for c in CATEGORICAL})
    return {"model": production, "champion": champion, "comparison": comparison,
            "metrics": evaluate(test.churn_3m, p_test),
            "calibration": calibration_table(test.churn_3m.to_numpy(), p_test), "reference": reference}


def drivers(bundle, rows: pd.DataFrame, top=4) -> list[list[tuple[str, float]]]:
    """What-if explanation: probability change when a feature is set to typical."""
    model, reference = bundle["model"], bundle["reference"]
    base = model.predict_proba(rows[FEATURES])[:, 1]
    deltas = {}
    for feature in FEATURES:
        changed = rows[FEATURES].copy()
        changed[feature] = (pd.Categorical([reference[feature]] * len(rows), categories=rows[feature].cat.categories)
                            if feature in CATEGORICAL else reference[feature])
        deltas[feature] = base - model.predict_proba(changed)[:, 1]
    table = pd.DataFrame(deltas, index=rows.index)
    return [[(LABELS[f], float(v)) for f, v in row.sort_values(ascending=False).head(top).items() if v > 0.002]
            for _, row in table.iterrows()]
