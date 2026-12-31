"""Uplift modelling on randomised campaigns, and a budgeted targeting policy.

The question is not "who will churn" but "whose behaviour changes if we act".
Features come from the month before each campaign, so they are pre-treatment.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .churn import logistic
from .features import FEATURES

HORIZON_MONTHS = 12
MARGIN = 0.6
MIN_RISK_QUANTILE = 0.55  # campaigns only targeted the more engaged-risk population
MIN_AVERAGE_EFFECT = 0.005  # churn points an offer must avoid on average in the experiment


def training_table(df, warehouse) -> pd.DataFrame:
    a = warehouse.query(
        "SELECT s.account_id, s.month, s.treated, c.offer, "
        "coalesce(ac.churn_month BETWEEN s.month AND s.month + INTERVAL 3 MONTH, false)::INT y "
        "FROM assignments s JOIN campaigns c USING (campaign_id) JOIN accounts ac USING (account_id)")
    a["feature_month"] = a.month - pd.DateOffset(months=1)
    return a.merge(df.drop(columns="churn_3m"), left_on=["account_id", "feature_month"],
                   right_on=["account_id", "month"], suffixes=("", "_feature"))


def fit_learners(data) -> dict:
    learners = {}
    for offer, group in data.groupby("offer"):
        learners[offer] = tuple(
            logistic().set_params(logisticregression__C=0.1).fit(
                group[group.treated == flag][FEATURES], group[group.treated == flag].y)
            for flag in (True, False))
    return learners


def predict_uplift(learners, offer, rows) -> np.ndarray:
    treated, control = learners[offer]
    return control.predict_proba(rows[FEATURES])[:, 1] - treated.predict_proba(rows[FEATURES])[:, 1]


def qini_curve(y, treated, score, points=20) -> pd.DataFrame:
    """Incremental retained accounts when targeting the top fraction by score."""
    order = np.argsort(-score, kind="stable")
    y, treated = np.asarray(y)[order], np.asarray(treated, bool)[order]
    nt, nc = np.cumsum(treated), np.cumsum(~treated)
    yt, yc = np.cumsum(y * treated), np.cumsum(y * ~treated)
    gain = np.where(nc > 0, yc * nt / np.maximum(nc, 1), 0) - yt
    idx = (np.linspace(0, 1, points + 1)[1:] * len(y)).astype(int) - 1
    return pd.DataFrame({"fraction": np.r_[0, (idx + 1) / len(y)], "gain": np.r_[0, gain[idx]]})


def auuc(curve) -> float:
    """Area between the Qini curve and random targeting."""
    random = curve.fraction * curve.gain.iloc[-1]
    return float(np.trapezoid(curve.gain - random, curve.fraction))


def train_uplift(df, warehouse, n_repeats=10) -> dict:
    data = training_table(df, warehouse)
    strata = data.offer + data.treated.astype(str) + data.y.astype(str)
    curves, scores = {}, {"uplift model": [], "highest churn risk": []}
    for seed in range(n_repeats):  # one split is too noisy for ~6,000 assignments
        train, test = train_test_split(data, test_size=0.35, stratify=strata, random_state=seed)
        learners = fit_learners(train)
        uplift, risk = np.zeros(len(test)), np.zeros(len(test))
        for offer, (_, control) in learners.items():
            mask = (test.offer == offer).to_numpy()
            uplift[mask] = predict_uplift(learners, offer, test[mask])
            risk[mask] = control.predict_proba(test[mask][FEATURES])[:, 1]
        for name, score in (("uplift model", uplift), ("highest churn risk", risk)):
            curve = qini_curve(test.y, test.treated, score)
            scores[name].append(auuc(curve))
            curves.setdefault(name, []).append(curve.set_index("fraction").gain)
    ate = data.groupby(["offer", "treated"]).y.mean().unstack()
    return {
        "learners": fit_learners(data),
        "auuc": {k: float(np.mean(v)) for k, v in scores.items()},
        "auuc_std": {k: float(np.std(v)) for k, v in scores.items()},
        "wins": int(sum(a > b for a, b in zip(scores["uplift model"], scores["highest churn risk"]))),
        "repeats": n_repeats,
        "qini": {k: pd.concat(v, axis=1).mean(axis=1).round(2).to_dict() for k, v in curves.items()},
        "average_effect": {o: float(r[False] - r[True]) for o, r in ate.iterrows()},
        "n": len(data),
    }


def recommend(current: pd.DataFrame, bundle, costs: dict[str, float]) -> pd.DataFrame:
    """Best offer per account with expected value, after contact-policy filters.

    `current` needs features plus a `risk` column. Offers whose randomised average
    effect is not clearly positive are never recommended: a T-learner will always
    find some "positive" accounts in pure noise.
    """
    eligible = current[(current.max_severity_3m < 3) & (current.late_6m < 2)
                       & (current.risk >= current.risk.quantile(MIN_RISK_QUANTILE))]
    options = []
    proven = {o: c for o, c in costs.items() if bundle["average_effect"].get(o, 0) >= MIN_AVERAGE_EFFECT}
    for offer, cost in proven.items():
        uplift = predict_uplift(bundle["learners"], offer, eligible)
        uplift = np.minimum(uplift, eligible.risk.to_numpy())  # cannot save more than the risk
        value = uplift * eligible.mrr.to_numpy() * HORIZON_MONTHS * MARGIN - cost
        options.append(pd.DataFrame({"account_id": eligible.account_id, "offer": offer, "cost": cost,
                                     "uplift": uplift, "expected_value": value}))
    best = pd.concat(options).sort_values("expected_value", ascending=False).drop_duplicates("account_id")
    return best[best.expected_value > 0].reset_index(drop=True)


def optimise_budget(options: pd.DataFrame, budget: float) -> pd.DataFrame:
    """Greedy knapsack by value per euro."""
    ranked = options.assign(ratio=options.expected_value / options.cost).sort_values("ratio", ascending=False)
    return ranked[ranked.cost.cumsum() <= budget].drop(columns="ratio")
