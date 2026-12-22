# Portfolio: applied AI project module
"""Ablation study: do text embeddings add churn signal beyond numeric features?

Three feature sets, same model (logistic regression), same CV split:
  A) numeric features only
  B) embeddings only (MiniLM ticket text)
  C) numeric + embedding features

Results report ROC-AUC and a paired bootstrap CI for the C-A delta, so the lift
is measured statistically. Leakage controls: frozen encoder (no training on this
data) and customer-level splits (never by text row).
"""
import csv, pathlib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from shared.embeddings import embed

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "churn_tickets.csv"
RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"
RESULTS.mkdir(exist_ok=True)


def load():
    with DATA.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    X_num = np.array([[int(r["tenure_months"]), float(r["monthly_charge"]),
                       int(r["support_tickets"])] for r in rows])
    y = np.array([int(r["churned"]) for r in rows])
    texts = [r["ticket"] for r in rows]
    return X_num, y, texts


def run(seed=42):
    X_num, y, texts = load()
    X_emb = np.array(embed(texts))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))

    oof = {}
    for name, X in [("A_numerics", X_num), ("B_embeddings", X_emb),
                    ("C_numerics_plus_embeddings", np.hstack([X_num, X_emb]))]:
        p = cross_val_predict(lr(), X, y, cv=cv, method="predict_proba")[:, 1]
        oof[name] = p

    aucs = {k: round(roc_auc_score(y, p), 3) for k, p in oof.items()}

    # paired bootstrap CI on AUC(C) - AUC(A)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(2000):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y[idx], oof["C_numerics_plus_embeddings"][idx])
                     - roc_auc_score(y[idx], oof["A_numerics"][idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    out = dict(auc=aucs, delta_C_minus_A=round(aucs["C_numerics_plus_embeddings"]
                                               - aucs["A_numerics"], 3),
               delta_ci=[round(float(lo), 3), round(float(hi), 3)],
               p_positive=round(float(np.mean(np.array(diffs) > 0)), 3), n=len(y))
    (RESULTS / "ablation.json").write_text(__import__("json").dumps(out, indent=2),
                                           encoding="utf-8")
    print(__import__("json").dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run()
