"""Embedding Features workspace module: ablation.

Ablation: do text embeddings add churn signal beyond numeric features?

Three feature sets, same model (logistic regression), same CV split:
  A numerics only
  B embeddings only (MiniLM ticket text)
  C numerics + embeddings
Reported with ROC-AUC + bootstrap CI on the C-A difference (paired), so the
claim "text adds signal" is statistical, not vibes. Leakage control: the
embedding model is frozen (no training on this data) and the split is by
customer, never by text.

Uses only generated TelcoNova sample data."""
# Portfolio code: embedding_features/src/ablation.py
import csv
import pathlib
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
    with DATA.open(encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    X_num = np.array([[int(r["tenure_months"]), float(r["monthly_charge"]),
                       int(r["support_tickets"])] for r in records])
    y_val = np.array([int(r["churned"]) for r in records])
    texts = [r["ticket"] for r in records]
    return X_num, y_val, texts


def run(seed=42):
    X_num, target_y, texts = load()
    X_emb = np.array(embed(texts))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))

    oof = {}
    for label, X in [("A_numerics", X_num), ("B_embeddings", X_emb),
                    ("C_numerics_plus_embeddings", np.hstack([X_num, X_emb]))]:
        fpath = cross_val_predict(lr(), X, target_y, cv=cv, method="predict_proba")[:, 1]
        oof[label] = fpath

    aucs = {k: round(roc_auc_score(target_y, p), 3) for k, p in oof.items()}

    # paired bootstrap CI on AUC(C) - AUC(A)
    gen = np.random.default_rng(seed)
    diffs = []
    for _ in range(2000):
        idx = gen.integers(0, len(target_y), len(target_y))
        if len(np.unique(target_y[idx])) < 2:
            continue
        diffs.append(roc_auc_score(target_y[idx], oof["C_numerics_plus_embeddings"][idx])
                     - roc_auc_score(target_y[idx], oof["A_numerics"][idx]))
    lower, upper = np.percentile(diffs, [2.5, 97.5])
    payload = dict(auc=aucs, delta_C_minus_A=round(aucs["C_numerics_plus_embeddings"]
                                               - aucs["A_numerics"], 3),
               delta_ci=[round(float(lower), 3), round(float(upper), 3)],
               p_positive=round(float(np.mean(np.array(diffs) > 0)), 3), n=len(target_y))
    (RESULTS / "ablation.json").write_text(__import__("json").dumps(payload, indent=2),
                                           encoding="utf-8")
    print(__import__("json").dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    run()
