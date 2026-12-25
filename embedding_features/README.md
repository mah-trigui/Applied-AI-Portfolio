# 📉 LLM/Embedding Features for Churn Prediction

Does **text add predictive signal beyond structured features**? A churn model
on 400 synthetic telecom customers (numeric features + one free-text complaint
ticket each), ablation-tested three ways with paired bootstrap statistics.

> ⚠️ Synthetic data (`src/make_churn.py`); the ticket sentiment effect is baked
> in on purpose so the ablation has a ground truth to discover.

## Experiment

| Feature set | Model | ROC-AUC |
|---|---|---|
| A: numerics only (tenure, charge, tickets) | logistic regression, 5-fold CV | 0.770 |
| B: MiniLM ticket embeddings only | same | 0.661 |
| C: numerics + embeddings | same | **0.828** |

**Δ(C−A) = +0.058 AUC, 95% paired bootstrap CI [+0.019, +0.096], P(Δ>0) = 0.998**
— the text carries real signal the numerics miss, and the interval (not just
the point estimate) says so.

## What this demonstrates

1. **Embeddings as ML features** — frozen MiniLM vectors joined to a tabular
   pipeline; the standard "LLM-era feature engineering" pattern.
2. **Ablation with statistics** — three feature sets, same model, same CV
   folds; the C−A difference gets a paired bootstrap CI, not a bare delta.
3. **Leakage control** — frozen embedding model (never trained on this data),
   stratified customer-level splits, out-of-fold predictions for the bootstrap.
4. **Honest negative reading** — embeddings alone (B) are weaker than
   numerics: text features *complement*, they don't replace tabular data.

## Usage

```bash
python -m embedding_features.src.make_churn   # dataset (no API)
python -m embedding_features.src.ablation     # ablation + bootstrap (local models, no API)
pytest embedding_features/tests -q            # 4 tests
```

## CV description

> **Embedding features for churn prediction (POC)** — Ablation study on 400
> synthetic customers: MiniLM complaint-ticket embeddings added to a tabular
> churn model lift ROC-AUC from 0.770 to 0.828 (paired bootstrap 95% CI
> [+0.019, +0.096]); frozen-encoder, leakage-aware CV design; embeddings-only
> baseline shows text complements rather than replaces structured features.
> Keywords: embeddings, feature engineering, churn prediction, ablation,
> bootstrap CIs, leakage control, scikit-learn.

## Screenshot

![Churn ablation: numeric vs embeddings vs both](screenshots/01_ablation.png)

