# Portfolio: applied AI project module
"""Ground-truth labels for judge calibration.

A small set of (question, answer) pairs labelled by a HUMAN as correct/incorrect.
The LLM judge is only trustworthy once it agrees with these labels; we measure
agreement with Cohen's kappa and per-class accuracy. Labels live in
data/labels.csv and are intentionally tiny (the point is calibration, not scale).

Columns: id, human_correct, note
  id            -> the RAG assistant golden-set question id (answer taken from a RAG assistant result CSV)
  human_correct -> 1/0 as judged by a human reading the answer against the corpus
"""
import json, pathlib
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
LABELS = ROOT / "llm_eval" / "data" / "labels.csv"


def load_labels():
    return pd.read_csv(LABELS)


def agreement(judged_df, labels_df=None):
    """Cohen's kappa + confusion between the judge and human labels."""
    labels_df = load_labels() if labels_df is None else labels_df
    m = judged_df.merge(labels_df[["id", "human_correct"]], on="id", how="inner")
    m = m[m.correct != -1]
    y, h = m.correct.astype(int).tolist(), m.human_correct.astype(int).tolist()
    n = len(m)
    po = sum(int(a == b) for a, b in zip(y, h)) / n
    pe = sum((y.count(v) / n) * (h.count(v) / n) for v in (0, 1))
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    cm = pd.crosstab(pd.Series(h, name="human"), pd.Series(y, name="judge"))
    return dict(n=n, percent_agreement=round(po, 3), cohen_kappa=round(kappa, 3)), cm


if __name__ == "__main__":
    from llm_eval.src.harness import judged_path
    import sys
    variant, split = sys.argv[1], sys.argv[2]
    df = pd.DataFrame([json.loads(l) for l in
                       judged_path(variant, split).read_text(encoding="utf-8").splitlines()])
    stats, cm = agreement(df)
    print(stats)
    print(cm)
