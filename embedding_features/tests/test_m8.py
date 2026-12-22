# Portfolio: applied AI project module
"""Tests for M8: dataset sanity, leakage control, ablation plumbing (no API)."""
import csv, pathlib
import pytest
from embedding_features.src.ablation import load

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "churn_tickets.csv"


@pytest.fixture(scope="module", autouse=True)
def dataset():
    if not DATA.exists():
        from embedding_features.src.make_churn import build
        build()


def test_dataset_shape():
    with DATA.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 400
    assert set(rows[0]) == {"customer_id", "tenure_months", "monthly_charge",
                            "support_tickets", "churned", "ticket"}


def test_churn_balanced_enough():
    _, y, _ = load()
    assert 0.25 < y.mean() < 0.75


def test_ticket_text_correlates_with_churn():
    # the generator's hidden sentiment effect must exist in the data,
    # otherwise the ablation has nothing to find
    with DATA.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    neg = sum(1 for r in rows if "Unacceptable" in r["ticket"] or "Furious" in r["ticket"]
              or "scam" in r["ticket"])
    neg_churn = sum(1 for r in rows if ("Unacceptable" in r["ticket"] or "Furious" in r["ticket"]
                                        or "scam" in r["ticket"]) and r["churned"] == "1")
    assert neg > 20 and neg_churn / neg > 0.5


def test_load_shapes():
    X, y, texts = load()
    assert X.shape == (400, 3) and y.shape == (400,) and len(texts) == 400
