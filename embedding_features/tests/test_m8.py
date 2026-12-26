"""Part of the Applied AI Portfolio (embedding features / test_m8).

Checks covering embedding features: dataset sanity, leakage control, ablation plumbing (no API).

All data in this workspace is fictitious TelcoNova data."""
# Applied AI Portfolio | embedding_features | test_m8 (synthetic TelcoNova data)
import csv
import pathlib
import pytest
from embedding_features.src.ablation import load

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "churn_tickets.csv"


@pytest.fixture(scope="module", autouse=True)
def dataset():
    if not DATA.exists():
        from embedding_features.src.make_churn import build
        build()


def test_dataset_shape():
    with DATA.open(encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    assert len(records) == 400
    assert set(records[0]) == {"customer_id", "tenure_months", "monthly_charge",
                            "support_tickets", "churned", "ticket"}


def test_churn_balanced_enough():
    _, y_val, _ = load()
    assert 0.25 < y_val.mean() < 0.75


def test_ticket_text_correlates_with_churn():
    # the generator's hidden sentiment effect must exist in the data,
    # otherwise the ablation has nothing to find
    with DATA.open(encoding="utf-8") as fh:
        entries = list(csv.DictReader(fh))
    neg = sum(1 for r in entries if "Unacceptable" in r["ticket"] or "Furious" in r["ticket"]
              or "scam" in r["ticket"])
    neg_churn = sum(1 for r in entries if ("Unacceptable" in r["ticket"] or "Furious" in r["ticket"]
                                        or "scam" in r["ticket"]) and r["churned"] == "1")
    assert neg > 20 and neg_churn / neg > 0.5


def test_load_shapes():
    X, target_y, texts = load()
    assert X.shape == (400, 3) and target_y.shape == (400,) and len(texts) == 400
