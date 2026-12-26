# Applied AI Portfolio | finetune | test_m14 (synthetic TelcoNova data)

from pathlib import Path
import pytest

from finetune.src.make_dataset import gold_summary
from finetune.src.score import evaluate, split


def test_adverse_driver_direction():
    entry = dict(tenure_months=85, monthly_charges=40, complaints_90d=0, outage_minutes_90d=0,
               late_payments_180d=0, data_used_gb=30, contract_days_left=480, churn_score=0.25)
    assert "DRIVER: none significant" in gold_summary(entry)
    assert "short tenure" in gold_summary(dict(entry, tenure_months=2))
    assert "only 4 days" in gold_summary(dict(entry, contract_days_left=4))


def test_held_out_predictions_must_match_fields_and_cover_all_rows():
    train, test = split(Path(__file__).resolve().parents[1] / "dataset.jsonl")
    assert not {r["input"] for r in train}.intersection(r["input"] for r in test)
    preds = [{"input": r["input"], "pred": r["output"]} for r in test]
    preds[0]["pred"] = preds[0]["pred"].splitlines()[0] + "\nDRIVER: wrong\nACTION: wrong"
    assert evaluate(test, preds)["correct"] == 299
    with pytest.raises(ValueError):
        evaluate(test, preds[1:] + [preds[1]])
