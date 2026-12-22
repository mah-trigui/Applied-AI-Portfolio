# Portfolio: applied AI project module
"""Offline tests for M6: corpus integrity, metric math, threshold logic, drift.
No API calls anywhere.
"""
import json, pathlib
import numpy as np
import pytest
from m6_image_triage.src.monitor import brier, ece, psi, threshold_sweep, pick_threshold, reliability_table
from m6_image_triage.src.make_images import DEFECTS, SEVERITY_W, severity

M6 = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def corpus():
    from m6_image_triage.src.make_images import generate
    if not (M6 / "data" / "manifest.json").exists():
        generate()


def test_corpus_sizes_and_truth_match():
    m = json.loads((M6 / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert len(m) == 120
    for t in m:
        truth = json.loads((M6 / "data" / "truth" / f"{t['image']}.json").read_text(encoding="utf-8"))
        assert truth == t
        assert (M6 / "data" / "images" / f"{t['image']}.png").exists()


def test_truth_severity_consistent():
    m = json.loads((M6 / "data" / "manifest.json").read_text(encoding="utf-8"))
    for t in m:
        assert t["severity"] == sum(SEVERITY_W[k] for k in t["defects"])
        assert t["needs_visit"] == (t["severity"] >= 3)


def test_labels_balanced_enough():
    m = json.loads((M6 / "data" / "manifest.json").read_text(encoding="utf-8"))
    for k in DEFECTS:
        n = sum(k in t["defects"] for t in m)
        assert n >= 10, f"{k} too rare for holdout eval"


def test_pole_images_never_have_cabinet_only_defects():
    m = json.loads((M6 / "data" / "manifest.json").read_text(encoding="utf-8"))
    for t in m:
        if t["kind"] == "pole":
            assert "missing_door" not in t["defects"] and "damage" not in t["defects"]


def test_brier_perfect_and_worst():
    y = [1, 0, 1, 0]
    assert brier(y, y) == 0.0
    assert brier(y, [0, 1, 0, 1]) == 1.0


def test_ece_zero_for_perfect_calibration():
    # half the preds at 0.0, half at 1.0, matching labels exactly
    y = [0] * 50 + [1] * 50
    p = [0.0] * 50 + [1.0] * 50
    assert ece(y, p) < 1e-9


def test_ece_high_for_overconfident():
    rng = np.random.default_rng(0)
    y = (rng.random(200) < 0.5).astype(int)
    assert ece(y, np.full(200, 0.95)) > 0.4


def test_psi_zero_for_same_distribution():
    x = np.random.default_rng(1).normal(size=500)
    assert psi(x, x) < 0.01


def test_psi_flags_shift():
    rng = np.random.default_rng(2)
    ref = rng.normal(0, 1, 500)
    cur = rng.normal(2, 1, 500)
    assert psi(ref, cur) > 0.25  # severe by convention


def test_threshold_sweep_monotone_flags():
    y = [0, 1, 0, 1, 1, 0, 1, 0]
    p = [0.1, 0.9, 0.2, 0.7, 0.6, 0.3, 0.8, 0.4]
    sw = threshold_sweep(y, p)
    assert sw.flag.is_monotonic_decreasing


def test_pick_threshold_respects_precision_floor():
    y = [0] * 50 + [1] * 50
    p = list(np.linspace(0.0, 0.4, 50)) + list(np.linspace(0.6, 1.0, 50))
    sw = threshold_sweep(y, p)
    t = pick_threshold(sw, min_precision=0.9)
    row = sw[sw.threshold == t].iloc[0]
    assert row.precision >= 0.9 and row.recall == 1.0


def test_reliability_table_rows_sum():
    y = [0, 1, 1, 0, 1]
    p = [0.1, 0.9, 0.8, 0.2, 0.7]
    tab = reliability_table(y, p)
    assert tab.n.sum() == 5


def test_baseline_beats_chance_on_all_defects():
    from m6_image_triage.src.baseline import fit_evaluate
    res, *_ = fit_evaluate()
    for k in DEFECTS:
        assert res[k]["auc"] >= 0.7, f"{k} baseline at chance"
