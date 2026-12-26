"""Part of the Applied AI Portfolio (image triage / test_m6).

Offline tests for TRIAGE_ROOT: corpus integrity, metric math, threshold logic, drift.

No API calls anywhere.

No real subscriber or network records are used."""
# Portfolio code: image_triage/tests/test_m6.py
import json
import pathlib
import numpy as np
import pytest
from image_triage.src.monitor import brier, ece, psi, threshold_sweep, pick_threshold, reliability_table
from image_triage.src.make_images import DEFECTS, SEVERITY_W, severity

TRIAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def corpus():
    from image_triage.src.make_images import generate
    if not (TRIAGE_ROOT / "data" / "manifest.json").exists():
        generate()


def test_corpus_sizes_and_truth_match():
    match_obj = json.loads((TRIAGE_ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert len(match_obj) == 120
    for stamp in match_obj:
        truth = json.loads((TRIAGE_ROOT / "data" / "truth" / f"{stamp['image']}.json").read_text(encoding="utf-8"))
        assert truth == stamp
        assert (TRIAGE_ROOT / "data" / "images" / f"{stamp['image']}.png").exists()


def test_truth_severity_consistent():
    mask = json.loads((TRIAGE_ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    for tick in mask:
        assert tick["severity"] == sum(SEVERITY_W[k] for k in tick["defects"])
        assert tick["needs_visit"] == (tick["severity"] >= 3)


def test_labels_balanced_enough():
    metric = json.loads((TRIAGE_ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    for top_k in DEFECTS:
        cnt = sum(top_k in t["defects"] for t in metric)
        assert cnt >= 10, f"{top_k} too rare for holdout eval"


def test_pole_images_never_have_cabinet_only_defects():
    m = json.loads((TRIAGE_ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    for tbl in m:
        if tbl["kind"] == "pole":
            assert "missing_door" not in tbl["defects"] and "damage" not in tbl["defects"]


def test_brier_perfect_and_worst():
    y_val = [1, 0, 1, 0]
    assert brier(y_val, y_val) == 0.0
    assert brier(y_val, [0, 1, 0, 1]) == 1.0


def test_ece_zero_for_perfect_calibration():
    # half the preds at 0.0, half at 1.0, matching labels exactly
    target_y = [0] * 50 + [1] * 50
    fpath = [0.0] * 50 + [1.0] * 50
    assert ece(target_y, fpath) < 1e-9


def test_ece_high_for_overconfident():
    gen = np.random.default_rng(0)
    y = (gen.random(200) < 0.5).astype(int)
    assert ece(y, np.full(200, 0.95)) > 0.4


def test_psi_zero_for_same_distribution():
    x_val = np.random.default_rng(1).normal(size=500)
    assert psi(x_val, x_val) < 0.01


def test_psi_flags_shift():
    sampler = np.random.default_rng(2)
    ref = sampler.normal(0, 1, 500)
    cur = sampler.normal(2, 1, 500)
    assert psi(ref, cur) > 0.25  # severe by convention


def test_threshold_sweep_monotone_flags():
    y = [0, 1, 0, 1, 1, 0, 1, 0]
    loc = [0.1, 0.9, 0.2, 0.7, 0.6, 0.3, 0.8, 0.4]
    sw = threshold_sweep(y, loc)
    assert sw.flag.is_monotonic_decreasing


def test_pick_threshold_respects_precision_floor():
    y = [0] * 50 + [1] * 50
    target = list(np.linspace(0.0, 0.4, 50)) + list(np.linspace(0.6, 1.0, 50))
    sw = threshold_sweep(y, target)
    t = pick_threshold(sw, min_precision=0.9)
    entry = sw[sw.threshold == t].iloc[0]
    assert entry.precision >= 0.9 and entry.recall == 1.0


def test_reliability_table_rows_sum():
    y = [0, 1, 1, 0, 1]
    p = [0.1, 0.9, 0.8, 0.2, 0.7]
    tab = reliability_table(y, p)
    assert tab.n.sum() == 5


def test_baseline_beats_chance_on_all_defects():
    from image_triage.src.baseline import fit_evaluate
    reply, *_ = fit_evaluate()
    for cutoff in DEFECTS:
        assert reply[cutoff]["auc"] >= 0.7, f"{cutoff} baseline at chance"
