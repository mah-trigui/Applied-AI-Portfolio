# Portfolio: applied AI project module
"""Tests for M7 QA rules: detection recall against seeded ground truth."""
import csv, pathlib
import pytest
from m7_site_quality.src.qa_rules import check, load, summary

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def corpus():
    if not (DATA / "sites.csv").exists():
        from m7_site_quality.src.make_sites import build
        build()
    return load(DATA / "sites.csv")


@pytest.fixture(scope="module")
def truth(corpus):
    rows = [l.split(",") for l in
            (DATA / "defect_truth.csv").read_text(encoding="utf-8").splitlines() if l.strip()]
    return {sid: set() for sid, _ in rows}, {sid: d for sid, d in rows}


def test_all_seeded_defects_detected(corpus, truth):
    _, tmap = truth
    findings = check(corpus)
    found = {(f["site_id"], f["rule"]) for f in findings}
    missed = [(sid, d) for sid, d in tmap.items()
              if d != "mixed_datum" and (sid, d) not in found]
    assert not missed, f"missed defects: {missed}"


def test_no_clean_row_flagged_by_row_rules(corpus, truth):
    _, tmap = truth
    findings = check(corpus)
    flagged = {f["site_id"] for f in findings if f["rule"] != "mixed_datum"}
    clean = {r["site_id"] for r in corpus} - set(tmap)
    # duplicates legitimately flag the second row's id (same id as first)
    false_pos = flagged - set(tmap)
    assert not false_pos, f"false positives: {false_pos}"


def test_summary_counts(corpus):
    s = summary(corpus)
    assert s["n_rows"] == 144
    assert s["by_rule"]["null_island"] >= 1
    assert s["n_findings"] == sum(s["by_rule"].values())


def test_mixed_datum_flagged_once(corpus):
    f = [x for x in check(corpus) if x["rule"] == "mixed_datum"]
    assert len(f) == 1 and "NAD83" in f[0]["action"]
