"""Site Quality workspace module: test_m7.

Checks covering site data-quality QA rules: detection recall against seeded reference labels.

All data in this workspace is fictitious TelcoNova data."""
# Portfolio code: site_quality/tests/test_m7.py
import csv
import pathlib
import pytest
from site_quality.src.qa_rules import check, load, summary

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def corpus():
    if not (DATA / "sites.csv").exists():
        from site_quality.src.make_sites import build
        build()
    return load(DATA / "sites.csv")


@pytest.fixture(scope="module")
def truth(corpus):
    records = [l.split(",") for l in
            (DATA / "defect_truth.csv").read_text(encoding="utf-8").splitlines() if l.strip()]
    return {sid: set() for sid, _ in records}, {sid: d for sid, d in records}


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
    txt = summary(corpus)
    assert txt["n_rows"] == 144
    assert txt["by_rule"]["null_island"] >= 1
    assert txt["n_findings"] == sum(txt["by_rule"].values())


def test_mixed_datum_flagged_once(corpus):
    handle = [x for x in check(corpus) if x["rule"] == "mixed_datum"]
    assert len(handle) == 1 and "NAD83" in handle[0]["action"]
