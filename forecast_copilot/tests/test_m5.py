"""TelcoNova sample-data code for forecast copilot (test_m5).

Checks covering forecast copilot tools and agent guardrails (without network calls).

All data in this workspace is fictitious TelcoNova data."""
# Applied AI Portfolio | forecast_copilot | test_m5 (synthetic TelcoNova data)
import pathlib
import pytest
from forecast_copilot.src.tools import (forecast_accuracy, estimate_hours,
                                           capacity_gap, top_delay_reasons, TOOLS)
from forecast_copilot.src.agent import _parse, _numbers_grounded

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "planning_history.csv"


@pytest.fixture(scope="module", autouse=True)
def history():
    if not DATA.exists():
        from forecast_copilot.src.make_history import build
        build()


def test_forecast_accuracy_region():
    got = forecast_accuracy(region="North")
    assert "mape_spans" in got and got["n"] == 12


def test_forecast_accuracy_bias_positive():
    # the generator bakes in optimism bias; the tool must surface it
    hit = forecast_accuracy()
    assert hit["mean_hours_bias"] > 0


def test_estimate_hours_brackets():
    res_obj = estimate_hours(spans=50, region="South")
    assert res_obj["est_hours_low"] <= res_obj["est_hours_mid"] <= res_obj["est_hours_high"]


def test_estimate_hours_rejects_bad_input():
    assert "error" in estimate_hours(spans=-5)
    assert "error" in estimate_hours(spans=999999)


def test_capacity_gap_known_month():
    rec = capacity_gap("North", "2025-03")
    assert "gap_hours" in rec and rec["crews"] >= 2


def test_capacity_gap_unknown():
    assert "error" in capacity_gap("Nowhere", "2025-13")


def test_top_delay_reasons_sorted():
    r = top_delay_reasons()
    counts = [c for _, c in r["counts"]]
    assert counts == sorted(counts, reverse=True)


def test_parse_json_object():
    assert _parse('{"tool": "x", "args": {}}')["tool"] == "x"
    assert _parse("not json") is None
    assert _parse('{"broken": ') is None


def test_numbers_grounded():
    seen = {"12", "3.5", "2025"}
    passed, _ = _numbers_grounded("MAPE was 12% over 3.5 months in 2025", seen)
    assert passed
    passed, bad = _numbers_grounded("MAPE was 99%", seen)
    assert not passed and bad == "99"


def test_all_tools_registered():
    assert set(TOOLS) == {"forecast_accuracy", "estimate_hours", "capacity_gap",
                          "top_delay_reasons"}
