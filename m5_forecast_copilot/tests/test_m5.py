# Portfolio: applied AI project module
"""Tests for M5 tools and agent guardrails (no API calls)."""
import pathlib
import pytest
from m5_forecast_copilot.src.tools import (forecast_accuracy, estimate_hours,
                                           capacity_gap, top_delay_reasons, TOOLS)
from m5_forecast_copilot.src.agent import _parse, _numbers_grounded

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "planning_history.csv"


@pytest.fixture(scope="module", autouse=True)
def history():
    if not DATA.exists():
        from m5_forecast_copilot.src.make_history import build
        build()


def test_forecast_accuracy_region():
    r = forecast_accuracy(region="North")
    assert "mape_spans" in r and r["n"] == 12


def test_forecast_accuracy_bias_positive():
    # the generator bakes in optimism bias; the tool must surface it
    r = forecast_accuracy()
    assert r["mean_hours_bias"] > 0


def test_estimate_hours_brackets():
    r = estimate_hours(spans=50, region="South")
    assert r["est_hours_low"] <= r["est_hours_mid"] <= r["est_hours_high"]


def test_estimate_hours_rejects_bad_input():
    assert "error" in estimate_hours(spans=-5)
    assert "error" in estimate_hours(spans=999999)


def test_capacity_gap_known_month():
    r = capacity_gap("North", "2025-03")
    assert "gap_hours" in r and r["crews"] >= 2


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
    ok, _ = _numbers_grounded("MAPE was 12% over 3.5 months in 2025", seen)
    assert ok
    ok, bad = _numbers_grounded("MAPE was 99%", seen)
    assert not ok and bad == "99"


def test_all_tools_registered():
    assert set(TOOLS) == {"forecast_accuracy", "estimate_hours", "capacity_gap",
                          "top_delay_reasons"}
