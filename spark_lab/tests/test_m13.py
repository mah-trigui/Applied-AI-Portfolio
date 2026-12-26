"""Part of the Applied AI Portfolio (spark lab / test_m13).

Unit checks covering Spark lab (no Spark session, no big data): generator correctness

and pandas-reference logic on a tiny frame.

Uses only generated TelcoNova sample data."""
# Portfolio code: spark_lab/tests/test_m13.py
import numpy as np
import pandas as pd
import pytest

from spark_lab.src.make_cdr import generate


@pytest.fixture(scope="module")
def small():
    return generate(n_rows=5000, chunk=2000, seed=1)


def test_generator_shape_and_dtypes(small):
    assert len(small) == 5000
    assert list(small.columns) == ["cdr_id", "subscriber_id", "region", "cell_tower",
                                   "call_type", "start_ts", "duration_s", "data_mb",
                                   "cost_eur", "day"]
    assert small.cdr_id.is_unique
    assert set(small.region) <= {"North", "South", "East", "West", "Metro-Central"}


def test_voice_data_exclusivity(small):
    val = small[small.call_type == "voice"]
    doc = small[small.call_type == "data"]
    assert (val.data_mb == 0).all()
    assert (doc.duration_s == 0).all()
    assert (small.cost_eur >= 0).all()


def test_deterministic_seed(small):
    # same seed AND same chunking reproduce the dataset exactly (chunk size
    # changes the RNG draw sequence, so it must match too)
    again = generate(n_rows=5000, chunk=2000, seed=1)
    pd.testing.assert_frame_equal(small.reset_index(drop=True), again)


def test_pandas_reference_aggregations(small):
    # the pandas reference used in the benchmark must produce sane aggregates
    daily = small.groupby(["day", "region"]).agg(calls=("cdr_id", "size"),
                                                 revenue_eur=("cost_eur", "sum")).reset_index()
    assert daily.calls.sum() == len(small)
    assert abs(daily.revenue_eur.sum() - small.cost_eur.sum()) < 1e-6
    cell = small.groupby(["day", "region", "cell_tower"])["cost_eur"].sum().reset_index()
    cell["rank"] = cell.groupby(["day", "region"])["cost_eur"].rank(ascending=False, method="first")
    top3 = cell[cell["rank"] <= 3]
    # at most 3 cells per day-region, and every group has >=1
    assert top3.groupby(["day", "region"]).size().max() <= 3
    assert set(map(tuple, cell[["day", "region"]].drop_duplicates().values)) == \
        set(map(tuple, top3[["day", "region"]].drop_duplicates().values))
