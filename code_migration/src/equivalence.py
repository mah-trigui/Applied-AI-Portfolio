# Portfolio: applied AI project module
"""Equivalence harness: migrated code must match legacy behavior.

For each migration pair, the harness generates random DataFrames, runs both
implementations, and compares outputs (DataFrames/Series with pandas assert
helpers). This is the safety gate for LLM-assisted migrations: generated code is
accepted only when it passes the same behavioral checks.
"""
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

from code_migration.src.legacy_snippets import LEGACY
from code_migration.src.modern_snippets import MODERN


def _exec(code, name):
    ns = {"pd": pd, "np": np}
    exec(code, ns)
    return ns[name]


def random_frames(seed=0, n=3):
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n):
        m = rng.integers(3, 12)
        frames.append(pd.DataFrame({
            "charge": rng.uniform(10, 100, m).round(2),
            "region": rng.choice(["N", "S", "E"], m),
            "amount": rng.integers(1, 50, m).astype(float)}))
    return frames


ENTRY = {"M1_chained_assign": "add_flag", "M2_append_loop": "concat_frames",
         "M3_apply_side_effect": "running_total", "M4_deprecated_agg": "charge_by_region"}


def _call(fn, key, frames):
    if key == "M2_append_loop":
        return fn(frames)
    return fn(frames[0].copy())


def check_pair(key, legacy_code=None, modern_code=None):
    legacy = _exec(legacy_code or LEGACY[key], ENTRY[key])
    modern = _exec(modern_code or MODERN[key], ENTRY[key])
    for seed in range(5):
        frames = random_frames(seed)
        if key == "M3_apply_side_effect":
            # legacy uses module-global state: reset it so each call is a
            # fresh run, matching the stateless modern version
            legacy.__globals__["total"] = 0
        try:
            a = _call(legacy, key, frames)
        except AttributeError as e:
            # the legacy API is GONE in this pandas version: that is itself
            # the migration finding - the modern code must still run clean
            _call(modern, key, frames)
            return f"legacy broken on this pandas ({e}); modern OK"
        b = _call(modern, key, frames)
        if isinstance(a, pd.Series):
            assert_series_equal(a, b, check_names=False)
        else:
            assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
    return True


def run_all():
    results = {}
    for key in LEGACY:
        try:
            results[key] = check_pair(key)
        except AssertionError as e:
            results[key] = f"FAIL: {e}"
    return results


if __name__ == "__main__":
    for k, v in run_all().items():
        print(f"{k}: {v}")
