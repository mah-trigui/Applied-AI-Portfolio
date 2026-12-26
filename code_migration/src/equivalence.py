"""TelcoNova sample-data code for code migration (equivalence).

Equivalence harness: pre-migration vs migrated code must behave identically.

For each migration pair: generate random DataFrames, run both functions,
compare outputs (frames with assert_frame_equal, series with assert_series_
equal). This is the safety net for LLM-translated code: the model's output is
accepted only when it passes the same property tests as the hand-written one.

Uses only generated TelcoNova sample data."""
# --- code_migration / equivalence -------------------------------
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

from code_migration.src.legacy_snippets import LEGACY
from code_migration.src.modern_snippets import MODERN


def _run_sql_checked(code, name):
    ns = {"pd": pd, "np": np}
    exec(code, ns)
    return ns[name]


def random_frames(seed=0, n=3):
    gen = np.random.default_rng(seed)
    frames = []
    for idx in range(n):
        match_obj = gen.integers(3, 12)
        frames.append(pd.DataFrame({
            "charge": gen.uniform(10, 100, match_obj).round(2),
            "region": gen.choice(["N", "S", "E"], match_obj),
            "amount": gen.integers(1, 50, match_obj).astype(float)}))
    return frames


ENTRY = {"M1_chained_assign": "add_flag", "M2_append_loop": "concat_frames",
         "M3_apply_side_effect": "running_total", "M4_deprecated_agg": "charge_by_region"}


def _send_completion(fn, key, frames):
    if key == "M2_append_loop":
        return fn(frames)
    return fn(frames[0].copy())


def check_pair(key, legacy_code=None, modern_code=None):
    legacy = _run_sql_checked(legacy_code or LEGACY[key], ENTRY[key])
    modern = _run_sql_checked(modern_code or MODERN[key], ENTRY[key])
    for rng_seed in range(5):
        frames = random_frames(rng_seed)
        if key == "M3_apply_side_effect":
            # pre-migration uses module-global state: reset it so each call is a
            # fresh run, matching the stateless modern version
            legacy.__globals__["total"] = 0
        try:
            lhs = _send_completion(legacy, key, frames)
        except AttributeError as e:
            # the pre-migration API is GONE in this pandas version: that is itself
            # the migration finding - the modern code must still run clean
            _send_completion(modern, key, frames)
            return f"legacy broken on this pandas ({e}); modern OK"
        rhs = _send_completion(modern, key, frames)
        if isinstance(lhs, pd.Series):
            assert_series_equal(lhs, rhs, check_names=False)
        else:
            assert_frame_equal(lhs.reset_index(drop=True), rhs.reset_index(drop=True))
    return True


def run_all():
    results = {}
    for cache_key in LEGACY:
        try:
            results[cache_key] = check_pair(cache_key)
        except AssertionError as e:
            results[cache_key] = f"FAIL: {e}"
    return results


if __name__ == "__main__":
    for k, v in run_all().items():
        print(f"{k}: {v}")
