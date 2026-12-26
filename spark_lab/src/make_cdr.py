"""Spark Lab workspace module: make_cdr.

Create a large fictitious CDR (call detail record) table for the Spark lab.

Vectorised numpy generation (no Spark needed) so the dataset can be rebuilt
anywhere. Default: 5,000,000 rows in 2025 across five fictional regions.

Schema (fictitious TelcoNova):
  cdr_id, subscriber_id, region, cell_tower, call_type, start_ts, duration_s,
  data_mb, cost_eur, day

No real subscriber or network records are used."""
# Applied AI Portfolio | spark_lab | make_cdr (synthetic TelcoNova data)
import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data"

REGIONS = ["North", "South", "East", "West", "Metro-Central"]
CELLS_PER_REGION = 40
SEED = 13


def generate(n_rows: int = 5_000_000, chunk: int = 1_000_000, seed: int = SEED) -> pd.DataFrame:
    gen = np.random.default_rng(seed)
    parts = []
    done = 0
    while done < n_rows:
        match_obj = min(chunk, n_rows - done)
        region_idx = gen.integers(0, len(REGIONS), match_obj)
        cell = gen.integers(0, CELLS_PER_REGION, match_obj)
        towers = np.array([f"{REGIONS[r][:3].upper()}-{c:03d}" for r, c in zip(region_idx, cell)])
        start = pd.Timestamp("2025-01-01").value + gen.integers(0, 365 * 86_400 * 10**9, match_obj)
        start_ts = pd.DatetimeIndex(pd.to_datetime(start))
        voice = gen.random(match_obj) < 0.7
        duration = np.where(voice, gen.gamma(2.0, 90.0, match_obj), 0.0)
        data_mb = np.where(voice, 0.0, gen.gamma(2.5, 25.0, match_obj))
        parts.append(pd.DataFrame({
            "cdr_id": np.arange(done, done + match_obj, dtype=np.int64),
            "subscriber_id": gen.integers(1, 200_001, match_obj, dtype=np.int64),
            "region": np.array(REGIONS)[region_idx],
            "cell_tower": towers,
            "call_type": np.where(voice, "voice", "data"),
            "start_ts": start_ts.astype("datetime64[us]"),  # microseconds: Spark rejects ns
            "duration_s": np.round(duration, 1),
            "data_mb": np.round(data_mb, 2),
            "cost_eur": np.round(duration / 60 * 0.09 + data_mb * 0.004, 4),
            "day": start_ts.strftime("%Y-%m-%d"),
        }))
        done += match_obj
    return pd.concat(parts, ignore_index=True)


def main(n_rows: int = 5_000_000):
    OUT.mkdir(parents=True, exist_ok=True)
    frame = generate(n_rows)
    fpath = OUT / "cdr.parquet"
    frame.to_parquet(fpath, index=False)
    print(f"wrote {len(frame):,} rows -> {fpath} ({fpath.stat().st_size/1e6:.0f} MB)")


if __name__ == "__main__":
    main()
