"""Spark ETL over the synthetic CDR table: aggregations, window function,
local PyArrow export and summary checks against a pandas reference.
Timings cover different work; see RESULTS.md.

Run:
    python -m m13_spark_lab.src.spark_etl [--rows N]
"""
import argparse, os, pathlib, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Windows: Spark's Hadoop shell needs HADOOP_HOME with winutils.exe (dev-only).
_WINUTILS = pathlib.Path(os.environ.get("LOCALAPPDATA", "")) / "hadoop"
if os.name == "nt" and (_WINUTILS / "bin" / "winutils.exe").exists():
    os.environ.setdefault("HADOOP_HOME", str(_WINUTILS))
    os.environ.setdefault("hadoop.home.dir", str(_WINUTILS))

DATA = ROOT / "data"
RESULTS = ROOT / "results"


def run_spark(n_rows_limit=None):
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    from pyspark.sql.window import Window

    spark = (SparkSession.builder.appName("telconova-cdr-lab")
             .master("local[*]").config("spark.sql.shuffle.partitions", "8")
             .config("spark.ui.enabled", "false")
             # keep shuffle temp files inside the project (Windows temp-dir
             # cleanup races can delete block files mid-job)
             .config("spark.local.dir", str(ROOT / ".sparktmp"))
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    t0 = time.time()
    df = spark.read.parquet(str(DATA / "cdr.parquet"))
    if n_rows_limit:
        df = df.limit(n_rows_limit)

    # 1) region-day aggregates
    daily = (df.groupBy("day", "region")
               .agg(F.count("*").alias("calls"),
                    F.sum("duration_s").alias("voice_seconds"),
                    F.sum("data_mb").alias("data_mb"),
                    F.sum("cost_eur").alias("revenue_eur"),
                    F.countDistinct("subscriber_id").alias("unique_subs"),
                    F.countDistinct("cell_tower").alias("active_cells"))
               .orderBy("day", "region"))

    # 2) highest-revenue cells per region per day + share of region revenue
    w = Window.partitionBy("day", "region").orderBy(F.desc("revenue_eur"))
    cell_rev = (df.groupBy("day", "region", "cell_tower")
                  .agg(F.sum("cost_eur").alias("revenue_eur")))
    top_cells = (cell_rev.withColumn("rank", F.row_number().over(w))
                           .withColumn("region_revenue", F.sum("revenue_eur").over(
                               Window.partitionBy("day", "region")))
                           .withColumn("revenue_share", F.col("revenue_eur") / F.col("region_revenue"))
                           .filter(F.col("rank") <= 3))

    # 3) subscriber-level rollup (heavy shuffle)
    subs = (df.groupBy("subscriber_id")
              .agg(F.count("*").alias("calls"),
                   F.sum("cost_eur").alias("revenue_eur"),
                   F.countDistinct("day").alias("active_days")))

    RESULTS.mkdir(parents=True, exist_ok=True)
    # Aggregates are small -> collect and write with pyarrow. On some Windows
    # setups Spark's native Hadoop writer fails (winutils/NativeIO); the
    # Spark timing includes collection, export and the subsequent count actions.
    OUT = ROOT / "data_pandas"
    OUT.mkdir(exist_ok=True)
    daily.toPandas().to_parquet(OUT / "daily_region.parquet", index=False)
    top_cells.toPandas().to_parquet(OUT / "top_cells.parquet", index=False)
    subs.toPandas().to_parquet(OUT / "subscribers.parquet", index=False)

    out = dict(
        rows=df.count(),
        days=daily.count(),
        top_cells=top_cells.count(),
        subscribers=subs.count(),
        total_revenue=round(df.agg(F.sum("cost_eur")).collect()[0][0], 2),
        elapsed_s=round(time.time() - t0, 1),
    )
    spark.stop()
    return out


def run_pandas(n_rows_limit=None):
    import pandas as pd
    t0 = time.time()
    df = pd.read_parquet(DATA / "cdr.parquet")
    if n_rows_limit:
        df = df.head(n_rows_limit)
    daily = (df.groupby(["day", "region"])
               .agg(calls=("cdr_id", "size"), voice_seconds=("duration_s", "sum"),
                    data_mb=("data_mb", "sum"), revenue_eur=("cost_eur", "sum"),
                    unique_subs=("subscriber_id", "nunique"),
                    active_cells=("cell_tower", "nunique")).reset_index())
    cell_rev = (df.groupby(["day", "region", "cell_tower"])["cost_eur"].sum().reset_index())
    cell_rev["rank"] = (cell_rev.groupby(["day", "region"])["cost_eur"]
                        .rank(ascending=False, method="first"))
    top_cells = cell_rev[cell_rev["rank"] <= 3]
    subs = (df.groupby("subscriber_id")
              .agg(calls=("cdr_id", "size"), revenue_eur=("cost_eur", "sum"),
                   active_days=("day", "nunique")).reset_index())
    return dict(rows=len(df), days=len(daily), top_cells=len(top_cells),
                subscribers=len(subs), total_revenue=round(df.cost_eur.sum(), 2),
                elapsed_s=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=None)
    a = ap.parse_args()
    import json
    res = {"spark": run_spark(a.rows), "pandas": run_pandas(a.rows)}
    for key in ("rows", "days", "top_cells", "subscribers", "total_revenue"):
        if res["spark"][key] != res["pandas"][key]:
            raise ValueError(f"Summary mismatch for {key}: {res}")
    print(json.dumps(res, indent=2))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "bench.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"saved -> {RESULTS/'bench.json'}")


if __name__ == "__main__":
    main()
