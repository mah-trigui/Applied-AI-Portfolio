# Databricks Free Edition exercise — TelcoNova CDR lab (not run)

Use the command below to create a synthetic sample. Upload only that file to a
Unity Catalog volume in a personal workspace. Replace the example path with
its actual volume path. Use a writable demo schema with a fresh table name.

```python
# Cell 1 — read the small CDR sample (upload cdr_small.parquet first)
cdr = spark.read.parquet("/Volumes/catalog/schema/volume/cdr_small.parquet")
display(cdr)

# Cell 2 — region-day aggregates
from pyspark.sql import functions as F
daily = (cdr.groupBy("day", "region")
            .agg(F.count("*").alias("calls"),
                 F.sum("duration_s").alias("voice_seconds"),
                 F.sum("data_mb").alias("data_mb"),
                 F.sum("cost_eur").alias("revenue_eur"),
                 F.countDistinct("subscriber_id").alias("unique_subs")))
display(daily.orderBy("day", "region"))

# Cell 3 — top cells by revenue (window function)
from pyspark.sql.window import Window
w = Window.partitionBy("day", "region").orderBy(F.desc("rev"))
cell_rev = cdr.groupBy("day", "region", "cell_tower").agg(F.sum("cost_eur").alias("rev"))
top = (cell_rev.withColumn("rank", F.row_number().over(w))
                .filter("rank <= 3"))
display(top)

# Cell 4 — SQL interface (Databricks-style)
cdr.createOrReplaceTempView("cdr")
display(spark.sql("""
  SELECT region, call_type,
         COUNT(*) AS calls,
         SUM(cost_eur) AS revenue_eur,
         AVG(SUM(cost_eur)) OVER (PARTITION BY region) AS region_avg_revenue
  FROM cdr GROUP BY region, call_type ORDER BY region, call_type
"""))

# Cell 5 — upsert daily summaries, then rerun to check idempotence
daily.createOrReplaceTempView("telconova_batch")
spark.sql("""CREATE TABLE IF NOT EXISTS telconova_demo_daily USING DELTA
             AS SELECT * FROM telconova_batch WHERE false""")
spark.sql("""MERGE INTO telconova_demo_daily AS t USING telconova_batch AS s
             ON t.day = s.day AND t.region = s.region
             WHEN MATCHED THEN UPDATE SET *
             WHEN NOT MATCHED THEN INSERT *""")
assert spark.table("telconova_demo_daily").count() == daily.count()
display(spark.sql("DESCRIBE HISTORY telconova_demo_daily"))
```

To create `cdr_small.parquet` locally (100k rows, uploads fast):

```bash
python -c "from m13_spark_lab.src.make_cdr import generate; generate(100000).to_parquet('cdr_small.parquet')"
```
