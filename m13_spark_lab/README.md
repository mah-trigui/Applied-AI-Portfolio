# Local PySpark and pandas ETL

Five million synthetic call-detail records for a fictional operator. Compute
daily regional KPIs, top three cells by revenue per region-day using a window
function, and subscriber aggregates. Compare summary totals, not row equality.

With Java 17 and `pip install pyspark==3.5.1 pyarrow`:

```text
python -m m13_spark_lab.src.make_cdr
python -m m13_spark_lab.src.spark_etl
```

The default run needs sufficient local memory for the full pandas frame.
See [local results](RESULTS.md) and the separate [unexecuted Databricks
exercise](databricks_notebook.md).
