# Local run | synthetic 2025 records

[Saved summary](results/bench.json): both engines counted 5,000,000 records,
1,825 region-days (365 days x 5 regions), 5,475 ranked cell rows and 200,000
subscribers. Total simulated revenue rounded to cents: EUR 1,319,799.87.
The generator defines 40 towers per region. The `days` key counts groups.

Recorded wall times: pandas 9.8 s, Spark 51.2 s. These are **not comparable
speed measurements**. Spark also computed revenue shares, collected aggregates
to the driver, exported them via PyArrow and ran additional count actions.
The pandas reference did not export results. Native Spark Parquet writes
failed on Windows; only the small aggregate outputs use PyArrow.

The checks do not establish identical rows, scalability or a crossover point.
This was a local run, not a cluster or Databricks benchmark.
