# 🌍 Site Registry Data Quality & Geo QA

A data-quality pipeline over a **synthetic monitoring-site registry** modelled
on the defect patterns of public EPA-style site lists: 144 rows with **40
seeded defects and stored ground truth**, so detection **recall and false
positives are measured, not claimed**.

> ⚠️ Generated data (`src/make_sites.py`), seeded. Defect families mirror what
> real public site registries actually contain.

## Defect families (seeded on purpose)

| Rule | Example | Severity |
|---|---|---|
| `null_island` | coordinates (0,0) placeholder | high |
| `swapped_coords` | longitude stored in the latitude column (\|lat\|>90) | high |
| `duplicate_id` | same site id twice with conflicting elevation | high |
| `negative_elevation` | -300 m field error | medium |
| `future_date` | install year 2030-2060 | medium |
| `missing_name` | empty required field | low |
| `mixed_datum` | WGS84 rows joined against NAD83 rows | medium (table-level) |

## Design decisions

1. **Deterministic rules before LLMs** — every defect here is a predicate;
   an LLM would add cost and variance where `lat == 0 and lon == 0` is exact.
   The LLM's place in this pipeline is explaining findings and drafting fix
   SQL, not detecting them.
2. **Ground truth makes QA testable** — the generator records every seeded
   defect; the test suite asserts **recall = 100%, false positives = 0** and
   fails if a rule change breaks either.
3. **Geo reasoning as SQL** — the dashboard ships a DuckDB console over the
   registry (null-island counts per country, coordinate sanity aggregates):
   the same text-to-SQL pattern as M4 on public-style data.

## Results (measured)

- 40/40 seeded defects detected (recall 1.00), 0 false positives — enforced by
  `tests/test_m7.py` (4/4 passing).
- Findings by rule: null_island 12, missing_name 8, negative_elevation 7,
  swapped_coords 6, duplicate_id 4, future_date 3, mixed_datum 1.

## Usage

```bash
python -m m7_site_quality.src.make_sites   # corpus + defect truth (no API)
python -m m7_site_quality.src.qa_rules     # findings summary (no API)
pytest m7_site_quality/tests -q            # recall/FP tests (no API)
streamlit run m7_site_quality/dashboard.py # dashboard, port 8503
```

## CV description

> **Site master-data quality & geo QA (POC)** — Detection pipeline for
> registry defects (null-island coordinates, swapped lat/lon, duplicate keys,
> impossible values, mixed datums) with seeded ground truth: 100% recall and
> zero false positives enforced by tests; Streamlit QA dashboard with a DuckDB
> geo-SQL console.
> Keywords: data quality, geospatial QA, DuckDB, data profiling, regression
> testing, Streamlit.
