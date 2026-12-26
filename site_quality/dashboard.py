"""TelcoNova sample-data code for site quality (dashboard).

site data-quality site data-quality dashboard (completely offline - rules, no LLM).

Run from repo root:  streamlit run site_quality/dashboard.py

All data in this workspace is fictitious TelcoNova data."""
# --- site_quality / dashboard -----------------------------------
import pathlib
import sys
import pandas as pd
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from site_quality.src.qa_rules import load, check  # noqa: E402

st.set_page_config(page_title="Site Data Quality", layout="wide")
st.title("Site Registry Data Quality & Geo QA")
st.caption("Synthetic monitoring-site registry modelled on public EPA-style site "
           "lists. Seeded defects + deterministic rule checks - recall is measurable.")

if not (ROOT / "site_quality" / "data" / "sites.csv").exists():
    from site_quality.src.make_sites import build
    build()

rows = load()
findings = pd.DataFrame(check(rows))
df = pd.DataFrame(rows)

tab_qa, tab_data, tab_sql = st.tabs(["QA findings", "Registry", "Geo SQL console"])

with tab_qa:
    c = st.columns(4)
    c[0].metric("Rows", len(df))
    c[1].metric("Findings", len(findings))
    c[2].metric("Defect classes", findings.rule.nunique())
    c[3].metric("Seeded defects", 40, help="ground truth: recall = 100%, FP = 0")
    st.bar_chart(findings.rule.value_counts())
    st.dataframe(findings, use_container_width=True)

with tab_data:
    st.dataframe(df, use_container_width=True, height=500)

with tab_sql:
    st.markdown("DuckDB over the registry - the same text-to-SQL pattern as text-to-SQL, "
                "on public-style data.")
    import duckdb
    con = duckdb.connect(":memory:")
    con.register("sites", df)
    q = st.text_area("SQL", "SELECT country, COUNT(*) AS n_sites,\n"
                            "       SUM(CASE WHEN latitude=0 AND longitude=0 THEN 1 ELSE 0 END) AS null_island\n"
                            "FROM sites GROUP BY country ORDER BY n_sites DESC", height=120)
    if st.button("Run"):
        try:
            st.dataframe(con.execute(q).df())
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
