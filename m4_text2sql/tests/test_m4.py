# Portfolio: applied AI project module
"""Tests for the text-to-SQL agent's guardrails and plumbing (no API calls)."""
import json
import duckdb
import pytest
from m4_text2sql.src.agent import guard, _clean_sql, relevant_tables, DB


@pytest.fixture(scope="module", autouse=True)
def db():
    if not DB.exists():
        from m4_text2sql.src.make_db import build
        build()


def test_guard_allows_plain_select():
    ok, _ = guard("SELECT COUNT(*) FROM sites WHERE region='North'")
    assert ok


def test_guard_allows_cte():
    ok, _ = guard("WITH x AS (SELECT * FROM sites) SELECT COUNT(*) FROM x")
    assert ok


@pytest.mark.parametrize("sql", [
    "DROP TABLE sites",
    "DELETE FROM sites",
    "UPDATE sites SET region='X'",
    "INSERT INTO sites VALUES ('a','b','c','d','e','f',1,1,0,0,'2020-01-01')",
    "SELECT 1; DROP TABLE sites",           # stacked injection
    "SELECT * FROM sites; DELETE FROM sites",
    "INSTALL httpfs",
    "PRAGMA database_list",
    "COPY sites TO 'x.csv'",
])
def test_guard_blocks_dangerous(sql):
    ok, why = guard(sql)
    assert not ok and why


def test_clean_sql_extracts_block():
    assert _clean_sql("Here you go:\n```sql\nSELECT 1;\n```\nEnjoy!") == "SELECT 1"


def test_clean_sql_strips_trailing_semicolon():
    assert _clean_sql("SELECT 1;") == "SELECT 1"


def test_relevant_tables_picks_incidents_for_mttr():
    t = relevant_tables("What is the average MTTR for critical incidents?")
    assert "incidents" in t


def test_relevant_tables_picks_kpi_for_churn():
    t = relevant_tables("Which region has the highest churn rate?")
    assert "kpi_monthly" in t


def test_db_read_only_rejects_writes():
    con = duckdb.connect(str(DB), read_only=True)
    with pytest.raises(duckdb.Error):
        con.execute("DROP TABLE sites")
    con.close()


def test_golden_sql_all_execute():
    qs = [json.loads(l) for l in
          (DB.parent / "golden_sql.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    con = duckdb.connect(str(DB), read_only=True)
    for q in qs:
        con.execute(q["gold_sql"]).fetchall()
    con.close()
