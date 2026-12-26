"""Text2Sql workspace module: test_m4.

Checks covering the text-to-SQL agent's guardrails and plumbing (without network calls).

Uses only generated TelcoNova sample data."""
# Portfolio code: text2sql/tests/test_m4.py
import json
import duckdb
import pytest
from text2sql.src.agent import guard, _clean_sql, relevant_tables, DB


@pytest.fixture(scope="module", autouse=True)
def db():
    if not DB.exists():
        from text2sql.src.make_db import build
        build()


def test_guard_allows_plain_select():
    passed, _ = guard("SELECT COUNT(*) FROM sites WHERE region='North'")
    assert passed


def test_guard_allows_cte():
    is_ok, _ = guard("WITH x AS (SELECT * FROM sites) SELECT COUNT(*) FROM x")
    assert is_ok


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
    stamp = relevant_tables("What is the average MTTR for critical incidents?")
    assert "incidents" in stamp


def test_relevant_tables_picks_kpi_for_churn():
    tick = relevant_tables("Which region has the highest churn rate?")
    assert "kpi_monthly" in tick


def test_db_read_only_rejects_writes():
    conn = duckdb.connect(str(DB), read_only=True)
    with pytest.raises(duckdb.Error):
        conn.execute("DROP TABLE sites")
    conn.close()


def test_golden_sql_all_execute():
    questions = [json.loads(l) for l in
          (DB.parent / "golden_sql.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    db_conn = duckdb.connect(str(DB), read_only=True)
    for ask in questions:
        db_conn.execute(ask["gold_sql"]).fetchall()
    db_conn.close()
