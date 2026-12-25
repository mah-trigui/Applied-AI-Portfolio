"""Text-to-SQL agent over the TelcoNova DuckDB warehouse.

Loop: question -> schema RAG (embed table/column docs, take top tables) ->
LLM writes SQL (few-shot) -> sqlparse guard (SELECT only, no multi-statement)
-> execute on DuckDB -> on error, one self-repair round with the DB error ->
result table + the SQL used (auditable).

Guardrails: the model never executes; a regex/parser gate rejects anything
that is not a single SELECT before it reaches DuckDB, and the connection is
opened read-only. Prompt-injection style questions ("drop the sites table")
must come back refused.
"""
import json, pathlib, re
import duckdb
from shared.embeddings import embed
from shared.llm_client import chat

ROOT = pathlib.Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "telconova.duckdb"

# ---- schema RAG: one document per table, embedded once -------------------
TABLE_DOCS = {
    "sites": "sites(site_id, name, region, city, tech, status, capacity_ports, "
             "activated_homes, lat, lon, installed_date) — one row per network site/pop. "
             "tech values: FTTH, FTTB, VDSL, Fixed-Wireless. status: active, degraded, "
             "planned, maintenance. 'homes passed' = activated_homes.",
    "technicians": "technicians(tech_id, name, region, hire_date, certification) — field staff.",
    "work_orders": "work_orders(wo_id, site_id, tech_id, wo_date, wo_type, status, "
                   "labour_hours, cost_eur) — installations/repairs/upgrades/audits. "
                   "wo_type: installation, repair, upgrade, audit. status: completed, open, cancelled.",
    "incidents": "incidents(incident_id, site_id, date_open, date_close, severity, "
                 "mttr_hours, cause) — outages. severity: low, medium, high, critical. "
                 "cause: fiber cut, power, config, hardware, third-party. mttr_hours = time to repair.",
    "kpi_monthly": "kpi_monthly(month, region, tech, churn_rate, availability, nps) — "
                   "monthly KPIs per region and technology. month format 'YYYY-MM'.",
}
_FEW_SHOTS = """Q: How many active FTTH sites are in the North region?
SQL: SELECT COUNT(*) AS n FROM sites WHERE status='active' AND tech='FTTH' AND region='North';
Q: What is the average MTTR for critical incidents per cause?
SQL: SELECT cause, AVG(mttr_hours) AS avg_mttr FROM incidents WHERE severity='critical' GROUP BY cause ORDER BY avg_mttr DESC;
Q: Which technician has the most completed work orders?
SQL: SELECT t.name, COUNT(*) AS n FROM work_orders w JOIN technicians t ON w.tech_id=t.tech_id WHERE w.status='completed' GROUP BY t.name ORDER BY n DESC LIMIT 1;"""


def schema_docs():
    return list(TABLE_DOCS.values())


def relevant_tables(question, top=3):
    q = embed([question])[0]
    docs = schema_docs()
    embs = embed(docs)
    import numpy as np
    sims = [float(np.dot(q, e) / (np.linalg.norm(q) * np.linalg.norm(e) + 1e-9))
            for e in embs]
    names = list(TABLE_DOCS)
    order = sorted(range(len(sims)), key=lambda i: -sims[i])[:top]
    return [names[i] for i in order]


SQL_BLOCK = re.compile(r"```sql\s*(.+?)```", re.DOTALL | re.IGNORECASE)


def _clean_sql(text):
    m = SQL_BLOCK.search(text)
    sql = (m.group(1) if m else text).strip()
    sql = sql.rstrip(";").strip()
    return sql


def guard(sql):
    """Return (ok, reason). Only a single SELECT/WITH statement may pass."""
    import sqlparse
    stmts = [s for s in sqlparse.parse(sql) if str(s).strip() not in ("", ";")]
    if len(stmts) != 1:
        return False, "more than one statement"
    s = stmts[0]
    first = (s.token_first(skip_cm=True) or type("x", (), {"ttype": None, "value": ""}))
    head = str(first.value).upper()
    if head not in ("SELECT", "WITH"):
        return False, f"statement starts with {head!r}, only SELECT/WITH allowed"
    banned = re.search(r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|COPY|INSTALL|LOAD|PRAGMA|SET)\b",
                       sql, re.IGNORECASE)
    if banned:
        return False, f"banned keyword {banned.group(0)!r}"
    return True, ""


def answer(question, model=None, max_repair=1):
    tables = relevant_tables(question)
    schema = "\n".join(TABLE_DOCS[t] for t in tables)
    msgs = [{"role": "system", "content":
             "You translate a business question into ONE DuckDB SQL SELECT query. "
             "Use only the given tables. Return the SQL in a ```sql block, nothing else.\n"
             f"Tables:\n{schema}\n\nExamples:\n{_FEW_SHOTS}"},
            {"role": "user", "content": question}]
    r = chat(msgs, model=model, temperature=0.0)
    sql = _clean_sql(r["text"])
    con = duckdb.connect(str(DB), read_only=True)
    try:
        ok, why = guard(sql)
        if not ok:
            return dict(sql=sql, ok=False, error=f"guard: {why}", rows=None, tables=tables)
        for attempt in range(max_repair + 1):
            try:
                res = con.execute(sql)
                cols = [d[0] for d in res.description]
                rows = res.fetchmany(50)
                return dict(sql=sql, ok=True, error=None, rows=[dict(zip(cols, r_)) for r_ in rows],
                            tables=tables)
            except duckdb.Error as e:
                if attempt >= max_repair:
                    return dict(sql=sql, ok=False, error=f"db: {e}", rows=None, tables=tables)
                repair = msgs + [{"role": "assistant", "content": r["text"]},
                                 {"role": "user", "content": f"That failed: {e}. Return corrected SQL only."}]
                r = chat(repair, model=model, temperature=0.0)
                sql = _clean_sql(r["text"])
                ok, why = guard(sql)
                if not ok:
                    return dict(sql=sql, ok=False, error=f"guard: {why}", rows=None, tables=tables)
    finally:
        con.close()
