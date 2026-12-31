"""Warehouse creation and safe read-only access."""
import threading

import duckdb
import pandas as pd

from .documents import build_documents
from .simulate import simulate

TABLE_NOTES = {
    "accounts": "One row per business account. segment: SME, Mid-market, Large, Public. region: North, "
                "South, East, West, Central. churn_month is NULL while the account is active.",
    "monthly": "One row per account per month it was active (month is the first day). churned is true in "
               "the month the account left. Logo churn rate of a month = AVG(churned::int).",
    "tickets": "Customer support tickets. category: outage, billing, price, support, provisioning. severity 1-4.",
    "incidents": "Network incidents with region, day, kind, duration_h, sites_affected.",
    "campaigns": "Retention campaigns. offer: price_lock, service_recovery, loyalty_gift. cost_eur per account.",
    "assignments": "Randomised campaign assignment. treated=false is the control group.",
    "demand": "Weekly field-work hours per region: planned_hours, actual_hours, technicians.",
    "sites": "Network site registry. status: active, degraded, planned, maintenance.",
    "documents": "Reports, campaign reviews, policies (doc_id, title, kind, month, body).",
}
_LOCK = threading.Lock()
_CONFIG = {"enable_external_access": False}


def build_warehouse(path, seed: int = 7) -> dict[str, int]:
    tables = simulate(seed)
    tables["documents"] = build_documents(tables)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    with duckdb.connect(str(path)) as con:
        for name, frame in tables.items():
            con.register("frame", frame)
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM frame")
            con.unregister("frame")
    return {name: len(frame) for name, frame in tables.items()}


class Warehouse:
    def __init__(self, path, timeout_s: float = 15.0):
        self.path = path
        self.timeout_s = timeout_s

    def query(self, sql: str, params=None) -> pd.DataFrame:
        """Run a read-only query with a hard timeout."""
        with _LOCK:
            con = duckdb.connect(str(self.path), read_only=True, config=_CONFIG)
        timer = threading.Timer(self.timeout_s, con.interrupt)
        timer.start()
        try:
            return con.execute(sql, params or []).df()
        finally:
            timer.cancel()
            con.close()

    def schema(self) -> str:
        cols = self.query("SELECT table_name, column_name, data_type FROM information_schema.columns "
                          "ORDER BY table_name, ordinal_position")
        lines = []
        for table, group in cols.groupby("table_name"):
            fields = ", ".join(f"{c} {t}" for c, t in zip(group.column_name, group.data_type))
            lines.append(f"{table}({fields}) -- {TABLE_NOTES.get(table, '')}")
        return "\n".join(lines)

    @property
    def tables(self) -> set[str]:
        return set(TABLE_NOTES)
