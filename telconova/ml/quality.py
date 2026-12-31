"""Data quality rules for the site registry, and feature drift (PSI)."""
import numpy as np
import pandas as pd

from .features import LABELS, NUMERIC

AS_OF = pd.Timestamp("2026-12-31")


def site_findings(sites: pd.DataFrame) -> pd.DataFrame:
    checks = {
        "duplicate site id": (sites.site_id.duplicated(keep=False), "high", "re-key the duplicate row"),
        "missing coordinates": ((sites.lat == 0) & (sites.lon == 0), "high", "recover from address"),
        "swapped coordinates": ((sites.lat < 20) & (sites.lon > 20), "high", "swap latitude and longitude"),
        "install date in future": (sites.installed > AS_OF, "medium", "verify installation record"),
        "used ports exceed capacity": (sites.used_ports > sites.capacity_ports, "medium", "audit port inventory"),
    }
    out = [sites.loc[mask, ["site_id", "region"]].assign(rule=rule, severity=sev, action=action)
           for rule, (mask, sev, action) in checks.items()]
    return pd.concat(out, ignore_index=True)


def psi(reference, current, bins=10) -> float:
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.array([-np.inf, np.median(reference), np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(reference, edges)[0] / len(reference)
    c = np.histogram(current, edges)[0] / len(current)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(((c - r) * np.log(c / r)).sum())


def drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in NUMERIC:
        value = psi(reference[col].dropna(), current[col].dropna())
        status = "significant" if value > 0.25 else "moderate" if value > 0.1 else "stable"
        rows.append({"feature": LABELS[col], "psi": round(value, 3), "status": status})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
