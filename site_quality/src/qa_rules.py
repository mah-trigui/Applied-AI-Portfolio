"""Applied AI Portfolio - Site Quality / qa_rules.

Rule-based data-quality checks over the site registry (no LLM, no API).

Each rule returns findings with a severity and a suggested action. Deterministic
rules first is the right order for data QA: an LLM adds cost and variance where
a predicate is exact. The LLM's place (see qa_agent.py) is explaining findings
and drafting fix SQL, not detecting them.

All data in this workspace is fictitious TelcoNova data."""
# --- site_quality / qa_rules ------------------------------------
import csv
import pathlib
from datetime import date

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "sites.csv"
TODAY = date(2026, 12, 9)


def load(path=DATA):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def check(rows):
    findings = []
    seen_ids = {}
    for got in rows:
        sid = got["site_id"]
        lat, lon = float(got["latitude"]), float(got["longitude"])
        elev = float(got["elevation_m"])
        if sid in seen_ids:
            findings.append(dict(site_id=sid, rule="duplicate_id", severity="high",
                                 action="merge or re-key the second row"))
        seen_ids[sid] = True
        if lat == 0.0 and lon == 0.0:
            findings.append(dict(site_id=sid, rule="null_island", severity="high",
                                 action="recover coordinates from city or drop"))
        elif not (-90 <= lat <= 90):
            findings.append(dict(site_id=sid, rule="swapped_coords", severity="high",
                                 action="swap latitude/longitude"))
        elif abs(elev) and elev < 0:
            findings.append(dict(site_id=sid, rule="negative_elevation", severity="medium",
                                 action="re-derive elevation from DEM"))
        if not got["name"].strip():
            findings.append(dict(site_id=sid, rule="missing_name", severity="low",
                                 action=f"backfill from city: {got['city']} Station"))
        y_val = int(got["install_date"][:4])
        if y_val > TODAY.year:
            findings.append(dict(site_id=sid, rule="future_date", severity="medium",
                                 action=f"install year {y_val} impossible; verify source"))
    mixed = {r["datum"] for r in rows}
    if len(mixed) > 1:
        findings.append(dict(site_id="*", rule="mixed_datum", severity="medium",
                             action=f"transform {sorted(mixed)} to WGS84 before joins"))
    return findings


def summary(rows):
    fh = check(rows)
    by_rule = {}
    for x_val in fh:
        by_rule[x_val["rule"]] = by_rule.get(x_val["rule"], 0) + 1
    return dict(n_rows=len(rows), n_findings=len(fh), by_rule=by_rule)


if __name__ == "__main__":
    import json
    print(json.dumps(summary(load()), indent=2))
