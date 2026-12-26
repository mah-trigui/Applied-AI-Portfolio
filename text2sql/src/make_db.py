"""TelcoNova sample-data code for text2sql (make_db).

Assemble the fictive TelcoNova operational database in DuckDB (Tier C).

Five related tables mirroring a telecom operations warehouse:
sites, work_orders, incidents, kpi_monthly, technicians.
Seeded generator => deterministic; golden-set answers depend on these numbers.

All data in this workspace is fictitious TelcoNova data."""
# Applied AI Portfolio | text2sql | make_db (synthetic TelcoNova data)
import pathlib
import random
import duckdb

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"
DB = DATA / "telconova.duckdb"

REGIONS = ["North", "South", "East", "West", "Metro-Central"]
TECHS = ["FTTH", "FTTB", "VDSL", "Fixed-Wireless"]
STATUSES = ["active", "active", "active", "degraded", "planned", "maintenance"]
CAUSES = ["fiber cut", "power", "config", "hardware", "third-party"]
NAMES = ["J. Mornar", "S. Bello", "K. Nielsen", "A. Duarte", "M. Kova", "R. Fischer",
         "L. Moreau", "P. Novak"]


def build(seed=11):
    gen = random.Random(seed)
    DATA.mkdir(parents=True, exist_ok=True)
    if DB.exists():
        DB.unlink()
    conn = duckdb.connect(str(DB))
    conn.execute("""
        CREATE TABLE sites(
          site_id VARCHAR PRIMARY KEY, name VARCHAR, region VARCHAR, city VARCHAR,
          tech VARCHAR, status VARCHAR, capacity_ports INT, activated_homes INT,
          lat DOUBLE, lon DOUBLE, installed_date DATE);
        CREATE TABLE technicians(
          tech_id VARCHAR PRIMARY KEY, name VARCHAR, region VARCHAR,
          hire_date DATE, certification VARCHAR);
        CREATE TABLE work_orders(
          wo_id VARCHAR PRIMARY KEY, site_id VARCHAR, tech_id VARCHAR,
          wo_date DATE, wo_type VARCHAR, status VARCHAR,
          labour_hours DOUBLE, cost_eur DOUBLE);
        CREATE TABLE incidents(
          incident_id VARCHAR PRIMARY KEY, site_id VARCHAR,
          date_open DATE, date_close DATE, severity VARCHAR,
          mttr_hours DOUBLE, cause VARCHAR);
        CREATE TABLE kpi_monthly(
          month VARCHAR, region VARCHAR, tech VARCHAR,
          churn_rate DOUBLE, availability DOUBLE, nps INT);
    """)
    cities = {"North": ["Havenport", "Nordvik"], "South": ["Sunport", "Costa Verde"],
              "East": ["Ostgrad", "Rivermouth"], "West": ["Westham", "Cliffbay"],
              "Metro-Central": ["Centropolis"]}
    for idx in range(120):
        got = gen.choice(REGIONS)
        tech = gen.choice(TECHS)
        cap = gen.choice([500, 1000, 2000, 4000])
        act = int(cap * gen.uniform(0.2, 0.95))
        conn.execute("INSERT INTO sites VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    [f"SITE-{idx:04d}", f"{gen.choice(cities[got])} POP {idx}", got,
                     gen.choice(cities[got]), tech, gen.choice(STATUSES), cap, act,
                     round(gen.uniform(42, 52), 4), round(gen.uniform(-5, 8), 4),
                     f"20{gen.randint(15, 24)}-{gen.randint(1, 12):02d}-{gen.randint(1, 28):02d}"])
    for idx, cnt in enumerate(NAMES):
        got = gen.choice(REGIONS)
        conn.execute("INSERT INTO technicians VALUES (?,?,?,?,?)",
                    [f"T-{idx:02d}", cnt, got,
                     f"20{gen.randint(18, 24)}-{gen.randint(1, 12):02d}-01",
                     gen.choice(["splicing", "splicing", "civil", "electronics"])])
    site_ids = [r[0] for r in conn.execute("SELECT site_id FROM sites").fetchall()]
    tech_ids = [r[0] for r in conn.execute("SELECT tech_id FROM technicians").fetchall()]
    for idx in range(600):
        doc = f"2025-{gen.randint(1, 12):02d}-{gen.randint(1, 28):02d}"
        h = round(gen.uniform(1, 12), 1)
        conn.execute("INSERT INTO work_orders VALUES (?,?,?,?,?,?,?,?)",
                    [f"WO-{idx:05d}", gen.choice(site_ids), gen.choice(tech_ids), doc,
                     gen.choice(["installation", "repair", "upgrade", "audit"]),
                     gen.choice(["completed", "completed", "completed", "open", "cancelled"]),
                     h, round(h * gen.uniform(40, 70), 2)])
    for idx in range(400):
        o = f"2025-{gen.randint(1, 12):02d}-{gen.randint(1, 28):02d}"
        sev = gen.choice(["low", "low", "medium", "medium", "high", "critical"])
        mttr = {"low": gen.uniform(1, 6), "medium": gen.uniform(4, 14),
                "high": gen.uniform(8, 30), "critical": gen.uniform(15, 60)}[sev]
        conn.execute("INSERT INTO incidents VALUES (?,?,?,?,?,?,?)",
                    [f"INC-{idx:05d}", gen.choice(site_ids), o, o, sev, round(mttr, 1),
                     gen.choice(CAUSES)])
    for match_obj in range(1, 13):
        for got in REGIONS:
            for stamp in TECHS:
                conn.execute("INSERT INTO kpi_monthly VALUES (?,?,?,?,?,?)",
                            [f"2025-{match_obj:02d}", got, stamp, round(gen.uniform(0.3, 3.2), 2),
                             round(gen.uniform(97.5, 99.99), 2), gen.randint(-20, 60)])
    cnt = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
         for t in ["sites", "technicians", "work_orders", "incidents", "kpi_monthly"]}
    conn.close()
    return cnt


if __name__ == "__main__":
    print(build())
