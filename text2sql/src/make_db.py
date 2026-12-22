# Portfolio: applied AI project module
"""Build the fictive TelcoNova operational database in DuckDB (Tier C).

Five related tables mirroring a telecom operations warehouse:
sites, work_orders, incidents, kpi_monthly, technicians.
Seeded generator -> deterministic; golden-set answers depend on these numbers.
"""
import random, pathlib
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
    rng = random.Random(seed)
    DATA.mkdir(parents=True, exist_ok=True)
    if DB.exists():
        DB.unlink()
    con = duckdb.connect(str(DB))
    con.execute("""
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
    for i in range(120):
        r = rng.choice(REGIONS)
        tech = rng.choice(TECHS)
        cap = rng.choice([500, 1000, 2000, 4000])
        act = int(cap * rng.uniform(0.2, 0.95))
        con.execute("INSERT INTO sites VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    [f"SITE-{i:04d}", f"{rng.choice(cities[r])} POP {i}", r,
                     rng.choice(cities[r]), tech, rng.choice(STATUSES), cap, act,
                     round(rng.uniform(42, 52), 4), round(rng.uniform(-5, 8), 4),
                     f"20{rng.randint(15, 24)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"])
    for i, n in enumerate(NAMES):
        r = rng.choice(REGIONS)
        con.execute("INSERT INTO technicians VALUES (?,?,?,?,?)",
                    [f"T-{i:02d}", n, r,
                     f"20{rng.randint(18, 24)}-{rng.randint(1, 12):02d}-01",
                     rng.choice(["splicing", "splicing", "civil", "electronics"])])
    site_ids = [r[0] for r in con.execute("SELECT site_id FROM sites").fetchall()]
    tech_ids = [r[0] for r in con.execute("SELECT tech_id FROM technicians").fetchall()]
    for i in range(600):
        d = f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        h = round(rng.uniform(1, 12), 1)
        con.execute("INSERT INTO work_orders VALUES (?,?,?,?,?,?,?,?)",
                    [f"WO-{i:05d}", rng.choice(site_ids), rng.choice(tech_ids), d,
                     rng.choice(["installation", "repair", "upgrade", "audit"]),
                     rng.choice(["completed", "completed", "completed", "open", "cancelled"]),
                     h, round(h * rng.uniform(40, 70), 2)])
    for i in range(400):
        o = f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        sev = rng.choice(["low", "low", "medium", "medium", "high", "critical"])
        mttr = {"low": rng.uniform(1, 6), "medium": rng.uniform(4, 14),
                "high": rng.uniform(8, 30), "critical": rng.uniform(15, 60)}[sev]
        con.execute("INSERT INTO incidents VALUES (?,?,?,?,?,?,?)",
                    [f"INC-{i:05d}", rng.choice(site_ids), o, o, sev, round(mttr, 1),
                     rng.choice(CAUSES)])
    for m in range(1, 13):
        for r in REGIONS:
            for t in TECHS:
                con.execute("INSERT INTO kpi_monthly VALUES (?,?,?,?,?,?)",
                            [f"2025-{m:02d}", r, t, round(rng.uniform(0.3, 3.2), 2),
                             round(rng.uniform(97.5, 99.99), 2), rng.randint(-20, 60)])
    n = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
         for t in ["sites", "technicians", "work_orders", "incidents", "kpi_monthly"]}
    con.close()
    return n


if __name__ == "__main__":
    print(build())
