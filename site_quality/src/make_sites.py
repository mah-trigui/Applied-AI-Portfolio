# Portfolio: applied AI project module
"""Synthetic air-quality-style monitoring site registry with realistic data-quality
defects (Tier C: generated, but modelled on the defect patterns of public EPA-style
site lists). The QA agent finds and fixes these; the geo assistant answers
location questions with SQL.

Defect families (each seeded on purpose so recall is measurable):
- coordinates (0,0)            -> placeholder null-island rows
- swapped lat/lon              -> lon in the lat column (|lat|>90 or implausible)
- duplicate site ids           -> same id twice with conflicting values
- missing required fields      -> NULL name / country
- mixed datums                 -> WGS84 vs NAD83 flagged in a column
- impossible values            -> negative elevation, future install dates
"""
import csv, pathlib, random

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"
CITIES = [("Havenport", "Northland", 51.2, 4.4), ("Nordvik", "Northland", 52.8, 5.1),
          ("Sunport", "Southgate", 43.5, 3.9), ("Costa Verde", "Southgate", 42.1, 2.8),
          ("Ostgrad", "Eastreach", 47.6, 7.2), ("Rivermouth", "Eastreach", 48.9, 8.0),
          ("Westham", "Westmoor", 45.3, -1.9), ("Cliffbay", "Westmoor", 44.1, -3.2),
          ("Centropolis", "Midlands", 46.7, 4.8), ("Highfield", "Midlands", 47.2, 5.5)]
PARAMS = ["PM2.5", "PM10", "NO2", "O3", "SO2"]


def build(seed=3, n=140):
    rng = random.Random(seed)
    DATA.mkdir(parents=True, exist_ok=True)
    rows, truth_defects = [], []
    for i in range(n):
        city, country, lat, lon = rng.choice(CITIES)
        row = dict(site_id=f"AQ-{i:04d}", name=f"{city} Station {i}", city=city,
                   country=country, latitude=round(lat + rng.uniform(-0.5, 0.5), 4),
                   longitude=round(lon + rng.uniform(-0.5, 0.5), 4),
                   elevation_m=round(rng.uniform(2, 800), 1), datum="WGS84",
                   parameter=rng.choice(PARAMS),
                   install_date=f"20{rng.randint(5, 24):02d}-{rng.randint(1, 12):02d}-01")
        defect = None
        r = rng.random()
        if r < 0.06:
            row["latitude"] = row["longitude"] = 0.0
            defect = "null_island"
        elif r < 0.10:
            # genuine swap: put the (larger) longitude value into the latitude
            # column so |lat| > 90 and the rule can catch it
            row["latitude"], row["longitude"] = row["longitude"] + 95, row["latitude"]
            defect = "swapped_coords"
        elif r < 0.13:
            row["elevation_m"] = round(rng.uniform(-500, -1), 1)
            defect = "negative_elevation"
        elif r < 0.16:
            row["install_date"] = f"20{rng.randint(30, 60)}-01-01"
            defect = "future_date"
        elif r < 0.19:
            row["name"] = ""
            defect = "missing_name"
        elif r < 0.21:
            row["datum"] = "NAD83"
            defect = None  # not a defect per se, but a mixed-datum flag for joins
        rows.append(row)
        if defect:
            truth_defects.append(dict(site_id=row["site_id"], defect=defect))
    # duplicates: copy 4 rows with conflicting elevation
    for dup in rng.sample([r for r in rows if r["name"]], 4):
        d2 = dict(dup)
        d2["elevation_m"] = round(float(dup["elevation_m"]) + rng.uniform(50, 300), 1)
        rows.append(d2)
        truth_defects.append(dict(site_id=dup["site_id"], defect="duplicate_id"))
    rng.shuffle(rows)
    path = DATA / "sites.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (DATA / "defect_truth.csv").write_text(
        "\n".join(f"{d['site_id']},{d['defect']}" for d in truth_defects), encoding="utf-8")
    print(f"wrote {len(rows)} rows, {len(truth_defects)} seeded defects")


if __name__ == "__main__":
    build()
