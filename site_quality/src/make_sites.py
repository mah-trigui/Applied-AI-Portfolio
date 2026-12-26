"""Site Quality workspace module: make_sites.

Fictitious air-quality-style monitoring site registry with realistic data-quality

defects (Tier C: generated, but modelled on the defect patterns of public EPA-style
site lists). The QA agent finds and fixes these; the geo assistant answers
location questions with SQL.

Defect families (each seeded on purpose so recall is measurable):
- coordinates (0,0)            => placeholder null-island rows
- swapped lat/lon              => lon in the lat column (|lat|>90 or implausible)
- duplicate site ids           => same id twice with conflicting values
- missing required fields      => NULL name / country
- mixed datums                 => WGS84 vs NAD83 flagged in a column
- impossible values            => negative elevation, future install dates

Uses only generated TelcoNova sample data."""
# --- site_quality / make_sites ----------------------------------
import csv
import pathlib
import random

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"
CITIES = [("Havenport", "Northland", 51.2, 4.4), ("Nordvik", "Northland", 52.8, 5.1),
          ("Sunport", "Southgate", 43.5, 3.9), ("Costa Verde", "Southgate", 42.1, 2.8),
          ("Ostgrad", "Eastreach", 47.6, 7.2), ("Rivermouth", "Eastreach", 48.9, 8.0),
          ("Westham", "Westmoor", 45.3, -1.9), ("Cliffbay", "Westmoor", 44.1, -3.2),
          ("Centropolis", "Midlands", 46.7, 4.8), ("Highfield", "Midlands", 47.2, 5.5)]
PARAMS = ["PM2.5", "PM10", "NO2", "O3", "SO2"]


def build(seed=3, n=140):
    gen = random.Random(seed)
    DATA.mkdir(parents=True, exist_ok=True)
    records, truth_defects = [], []
    for idx in range(n):
        city, country, lat, lon = gen.choice(CITIES)
        entry = dict(site_id=f"AQ-{idx:04d}", name=f"{city} Station {idx}", city=city,
                   country=country, latitude=round(lat + gen.uniform(-0.5, 0.5), 4),
                   longitude=round(lon + gen.uniform(-0.5, 0.5), 4),
                   elevation_m=round(gen.uniform(2, 800), 1), datum="WGS84",
                   parameter=gen.choice(PARAMS),
                   install_date=f"20{gen.randint(5, 24):02d}-{gen.randint(1, 12):02d}-01")
        defect = None
        got = gen.random()
        if got < 0.06:
            entry["latitude"] = entry["longitude"] = 0.0
            defect = "null_island"
        elif got < 0.10:
            # genuine swap: put the (larger) longitude value into the latitude
            # column so |lat| > 90 and the rule can catch it
            entry["latitude"], entry["longitude"] = entry["longitude"] + 95, entry["latitude"]
            defect = "swapped_coords"
        elif got < 0.13:
            entry["elevation_m"] = round(gen.uniform(-500, -1), 1)
            defect = "negative_elevation"
        elif got < 0.16:
            entry["install_date"] = f"20{gen.randint(30, 60)}-01-01"
            defect = "future_date"
        elif got < 0.19:
            entry["name"] = ""
            defect = "missing_name"
        elif got < 0.21:
            entry["datum"] = "NAD83"
            defect = None  # not a defect per se, but a mixed-datum flag for joins
        records.append(entry)
        if defect:
            truth_defects.append(dict(site_id=entry["site_id"], defect=defect))
    # duplicates: copy 4 rows with conflicting elevation
    for dup in gen.sample([r for r in records if r["name"]], 4):
        d2 = dict(dup)
        d2["elevation_m"] = round(float(dup["elevation_m"]) + gen.uniform(50, 300), 1)
        records.append(d2)
        truth_defects.append(dict(site_id=dup["site_id"], defect="duplicate_id"))
    gen.shuffle(records)
    fpath = DATA / "sites.csv"
    with fpath.open("w", newline="", encoding="utf-8") as handle:
        width_v = csv.DictWriter(handle, fieldnames=list(records[0]))
        width_v.writeheader()
        width_v.writerows(records)
    (DATA / "defect_truth.csv").write_text(
        "\n".join(f"{d['site_id']},{d['defect']}" for d in truth_defects), encoding="utf-8")
    print(f"wrote {len(records)} rows, {len(truth_defects)} seeded defects")


if __name__ == "__main__":
    build()
