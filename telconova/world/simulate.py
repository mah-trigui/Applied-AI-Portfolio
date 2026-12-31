"""Seeded simulation of a fictive B2B operator.

Hidden drivers (price sensitivity, dissatisfaction) cause churn but are never
written to the warehouse: models only see their observable traces (tickets,
late payments, usage, service quality). Planted events give the data a story:
a fibre incident wave in the North (May-Aug 2026) and a competitor price push
from September 2026. Campaigns randomise treatment, so uplift is identifiable.
"""
import numpy as np
import pandas as pd

MONTHS = pd.date_range("2024-01-01", "2026-12-01", freq="MS")
REGIONS = ["North", "South", "East", "West", "Central"]
SEGMENTS = {"SME": (0.62, 320, -5.0), "Mid-market": (0.23, 1400, -5.4),
            "Large": (0.09, 6200, -5.9), "Public": (0.06, 4100, -6.0)}
PRODUCTS = ["Fibre", "SD-WAN", "Cloud PBX", "IoT"]
INDUSTRIES = ["Retail", "Manufacturing", "Healthcare", "Logistics", "Hospitality", "Services", "Education"]
CITY_CENTRES = {"North": (36.9, 10.0), "South": (33.7, 9.8), "East": (35.6, 10.8),
                "West": (35.3, 8.7), "Central": (35.0, 9.8)}
NORTH_OUTAGE = pd.date_range("2026-05-01", "2026-08-01", freq="MS")
PRICE_WAR_START = pd.Timestamp("2026-09-01")
CAMPAIGN_MONTHS = ["2024-09", "2024-12", "2025-03", "2025-06", "2025-09", "2025-12",
                   "2026-03", "2026-06", "2026-09"]
OFFERS = {"price_lock": ("24-month price lock", 180.0),
          "service_recovery": ("Priority engineer and SLA upgrade", 260.0),
          "loyalty_gift": ("Loyalty gift bundle", 90.0)}

TICKETS = {
    "outage": ["Our fibre link dropped again this morning and staff could not work.",
               "Complete loss of connectivity at our branch for several hours.",
               "Internet keeps cutting out during video calls, this is the third time.",
               "Payment terminals offline because the line went down."],
    "billing": ["The invoice does not match the agreed rate, please correct it.",
                "We were charged twice for the same service this month.",
                "Can you explain the extra fees on the latest bill?",
                "Payment reminder received although the transfer was already made."],
    "price": ["{competitor} offered us the same bandwidth at a much lower price.",
              "Our contract renewal price is too high compared with the market.",
              "We are reviewing quotes from {competitor} and may switch provider.",
              "Management asks us to cut telecom costs this year."],
    "support": ["Nobody called back about our open request for two weeks.",
                "The engineer did not show up at the agreed time.",
                "Very disappointed with the slow response from the help desk.",
                "Thank you for the quick help with our router configuration."],
    "provisioning": ["Please add two extensions to our cloud phone system.",
                     "We need a new line at our second site next month.",
                     "Request to upgrade bandwidth before the busy season.",
                     "SIM cards for the new sensors have not arrived yet."],
}
COMPETITORS = ["Nexatel", "Blueline", "FibreOne"]


def _logistic_probability(x):
    return 1 / (1 + np.exp(-x))


def simulate(seed: int = 7, n_accounts: int = 3200) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    total = int(n_accounts * 1.35)
    seg = rng.choice(list(SEGMENTS), total, p=[v[0] for v in SEGMENTS.values()])
    region = rng.choice(REGIONS, total, p=[0.27, 0.16, 0.22, 0.14, 0.21])
    start = np.where(np.arange(total) < n_accounts, -rng.integers(1, 60, total),
                     rng.integers(1, len(MONTHS) - 2, total))
    price = rng.beta(2, 3, total) + np.where(seg == "SME", 0.1, 0.0)
    price = price.clip(0, 1)
    n_products = rng.integers(1, 4, total) + (seg == "Large")
    base_mrr = np.array([SEGMENTS[s][1] for s in seg]) * rng.lognormal(0, 0.35, total)
    base_data = base_mrr * rng.lognormal(0.3, 0.3, total)
    base_logit = np.array([SEGMENTS[s][2] for s in seg])

    incidents = []
    intensity = np.zeros((len(MONTHS), len(REGIONS)))
    for m, month in enumerate(MONTHS):
        for r, reg in enumerate(REGIONS):
            lam = 1.2 + (6.0 if reg == "North" and month in NORTH_OUTAGE else 0.0)
            for _ in range(rng.poisson(lam)):
                hours = float(np.round(rng.gamma(2.0, 2.5), 1))
                day = month + pd.Timedelta(days=int(rng.integers(0, 27)))
                kind = rng.choice(["fibre cut", "power failure", "equipment fault", "software bug"],
                                  p=[0.4, 0.2, 0.25, 0.15])
                incidents.append((reg, day, kind, hours, int(rng.integers(1, 25))))
                intensity[m, r] += hours
    intensity /= 6.0

    region_idx = np.array([REGIONS.index(r) for r in region])
    dissat = rng.normal(0, 0.4, total)
    churned_at = np.full(total, -1)
    offer_mult = np.ones(total)
    offer_until = np.full(total, -1)
    monthly, tickets, assignments, campaigns = [], [], [], []
    late_hist = np.zeros((6, total))
    ticket_hist = np.zeros((3, total))

    for m, month in enumerate(MONTHS):
        active = (start <= m) & (churned_at < 0)
        exposure = np.minimum(intensity[m][region_idx], 2.5)
        dissat = 0.75 * dissat + rng.normal(0, 0.22, total) + 0.16 * np.clip(exposure - 0.8, 0, None)
        competitor = 1.0 if month >= PRICE_WAR_START else 0.12
        price_push = price * competitor * np.isin(seg, ["SME", "Mid-market"])
        late = (rng.random(total) < 0.02 + 0.22 * price ** 3) & active
        late_hist = np.roll(late_hist, 1, axis=0)
        late_hist[0] = late

        rate = 0.08 + 0.85 * np.clip(dissat, 0, None) + 0.18 * np.clip(exposure - 0.5, 0, 3) + 0.35 * price_push
        n_tickets = np.where(active, rng.poisson(rate), 0)
        ticket_hist = np.roll(ticket_hist, 1, axis=0)
        ticket_hist[0] = n_tickets
        negative = np.zeros(total, int)
        for i in np.flatnonzero(n_tickets):
            weights = np.array([0.15 + 0.6 * max(exposure[i] - 0.5, 0), 0.2 + 0.3 * price[i],
                                0.03 + 1.2 * price[i] ** 2 * (0.3 + competitor),
                                0.15 + 0.5 * max(dissat[i], 0), 0.45])
            for _ in range(n_tickets[i]):
                category = rng.choice(list(TICKETS), p=weights / weights.sum())
                text = str(rng.choice(TICKETS[category])).format(competitor=rng.choice(COMPETITORS))
                severity = int(np.clip(round(1.5 + max(dissat[i], 0) + rng.normal(0, 0.7)), 1, 4))
                resolution = float(np.round(rng.gamma(2, 6 + 6 * max(dissat[i], 0)), 1))
                is_negative = category in ("outage", "price") or text.startswith(("Nobody", "Very", "The engineer"))
                negative[i] += is_negative
                tickets.append((i, month + pd.Timedelta(days=int(rng.integers(0, 28))),
                                category, severity, text, resolution))

        if month.strftime("%Y-%m") in CAMPAIGN_MONTHS:
            wave = CAMPAIGN_MONTHS.index(month.strftime("%Y-%m"))
            offer = list(OFFERS)[wave % 3]
            score = ticket_hist.sum(0) + 1.5 * late_hist.sum(0) + rng.gumbel(0, 1.2, total)
            pool = np.flatnonzero(active)
            targeted = pool[np.argsort(-score[pool])][: int(0.45 * len(pool))]
            chosen = rng.choice(targeted, size=min(1500, len(targeted)), replace=False)
            treated = rng.random(len(chosen)) < 0.5
            campaign_id = f"CMP-{wave + 1:02d}"
            campaigns.append((campaign_id, month, offer, OFFERS[offer][0], OFFERS[offer][1]))
            assignments += [(campaign_id, i, month, bool(t)) for i, t in zip(chosen, treated)]
            persuadable = {"price_lock": (price > 0.5) & (dissat < 0.6),
                           "service_recovery": (dissat > 0.3) & (dissat < 1.0),
                           "loyalty_gift": np.zeros(total, bool)}[offer]  # very unhappy = lost cause
            sleeping = (offer == "loyalty_gift") & (price < 0.35) & (dissat < 0.2)
            effect = np.where(persuadable, 0.2, np.where(sleeping, 2.5, 0.97))
            offer_mult[chosen[treated]] = effect[chosen[treated]]
            offer_until[chosen[treated]] = m + 3

        tenure = m - start
        logit = (base_logit + 1.5 * dissat + 1.2 * price_push + 0.9 * price
                 + 0.45 * late_hist[:3].sum(0) + 0.5 * (tenure < 12) - 0.25 * (n_products - 1))
        hazard = _logistic_probability(logit) * np.where(offer_until >= m, offer_mult, 1.0)
        churn = active & (rng.random(total) < hazard) & (m > 1)
        sla = np.clip(99.97 - 0.12 * exposure + rng.normal(0, 0.05, total), 97, 100)
        mttr = np.clip(3.5 + 1.6 * exposure + rng.normal(0, 0.8, total), 0.5, None)
        usage = base_data * np.clip(1 - 0.22 * np.clip(dissat, 0, 2) - 0.1 * price_push, 0.4, 1.2) \
            * rng.lognormal(0, 0.08, total)
        for i in np.flatnonzero(active):
            monthly.append((i, month, round(base_mrr[i] * (1 + 0.002 * m), 2), round(usage[i], 1),
                            int(n_tickets[i]), int(negative[i]), bool(late[i]),
                            round(sla[i], 3), round(mttr[i], 1), bool(churn[i])))
        churned_at[churn] = m

    ever = start < len(MONTHS)
    ids = np.array([f"ACC-{i:05d}" for i in range(total)])
    accounts = pd.DataFrame({
        "account_id": ids,
        "name": [f"{rng.choice(['Atlas', 'Cedar', 'Orion', 'Sahel', 'Delta', 'Vega', 'Lumen', 'Harbor'])} "
                 f"{rng.choice(['Foods', 'Textiles', 'Clinic', 'Freight', 'Stores', 'Labs', 'Hotels', 'Group'])} {i}"
                 for i in range(total)],
        "segment": seg, "region": region,
        "industry": rng.choice(INDUSTRIES, total),
        "products": [", ".join(sorted(rng.choice(PRODUCTS, min(k, 4), replace=False))) for k in n_products],
        "n_products": np.minimum(n_products, 4),
        "n_sites": 1 + rng.poisson(np.where(seg == "SME", 0.3, 3.0)),
        "start_month": [MONTHS[0] + pd.DateOffset(months=int(s)) for s in start],
        "churn_month": [MONTHS[c] if c >= 0 else pd.NaT for c in churned_at],
    })[ever]

    def frame(rows, columns):
        out = pd.DataFrame(rows, columns=columns)
        if "account_id" in columns:
            out["account_id"] = ids[out["account_id"].to_numpy(int)]
        return out

    ticket_df = frame(tickets, ["account_id", "created", "category", "severity", "text", "resolution_h"])
    ticket_df.insert(0, "ticket_id", [f"TCK-{n:06d}" for n in range(len(ticket_df))])
    return {
        "accounts": accounts,
        "monthly": frame(monthly, ["account_id", "month", "mrr", "data_gb", "tickets", "negative_tickets",
                                   "late_payment", "sla_pct", "mttr_h", "churned"]),
        "tickets": ticket_df,
        "incidents": pd.DataFrame(incidents, columns=["region", "day", "kind", "duration_h", "sites_affected"]),
        "campaigns": pd.DataFrame(campaigns, columns=["campaign_id", "month", "offer", "offer_name", "cost_eur"]),
        "assignments": frame(assignments, ["campaign_id", "account_id", "month", "treated"]),
        "demand": _demand(rng, incidents),
        "sites": _sites(rng),
    }


def _demand(rng, incidents) -> pd.DataFrame:
    weeks = pd.date_range("2024-01-01", "2026-12-28", freq="W-MON")
    hours = pd.DataFrame(incidents, columns=["region", "day", "kind", "duration_h", "sites"])
    hours["week"] = hours.day - pd.to_timedelta(hours.day.dt.weekday, unit="D")
    incident_hours = hours.groupby(["region", "week"]).duration_h.sum()
    rows = []
    for r, region in enumerate(REGIONS):
        base = [620, 380, 520, 330, 500][r]
        for t, week in enumerate(weeks):
            season = 1 + 0.14 * np.sin(2 * np.pi * (week.dayofyear - 80) / 365.25)
            demand = base * season * (1 + 0.0016 * t) + 6.0 * incident_hours.get((region, week), 0.0)
            actual = demand * rng.lognormal(0, 0.06)
            planned = base * season * (1 + 0.0012 * t) * rng.lognormal(0, 0.03)
            rows.append((region, week, round(planned, 1), round(actual, 1), int(np.ceil(planned / 40))))
    return pd.DataFrame(rows, columns=["region", "week", "planned_hours", "actual_hours", "technicians"])


def _sites(rng, n: int = 400) -> pd.DataFrame:
    region = rng.choice(REGIONS, n)
    centre = np.array([CITY_CENTRES[r] for r in region])
    lat = centre[:, 0] + rng.normal(0, 0.3, n)
    lon = centre[:, 1] + rng.normal(0, 0.3, n)
    capacity = rng.choice([48, 96, 192, 384], n)
    used = (capacity * rng.beta(5, 3, n)).astype(int)
    sites = pd.DataFrame({
        "site_id": [f"SITE-{i:04d}" for i in range(n)], "region": region,
        "tech": rng.choice(["FTTH", "FTTB", "Microwave", "4G/5G FWA"], n, p=[0.5, 0.2, 0.15, 0.15]),
        "lat": lat.round(5), "lon": lon.round(5), "capacity_ports": capacity, "used_ports": used,
        "status": rng.choice(["active", "degraded", "planned", "maintenance"], n, p=[0.85, 0.05, 0.06, 0.04]),
        "installed": [pd.Timestamp("2018-01-01") + pd.Timedelta(days=int(d)) for d in rng.integers(0, 2900, n)],
    })
    # deliberately seeded registry defects for the data-quality module
    sites.loc[5:10, ["lat", "lon"]] = 0.0
    lat_values, lon_values = sites.loc[20:23, "lat"].to_numpy(copy=True), sites.loc[20:23, "lon"].to_numpy(copy=True)
    sites.loc[20:23, "lat"] = lon_values
    sites.loc[20:23, "lon"] = lat_values
    sites.loc[30:32, "site_id"] = sites.loc[40:42, "site_id"].to_numpy()
    sites.loc[50:53, "installed"] = pd.Timestamp("2031-03-01")
    sites.loc[60:64, "used_ports"] = sites.loc[60:64, "capacity_ports"] + 12
    return sites
