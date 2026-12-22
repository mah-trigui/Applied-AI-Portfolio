# Portfolio: applied AI project module
import numpy as np, pandas as pd, pathlib
from p1_rag_assistant.src.world import SEGMENTS, CHURN_REASONS

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"
DATA.mkdir(exist_ok=True)

OFFERS = [  # (offer name, discount_pct)
    ("Price-lock 24 months", 5), ("Free SD-WAN upgrade", 0), ("Extra SLA credit 10%", 0),
    ("Loyalty discount 10%", 10), ("Free Cloud PBX seats", 0), ("Price-lock 36 months", 6),
    ("Dedicated account manager", 0), ("Bundle discount 12%", 12), ("Free IoT SIM pack", 0),
    ("Loyalty discount 15%", 15), ("Free monitoring dashboard", 0), ("Renewal bonus 7%", 7),
]


def main():
    rng = np.random.default_rng(42)
    months = pd.period_range("2024-01", "2025-12", freq="M")
    rows = []
    for m in months:
        season = 1 + 0.15 * np.sin(2 * np.pi * (m.month - 1) / 12)
        for key, s in SEGMENTS.items():
            logo = round(float(s["base_logo"] * season * rng.normal(1, 0.08)), 2)
            rows.append(dict(
                month=str(m), segment=key,
                accounts_start=int(s["accounts"] * rng.normal(1, 0.01)),
                logo_churn_pct=logo,
                revenue_churn_pct=round(float(logo * rng.uniform(0.8, 1.3)), 2),
                sla_availability_pct=round(float(rng.uniform(99.82, 99.99)), 2),
                mttr_hours=round(float(rng.uniform(3.0, 6.5)), 1),
                top_churn_reason=str(rng.choice(CHURN_REASONS, p=[.3, .2, .2, .15, .1, .05])),
            ))
    pd.DataFrame(rows).to_csv(DATA / "facts_monthly.csv", index=False)

    seg_keys = list(SEGMENTS)
    camps = []
    for i, (offer, disc) in enumerate(OFFERS):
        target = int(rng.integers(80, 400))
        treated = round(float(rng.uniform(0.25, 0.55)), 3)
        control = round(float(rng.uniform(0.10, 0.25)), 3)
        camps.append(dict(
            campaign_id=f"CMP-{i + 1:02d}", start_month=str(months[1 + 2 * i]),
            segment=seg_keys[i % 4], offer=offer, discount_pct=disc,
            target_accounts=target, save_rate_treated=treated, save_rate_control=control,
            uplift_pp=round((treated - control) * 100, 1), cost_keur=int(rng.integers(20, 150)),
        ))
    pd.DataFrame(camps).to_csv(DATA / "facts_campaigns.csv", index=False)


if __name__ == "__main__":
    main()
