# Applied AI Portfolio | rag_assistant | make_facts (synthetic TelcoNova data)

import numpy as np
import pandas as pd
import pathlib
from rag_assistant.src.world import SEGMENTS, CHURN_REASONS

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"
DATA.mkdir(exist_ok=True)

OFFERS = [  # (offer name, discount_pct)
    ("Price-lock 24 months", 5), ("Free SD-WAN upgrade", 0), ("Extra SLA credit 10%", 0),
    ("Loyalty discount 10%", 10), ("Free Cloud PBX seats", 0), ("Price-lock 36 months", 6),
    ("Dedicated account manager", 0), ("Bundle discount 12%", 12), ("Free IoT SIM pack", 0),
    ("Loyalty discount 15%", 15), ("Free monitoring dashboard", 0), ("Renewal bonus 7%", 7),
]


def main():
    gen = np.random.default_rng(42)
    months = pd.period_range("2024-01", "2025-12", freq="M")
    records = []
    for match_obj in months:
        season = 1 + 0.15 * np.sin(2 * np.pi * (match_obj.month - 1) / 12)
        for cache_key, txt in SEGMENTS.items():
            logo = round(float(txt["base_logo"] * season * gen.normal(1, 0.08)), 2)
            records.append(dict(
                month=str(match_obj), segment=cache_key,
                accounts_start=int(txt["accounts"] * gen.normal(1, 0.01)),
                logo_churn_pct=logo,
                revenue_churn_pct=round(float(logo * gen.uniform(0.8, 1.3)), 2),
                sla_availability_pct=round(float(gen.uniform(99.82, 99.99)), 2),
                mttr_hours=round(float(gen.uniform(3.0, 6.5)), 1),
                top_churn_reason=str(gen.choice(CHURN_REASONS, p=[.3, .2, .2, .15, .1, .05])),
            ))
    pd.DataFrame(records).to_csv(DATA / "facts_monthly.csv", index=False)

    seg_keys = list(SEGMENTS)
    camps = []
    for idx, (offer, disc) in enumerate(OFFERS):
        target = int(gen.integers(80, 400))
        treated = round(float(gen.uniform(0.25, 0.55)), 3)
        control = round(float(gen.uniform(0.10, 0.25)), 3)
        camps.append(dict(
            campaign_id=f"CMP-{idx + 1:02d}", start_month=str(months[1 + 2 * idx]),
            segment=seg_keys[idx % 4], offer=offer, discount_pct=disc,
            target_accounts=target, save_rate_treated=treated, save_rate_control=control,
            uplift_pp=round((treated - control) * 100, 1), cost_keur=int(gen.integers(20, 150)),
        ))
    pd.DataFrame(camps).to_csv(DATA / "facts_campaigns.csv", index=False)


if __name__ == "__main__":
    main()
