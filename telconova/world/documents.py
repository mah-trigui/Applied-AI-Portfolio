"""Knowledge documents computed from the warehouse, so text and tables agree."""
import pandas as pd

PRICE_WAR_START_DOC = pd.Timestamp("2026-09-01")

POLICIES = {
    "POL-SLA-CREDIT": ("SLA credit policy", """## Eligibility
Business customers with an availability SLA receive a service credit when monthly availability
falls below the contracted level. Below 99.9% the credit is 5% of the monthly fee. Below 99.5%
the credit is 15%. Below 98.0% the credit is 30%.
## Claim process
Credits must be claimed within 30 days of the affected month. The account manager confirms the
availability figure with network operations before approval."""),
    "POL-DISCOUNT": ("Discount approval policy", """## Approval limits
Account managers may grant discounts up to 7% of monthly recurring revenue. Discounts between
7% and 15% need regional sales director approval. Anything above 15% needs the commercial
committee. Price locks of 24 months count as a 5% discount.
## Conditions
No discount may be offered to an account with more than 60 days of unpaid invoices."""),
    "POL-CONTACT": ("Customer contact policy", """## Frequency
A business customer receives at most two retention contacts per quarter. Customers with an open
severity 3 or 4 ticket must not receive marketing offers until the ticket is resolved.
## Consent
Offers are only sent to contacts who agreed to commercial communication."""),
    "POL-DATA": ("Data handling policy", """## Personal data
Emails and phone numbers are redacted before customer messages are sent to any external model
provider. Ticket text is retained for 24 months."""),
    "KPI-CHURN": ("Churn KPI definition", """## Logo churn
Monthly logo churn rate is the number of accounts that churned during the month divided by the
accounts active at the start of that month.
## Revenue churn
Revenue churn is the monthly recurring revenue lost to churned accounts divided by the monthly
recurring revenue of active accounts."""),
    "KPI-MTTR": ("MTTR KPI definition", """## Mean time to repair
MTTR is the average number of hours between incident detection and service restoration,
measured per account per month. The business target is under 4 hours."""),
}


def build_documents(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    monthly = tables["monthly"].merge(tables["accounts"][["account_id", "segment", "region"]], on="account_id")
    monthly["lost_mrr"] = monthly.mrr * monthly.churned
    tickets = tables["tickets"].assign(month=lambda t: t.created.dt.to_period("M").dt.to_timestamp())
    incidents = tables["incidents"].assign(month=lambda t: t.day.dt.to_period("M").dt.to_timestamp())
    docs = []

    for month, frame in monthly.groupby("month"):
        label = month.strftime("%B %Y")
        churn = 100 * frame.churned.mean()
        seg = frame.groupby("segment").churned.mean() * 100
        reg = frame.groupby("region").churned.mean() * 100
        top = tickets[tickets.month == month].category.value_counts().head(3)
        inc = incidents[incidents.month == month]
        worst = inc.groupby("region").duration_h.sum().sort_values(ascending=False)
        body = (
            f"## Headline {label}\n"
            f"In {label}, {len(frame):,} accounts were active. Logo churn was {churn:.2f}% "
            f"({int(frame.churned.sum())} accounts). Revenue churn was "
            f"{100 * frame.lost_mrr.sum() / frame.mrr.sum():.2f}%. Monthly recurring revenue was EUR {frame.mrr.sum():,.0f}.\n"
            f"## Churn by segment in {label}\n"
            + " ".join(f"{s} churn was {v:.2f}%." for s, v in seg.items())
            + f"\n## Churn by region in {label}\n"
            + " ".join(f"{r} region churn was {v:.2f}%." for r, v in reg.items())
            + f"\n## Service and support in {label}\n"
            f"Top ticket categories: " + ", ".join(f"{c} ({n})" for c, n in top.items()) + ". "
            f"Network incidents: {len(inc)}, {inc.duration_h.sum():.1f} outage hours in total; "
            + (f"the most affected region was {worst.index[0]} with {worst.iloc[0]:.1f} hours."
               if len(worst) else "no region was affected.")
            + f" Average availability was {frame.sla_pct.mean():.3f}% and mean time to repair {frame.mttr_h.mean():.1f} hours."
        )
        docs.append((f"RPT-{month:%Y-%m}", f"Monthly retention report {label}", "report", month, body))

    outcomes = tables["assignments"].merge(
        tables["accounts"][["account_id", "churn_month"]], on="account_id")
    outcomes["churn3"] = (outcomes.churn_month >= outcomes.month) & (
        outcomes.churn_month <= outcomes.month + pd.DateOffset(months=3))
    for row in tables["campaigns"].itertuples():
        group = outcomes[outcomes.campaign_id == row.campaign_id].groupby("treated").churn3.agg(["mean", "size"])
        treated, control = group.loc[True], group.loc[False]
        diff = 100 * (control["mean"] - treated["mean"])
        verdict = "reduced churn" if diff > 0.5 else "increased churn" if diff < -0.5 else "had no clear effect"
        body = (
            f"## Design\n{row.campaign_id} offered a {row.offer_name} ({row.offer}) in {row.month:%B %Y} "
            f"at EUR {row.cost_eur:.0f} per account. {int(treated['size'])} accounts received the offer and "
            f"{int(control['size'])} formed a random control group.\n"
            f"## Result\nThree-month churn was {100 * treated['mean']:.1f}% with the offer and "
            f"{100 * control['mean']:.1f}% without it. The offer {verdict} "
            f"({abs(diff):.1f} percentage points)."
        )
        docs.append((row.campaign_id, f"Campaign review {row.campaign_id}: {row.offer_name}",
                     "campaign", row.month, body))

    docs += [("INC-2026-NORTH", "Incident review: North fibre instability 2026", "incident",
              pd.Timestamp("2026-08-01"),
              "## What happened\nBetween May and August 2026 the North region suffered repeated fibre cuts "
              "linked to road construction works near two aggregation routes.\n## Impact\nBusiness customers "
              "reported dropped calls and offline payment terminals. Support volume rose sharply.\n## Actions\n"
              "Reroute the two aggregation paths, add a protected ring, and offer a service recovery package "
              "to affected accounts before their renewal."),
             ("MKT-2026-PRICE", "Market note: competitor price campaign", "market", PRICE_WAR_START_DOC,
              "## Situation\nFrom September 2026 competitors Nexatel, Blueline and FibreOne run aggressive "
              "price offers to small and mid-sized businesses.\n## Guidance\nPrefer a price lock for price "
              "sensitive accounts within the discount policy. Do not send gifts to satisfied stable accounts.")]
    docs += [(key, title, "policy", pd.Timestamp("2025-01-01"), body) for key, (title, body) in POLICIES.items()]
    return pd.DataFrame(docs, columns=["doc_id", "title", "kind", "month", "body"])
