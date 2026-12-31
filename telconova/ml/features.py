"""Point-in-time account features: only data up to month t, labels after t."""
import pandas as pd

NUMERIC = ["tenure_m", "mrr", "mrr_change", "data_change", "tickets_3m", "negative_3m", "late_6m",
           "sla_3m", "mttr_3m", "price_tickets_6m", "outage_tickets_3m", "competitor_6m",
           "max_severity_3m", "resolution_3m", "region_outage_h_3m", "n_products", "n_sites", "offers_6m"]
CATEGORICAL = ["segment", "region", "industry"]
FEATURES = NUMERIC + CATEGORICAL
LABELS = {
    "tenure_m": "Tenure (months)", "mrr": "Monthly revenue", "mrr_change": "Revenue trend",
    "data_change": "Usage trend", "tickets_3m": "Tickets (3m)", "negative_3m": "Negative tickets (3m)",
    "late_6m": "Late payments (6m)", "sla_3m": "Availability (3m)", "mttr_3m": "Repair time (3m)",
    "price_tickets_6m": "Price tickets (6m)", "outage_tickets_3m": "Outage tickets (3m)",
    "competitor_6m": "Competitor mentions (6m)", "max_severity_3m": "Worst severity (3m)",
    "resolution_3m": "Resolution hours (3m)", "region_outage_h_3m": "Regional outage hours (3m)",
    "n_products": "Products", "n_sites": "Sites", "segment": "Segment", "region": "Region",
           "industry": "Industry", "offers_6m": "Offers received (6m)",
}

_SQL = """
WITH m AS (
  SELECT account_id, month, mrr, data_gb, tickets, negative_tickets, late_payment::INT late,
         sla_pct, mttr_h, churned,
         AVG(mrr) OVER prev3 mrr_prev, AVG(data_gb) OVER prev6 data_prev,
         SUM(tickets) OVER w3 tickets_3m, SUM(negative_tickets) OVER w3 negative_3m,
         SUM(late_payment::INT) OVER w6 late_6m, AVG(sla_pct) OVER w3 sla_3m, AVG(mttr_h) OVER w3 mttr_3m,
         MAX(churned::INT) OVER next3 churn_3m
  FROM monthly
  WINDOW w3 AS (PARTITION BY account_id ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW),
         w6 AS (PARTITION BY account_id ORDER BY month ROWS BETWEEN 5 PRECEDING AND CURRENT ROW),
         prev3 AS (PARTITION BY account_id ORDER BY month ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING),
         prev6 AS (PARTITION BY account_id ORDER BY month ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING),
         next3 AS (PARTITION BY account_id ORDER BY month ROWS BETWEEN 1 FOLLOWING AND 3 FOLLOWING)
),
t AS (
  SELECT account_id, date_trunc('month', created)::TIMESTAMP AS month,
         COUNT(*) FILTER (category = 'price') price_n, COUNT(*) FILTER (category = 'outage') outage_n,
         COUNT(*) FILTER (regexp_matches(text, 'Nexatel|Blueline|FibreOne')) competitor_n,
         MAX(severity) sev, AVG(resolution_h) res
  FROM tickets GROUP BY 1, 2
),
o AS (SELECT region, date_trunc('month', day)::TIMESTAMP AS month, SUM(duration_h) h FROM incidents GROUP BY 1, 2),
g AS (SELECT account_id, month, COUNT(*) n FROM assignments WHERE treated GROUP BY 1, 2),
base AS (
  SELECT m.*, a.segment, a.region, a.industry, a.n_products, a.n_sites,
         COALESCE(g.n, 0) offer_n,
         date_diff('month', a.start_month, m.month) AS tenure_m,
         COALESCE(t.price_n, 0) price_n, COALESCE(t.outage_n, 0) outage_n,
         COALESCE(t.competitor_n, 0) competitor_n, t.sev, t.res, COALESCE(o.h, 0) outage_h
  FROM m JOIN accounts a USING (account_id)
  LEFT JOIN t ON t.account_id = m.account_id AND t.month = m.month
  LEFT JOIN o ON o.region = a.region AND o.month = m.month
  LEFT JOIN g ON g.account_id = m.account_id AND g.month = m.month
)
SELECT account_id, month, churned, churn_3m, tenure_m, mrr,
       mrr / NULLIF(mrr_prev, 0) - 1 AS mrr_change, data_gb / NULLIF(data_prev, 0) - 1 AS data_change,
       tickets_3m, negative_3m, late_6m, sla_3m, mttr_3m,
       SUM(price_n) OVER w6 price_tickets_6m, SUM(outage_n) OVER w3 outage_tickets_3m,
       SUM(competitor_n) OVER w6 competitor_6m, COALESCE(MAX(sev) OVER w3, 0) max_severity_3m,
       AVG(res) OVER w3 resolution_3m, SUM(outage_h) OVER w3 region_outage_h_3m,
       n_products, n_sites, SUM(offer_n) OVER w6 offers_6m, segment, region, industry
FROM base
WINDOW w3 AS (PARTITION BY account_id ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW),
       w6 AS (PARTITION BY account_id ORDER BY month ROWS BETWEEN 5 PRECEDING AND CURRENT ROW)
ORDER BY account_id, month
"""


def load_features(warehouse) -> pd.DataFrame:
    """Rows for accounts still active at month t. churn_3m is NaN when unknown."""
    df = warehouse.query(_SQL)
    last_labelled = df.month.max() - pd.DateOffset(months=3)
    df.loc[df.month > last_labelled, "churn_3m"] = float("nan")
    df.loc[(df.month <= last_labelled) & df.churn_3m.isna(), "churn_3m"] = 0
    df = df[~df.churned].drop(columns="churned").reset_index(drop=True)
    for col in CATEGORICAL:
        df[col] = pd.Categorical(df[col], categories=sorted(df[col].unique()))
    df[NUMERIC] = df[NUMERIC].astype(float)
    return df
