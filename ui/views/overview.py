import altair as alt
import streamlit as st

from ui.common import PLUM, TEAL, bars, get_platform, line, money, page_header

platform = get_platform()
page_header("Executive overview", "December 2026 · business health, what changed and where to act")


@st.cache_data
def load():
    w = platform.warehouse
    trend = w.query("SELECT month, 100 * AVG(churned::INT) churn_pct, SUM(mrr) mrr, COUNT(*) accounts, "
                    "SUM(mrr * churned::INT) lost_mrr FROM monthly GROUP BY 1 ORDER BY 1")
    by_segment = w.query("SELECT month, segment, 100 * AVG(churned::INT) churn_pct FROM monthly "
                         "JOIN accounts USING (account_id) WHERE month >= '2025-07-01' GROUP BY 1, 2 ORDER BY 1")
    region = w.query("SELECT region, 100 * AVG(churned::INT) churn_pct FROM monthly JOIN accounts "
                     "USING (account_id) WHERE month >= '2026-10-01' GROUP BY 1 ORDER BY 2 DESC")
    outages = w.query("SELECT date_trunc('month', day)::TIMESTAMP AS month, region, SUM(duration_h) outage_h "
                      "FROM incidents WHERE day >= '2025-07-01' GROUP BY 1, 2 ORDER BY 1")
    return trend, by_segment, region, outages


trend, by_segment, region, outages = load()
now, before = trend.iloc[-1], trend.iloc[-4]
at_risk = (platform.scored.risk * platform.scored.mrr).sum()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Active accounts", f"{int(now.accounts):,}", f"{int(now.accounts - before.accounts):+,} in 3 months",
          border=True, chart_data=trend.accounts.tail(18).tolist())
c2.metric("Monthly recurring revenue", money(now.mrr), f"{100 * (now.mrr / before.mrr - 1):+.1f}% in 3 months",
          border=True, chart_data=trend.mrr.tail(18).tolist())
c3.metric("Monthly logo churn", f"{now.churn_pct:.2f}%", f"{now.churn_pct - before.churn_pct:+.2f} pts",
          delta_color="inverse", border=True, chart_data=trend.churn_pct.tail(18).tolist())
c4.metric("Revenue at risk (3 months)", money(at_risk), f"{at_risk / now.mrr:.1%} of monthly revenue",
          delta_color="off", delta_arrow="off", border=True,
          help="Monthly revenue of accounts expected to leave within 3 months (probability x revenue).")

left, right = st.columns([3, 2])
with left:
    st.subheader("Churn by segment")
    st.altair_chart(line(by_segment, "month", "churn_pct", "segment", "Monthly logo churn %"), width="stretch")
with right:
    st.subheader("Last quarter by region")
    st.altair_chart(bars(region, "churn_pct", "region", "Monthly logo churn %", color=PLUM), width="stretch")

st.subheader("Network outage hours by region")
st.altair_chart(alt.Chart(outages).mark_bar().encode(
    x=alt.X("yearmonth(month):O", title=None), y=alt.Y("outage_h:Q", title="Outage hours"),
    color=alt.Color("region:N", scale=alt.Scale(range=[PLUM, "#A7C4C2", TEAL, "#D98E04", "#8A9BA8"]),
                    legend=alt.Legend(orient="top", title=None))).properties(height=230), width="stretch")

st.subheader("Where to act")
options = platform.options
a, b, c = st.columns(3)
with a.container(border=True):
    st.markdown("**Retention**")
    st.write(f"{len(options):,} accounts have a positive expected value from an offer "
             f"({money(options.expected_value.sum())} over 12 months).")
    st.page_link("ui/views/retention.py", label="Plan a campaign", icon=":material/arrow_forward:")
with b.container(border=True):
    st.markdown("**Ask why churn moved**")
    st.write("The copilot can search the incident and market reviews and query the warehouse.")
    st.page_link("ui/views/copilot.py", label="Open the copilot", icon=":material/arrow_forward:")
with c.container(border=True):
    st.markdown("**Field capacity**")
    over = [r for r, v in platform.artifacts["forecast"].items()
            if (v["forecast"].forecast > v["technicians"] * 40).any()]
    st.write(f"Forecast exceeds capacity in: {', '.join(over)}." if over else
             "Forecast demand stays within technician capacity.")
    st.page_link("ui/views/network.py", label="Check network operations", icon=":material/arrow_forward:")
