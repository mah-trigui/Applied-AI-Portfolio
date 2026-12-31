import altair as alt
import pandas as pd
import streamlit as st

from telconova.agent.tools import ActionStore
from telconova.world.simulate import OFFERS
from ui.common import AMBER, GREY, TEAL, bars, get_platform, money, page_header

platform = get_platform()
page_header("Retention", "Who is at risk, why, and which offer is worth making")

scored = platform.scored
segment_col, region_col, _ = st.columns([1, 1, 2])
segment = segment_col.selectbox("Segment", ["All"] + sorted(scored.segment.astype(str).unique()))
region = region_col.selectbox("Region", ["All"] + sorted(scored.region.astype(str).unique()))
segment, region = (None if v == "All" else v for v in (segment, region))
view = platform.filter_accounts(scored, segment, region)

risk_tab, account_tab, plan_tab = st.tabs(["Risk list", "Account 360", "Campaign planner"])

with risk_tab:
    a, b, c = st.columns(3)
    a.metric("Accounts in view", f"{len(view):,}", border=True)
    b.metric("Average 3-month churn risk", f"{view.risk.mean():.1%}", border=True)
    c.metric("Accounts at 2x average risk or more", f"{(view.risk >= 2 * scored.risk.mean()).sum():,}", border=True)
    table = view.sort_values("risk", ascending=False).head(200)
    st.dataframe(table[["account_id", "name", "segment", "region", "mrr", "risk", "tickets_3m", "late_6m"]],
                 hide_index=True, width="stretch", column_config={
                     "risk": st.column_config.ProgressColumn("Churn risk", min_value=0, max_value=1, format="percent"),
                     "mrr": st.column_config.NumberColumn("MRR (EUR)", format="%.0f"),
                     "tickets_3m": "Tickets 3m", "late_6m": "Late payments 6m"})
    st.download_button("Download CSV", table.to_csv(index=False), "at_risk_accounts.csv", icon=":material/download:")

with account_tab:
    ranked = view.sort_values("risk", ascending=False)
    labels = dict(zip(ranked.account_id, ranked.account_id + " · " + ranked["name"]))
    chosen = st.selectbox("Account", list(labels), format_func=labels.get)
    if chosen:
        profile = platform.account_profile(chosen)
        a, b, c = st.columns(3)
        a.metric("Churn risk (3 months)", f"{profile['churn_risk_3m']:.1%}",
                 f"{profile['churn_risk_3m'] - profile['portfolio_average_risk']:+.1%} vs average",
                 delta_color="inverse", border=True)
        b.metric("Monthly revenue", money(profile["mrr_eur"]), profile["segment"], delta_color="off",
                 delta_arrow="off", border=True)
        offer = profile["recommended_offer"]
        blocked = profile["offer_blocked_by_policy"]
        c.metric("Recommended action",
                 OFFERS[offer["offer"]][0] if offer else "Fix the issue first" if blocked else "No offer",
                 f"{money(offer['expected_value_eur'])} expected" if offer else
                 f"policy: {blocked}" if blocked else "no positive expected value",
                 delta_color="off", delta_arrow="off", border=True)
        left, right = st.columns(2)
        with left:
            st.markdown("**What raises this risk**")
            if profile["drivers"]:
                st.altair_chart(bars(pd.DataFrame(profile["drivers"]), "risk_points", "factor",
                                     "Risk points vs a typical account", 200, AMBER), width="stretch")
                st.caption("What-if estimate: risk change if each factor were typical. Not causal.")
            else:
                st.write("No single factor stands out.")
        with right:
            st.markdown("**Recent tickets**")
            if not profile["tickets"]:
                st.write("No tickets.")
            for t in profile["tickets"]:
                st.markdown(f"`{t['date']}` **{t['category']}** (severity {t['severity']})  \n{t['text']}")
        history = platform.warehouse.query(
            "SELECT month, mrr, data_gb, tickets FROM monthly WHERE account_id = ? ORDER BY month", [chosen])
        st.altair_chart(alt.Chart(history).mark_area(color=TEAL, opacity=0.6).encode(
            x=alt.X("month:T", title=None), y=alt.Y("data_gb:Q", title="Monthly data (GB)"),
            tooltip=["month", "data_gb", "tickets"]).properties(height=180), width="stretch")

with plan_tab:
    st.markdown("Targets accounts whose **behaviour is likely to change** with an offer (uplift), not just the "
                "riskiest. Accounts with a recent severity 3+ ticket or repeated late payments are excluded by policy.")
    budget = st.slider("Campaign budget (EUR)", 2000, 100_000, 20_000, step=1000)
    plan = platform.plan(budget, segment, region)
    if plan.empty:
        st.info("No account has a positive expected value with these filters.")
    else:
        a, b, c, d = st.columns(4)
        a.metric("Accounts", f"{len(plan):,}", border=True)
        b.metric("Cost", money(plan.cost.sum()), border=True)
        c.metric("Expected net value (12 months)", money(plan.expected_value.sum()), border=True)
        d.metric("Expected accounts saved", f"{plan.uplift.sum():.0f}", border=True)
        if plan.cost.sum() < 0.8 * budget:
            st.info(f"Only {len(plan)} accounts justify an offer at current prices; the rest of the budget "
                    "would lose money.", icon=":material/savings:")
        frontier = pd.DataFrame([{"budget": b, "value": platform.plan(b, segment, region).expected_value.sum()}
                                 for b in range(0, 100_001, 10_000)])
        left, right = st.columns(2)
        with left:
            st.markdown("**Value by budget**")
            st.altair_chart(alt.Chart(frontier).mark_line(point=True, color=TEAL).encode(
                x=alt.X("budget:Q", title="Budget EUR"), y=alt.Y("value:Q", title="Expected net value EUR"))
                .properties(height=220), width="stretch")
        with right:
            st.markdown("**Offer mix**")
            mix = plan.offer.map(lambda o: OFFERS[o][0]).value_counts().rename_axis("offer").reset_index(name="accounts")
            st.altair_chart(bars(mix, "accounts", "offer", "Accounts", 220, GREY), width="stretch")
        st.dataframe(plan[["account_id", "name", "segment", "region", "offer", "risk", "uplift", "expected_value"]]
                     .round(3), hide_index=True, width="stretch", height=280)
        note = st.text_input("Note for account managers", "Quarterly retention wave")
        if st.button("Approve and save action list", type="primary", icon=":material/task_alt:"):
            batch = f"BATCH-{pd.Timestamp.now():%Y%m%d%H%M%S}"
            ActionStore(platform.settings.var_dir).add(batch, plan, note)
            st.success(f"Saved {batch} with {len(plan)} accounts.")
    batches = ActionStore(platform.settings.var_dir).batches()
    if batches:
        st.markdown("**Approved lists**")
        st.dataframe(pd.DataFrame(batches, columns=["batch", "accounts", "cost", "expected value", "note"]),
                     hide_index=True, width="stretch")
