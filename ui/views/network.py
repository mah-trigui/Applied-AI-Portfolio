import altair as alt
import pandas as pd
import streamlit as st

from telconova.ml.quality import site_findings
from ui.common import PLUM, TEAL, get_platform, page_header

platform = get_platform()
page_header("Network operations", "Field capacity, incidents and site registry health")

capacity_tab, map_tab, registry_tab = st.tabs(["Demand & capacity", "Sites & incidents", "Registry quality"])

with capacity_tab:
    forecasts = platform.artifacts["forecast"]
    region = st.segmented_control("Region", sorted(forecasts), default="North", required=True)
    result = forecasts[region]
    capacity = result["technicians"] * 40
    future = result["forecast"]
    history = platform.warehouse.query(
        "SELECT week, actual_hours FROM demand WHERE region = ? AND week >= '2025-07-01' ORDER BY week", [region])
    peak = int(-(-future.forecast.max() // 40))
    a, b, c, d = st.columns(4)
    a.metric("Forecast model", result["champion"], border=True, help="Best MASE in rolling-origin backtests.")
    b.metric("Backtest error (MAPE)", f"{result['stats'][result['champion']]['mape']:.1%}", border=True)
    c.metric("Technicians needed at peak", peak, f"{peak - result['technicians']:+d} vs {result['technicians']} today",
             delta_color="inverse", border=True,
             help=f"{int((future.forecast > capacity).sum())} of {len(future)} weeks exceed {capacity:,} hours.")
    d.metric("Held-out interval coverage", f"{result['coverage']:.0%}", "target 80%", delta_color="off",
             delta_arrow="off", border=True)
    band = alt.Chart(future).mark_area(opacity=0.25, color=TEAL).encode(x="week:T", y="low:Q", y2="high:Q")
    actual = alt.Chart(history).mark_line(color="#17252F").encode(
        x=alt.X("week:T", title=None), y=alt.Y("actual_hours:Q", title="Field hours per week"))
    predicted = alt.Chart(future).mark_line(color=TEAL, strokeDash=[6, 3]).encode(x="week:T", y="forecast:Q")
    limit = alt.Chart(pd.DataFrame({"y": [capacity]})).mark_rule(color=PLUM).encode(y="y:Q")
    st.altair_chart((actual + band + predicted + limit).properties(height=320), width="stretch")
    st.caption("Black: actual. Dashed: forecast with empirical interval. Purple: technician capacity.")
    with st.expander("Model comparison (rolling-origin backtest)"):
        st.dataframe(pd.DataFrame(result["stats"]).T.round(3), width="stretch")

with map_tab:
    sites = platform.warehouse.query("SELECT site_id, region, tech, status, lat, lon, capacity_ports, used_ports "
                                     "FROM sites WHERE lat BETWEEN 30 AND 40 AND lon BETWEEN 7 AND 12")
    colors = {"active": "#0E7C7B99", "degraded": "#D98E04", "maintenance": "#6D2E5C", "planned": "#8A9BA8"}
    st.map(sites.assign(color=sites.status.map(colors)), latitude="lat", longitude="lon", color="color", size=600)
    st.caption("Teal active · amber degraded · purple maintenance · grey planned (fictive locations)")
    incidents = platform.warehouse.query("SELECT day, region, kind, duration_h, sites_affected FROM incidents "
                                         "ORDER BY day DESC LIMIT 25")
    st.dataframe(incidents, hide_index=True, width="stretch")

with registry_tab:
    all_sites = platform.warehouse.query("SELECT * FROM sites")
    findings = site_findings(all_sites)
    a, b = st.columns(2)
    a.metric("Sites checked", len(all_sites), border=True)
    b.metric("Findings", len(findings), border=True)
    st.dataframe(findings.groupby(["rule", "severity", "action"]).size().rename("rows").reset_index(),
                 hide_index=True, width="stretch")
    st.dataframe(findings, hide_index=True, width="stretch")
    st.download_button("Download findings", findings.to_csv(index=False), "site_findings.csv",
                       icon=":material/download:")
