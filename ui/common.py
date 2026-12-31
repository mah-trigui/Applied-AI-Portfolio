"""Shared UI helpers."""
import threading

import altair as alt
import pandas as pd
import streamlit as st

from telconova.platform import Platform

TEAL, PLUM, AMBER, GREY = "#0E7C7B", "#6D2E5C", "#D98E04", "#8A9BA8"


@st.cache_resource(show_spinner="Loading TelcoNova...")
def get_platform() -> Platform:
    platform = Platform()
    if platform.ready:  # importing torch can take a minute on some PCs: do it in the background
        threading.Thread(target=lambda: platform.retriever.search("warm up", k=1), daemon=True).start()
    return platform


def page_header(title: str, subtitle: str):
    st.title(title)
    st.caption(subtitle)


def money(value: float) -> str:
    return f"EUR {value / 1e6:.2f}M" if abs(value) >= 1e6 else f"EUR {value:,.0f}"


def line(frame: pd.DataFrame, x: str, y: str, color: str | None = None, title: str = "", height=260, fmt=None):
    enc = {"x": alt.X(f"{x}:T", title=None), "y": alt.Y(f"{y}:Q", title=title, axis=alt.Axis(format=fmt) if fmt else alt.Axis())}
    if color:
        enc["color"] = alt.Color(f"{color}:N", title=None, legend=alt.Legend(orient="top"),
                                 scale=alt.Scale(range=[PLUM, AMBER, GREY, TEAL, "#17252F"]))
    return alt.Chart(frame).mark_line(point=not color).encode(**enc, tooltip=list(frame.columns)).properties(height=height)


def bars(frame: pd.DataFrame, x: str, y: str, title: str = "", height=260, color=TEAL):
    return alt.Chart(frame).mark_bar(color=color, cornerRadiusEnd=4).encode(
        x=alt.X(f"{x}:Q", title=title),         y=alt.Y(f"{y}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
        tooltip=list(frame.columns)).properties(height=height)


def show_tool_result(name: str, result: dict):
    """Render a tool result as a table or documents."""
    if "error" in result:
        st.error(result["error"])
    elif name == "search_knowledge":
        for doc in result.get("documents", []):
            st.markdown(f"**{doc['id']}**")
            st.caption(doc["text"][:500])
    elif name == "account_risk":
        st.json(result)
    else:
        if sql := result.get("sql"):
            st.code(sql, language="sql")
        summary = {k: v for k, v in result.items() if k not in ("rows", "sql")}
        st.caption(" · ".join(f"{k.replace('_', ' ')}: {v}" for k, v in summary.items()))
        if rows := result.get("rows"):
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
