"""TelcoNova Decision Intelligence - Streamlit entry point.

    streamlit run app.py
"""
import streamlit as st

from ui.common import get_platform

st.set_page_config(page_title="TelcoNova Decision Intelligence", page_icon=":material/hub:", layout="wide")

platform = get_platform()
if not platform.ready:
    from telconova.build import build

    st.title("Preparing the TelcoNova workspace")
    st.write("First run: simulating the business, training models and indexing documents "
             "(a few minutes, once).")
    with st.status("Building...", expanded=True) as status:
        build(platform, log=st.write)
        status.update(label="Workspace ready", state="complete")
    st.rerun()

pages = st.navigation({
    "Business": [
        st.Page("ui/views/overview.py", title="Executive overview", icon=":material/monitoring:", default=True),
        st.Page("ui/views/copilot.py", title="Copilot", icon=":material/forum:"),
        st.Page("ui/views/retention.py", title="Retention", icon=":material/person_search:"),
        st.Page("ui/views/network.py", title="Network operations", icon=":material/cell_tower:"),
        st.Page("ui/views/knowledge.py", title="Knowledge & inbox", icon=":material/menu_book:"),
    ],
    "Governance": [
        st.Page("ui/views/trust.py", title="Trust center", icon=":material/verified_user:"),
    ],
})

with st.sidebar:
    if platform.gateway.available:
        st.success(f"Model: {platform.gateway.chain[0]}", icon=":material/smart_toy:")
    else:
        st.warning("No model configured: offline keyword mode. See README.", icon=":material/cloud_off:")
    st.caption("All data is synthetic. TelcoNova is a fictive operator.")

pages.run()
