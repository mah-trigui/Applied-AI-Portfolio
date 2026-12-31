import uuid

import streamlit as st

from telconova.agent.copilot import Copilot
from ui.common import get_platform, page_header, show_tool_result

platform = get_platform()


@st.cache_resource
def get_copilot():
    return Copilot(platform)


copilot = get_copilot()
page_header("Copilot", "Ask in plain language. It queries the warehouse, searches documents, scores accounts, "
                       "forecasts demand and prepares campaigns. Actions need your approval.")
if copilot.mode == "offline":
    st.info("Offline mode: a keyword planner picks the tool. Configure a model for real reasoning.",
            icon=":material/info:")

state = st.session_state
state.setdefault("thread", uuid.uuid4().hex)
state.setdefault("chat", [])

EXAMPLES = ["Why did churn rise in the North this summer?", "Which SME accounts are most likely to leave?",
            "Show churn by segment", "Plan retention with a 15000 EUR budget",
            "Will the South team have enough capacity?"]
with st.sidebar:
    if st.button("New conversation", icon=":material/add:", width="stretch"):
        state.thread, state.chat = uuid.uuid4().hex, []
        st.rerun()


def show(turn):
    for event in turn["events"]:
        with st.expander(f"Tool: {event['tool']}  {event['arguments']}", icon=":material/build:"):
            show_tool_result(event["tool"], event["result"])
    if turn["answer"]:
        st.markdown(turn["answer"])
    elif turn["pending"] is not None or turn.get("awaiting"):
        st.markdown("I prepared a campaign list. It is saved only if you approve it.")
    if turn["unsupported"]:
        st.warning("Check these figures, they are not in any tool result: " + ", ".join(turn["unsupported"]),
                   icon=":material/warning:")


def record(turn):
    state.chat.append({"role": "assistant", "answer": turn.answer, "events": turn.events,
                       "pending": turn.pending, "awaiting": turn.pending is not None,
                       "unsupported": turn.unsupported_numbers})


def run(action):
    with st.chat_message("assistant"), st.status("Working...", expanded=False) as status:
        def on_event(node, change):
            if node == "model":
                for call in change["messages"][-1].get("tool_calls", []):
                    status.update(label=f"Calling {call['function']['name']}...")
        turn = action(on_event)
        status.update(label="Done", state="complete")
    record(turn)


for item in state.chat:
    with st.chat_message(item["role"]):
        if item["role"] == "user":
            st.markdown(item["text"])
        else:
            show(item)

pending = copilot.pending(state.thread)
if pending:
    args = pending["arguments"]
    with st.container(border=True):
        st.markdown(f"**Approval needed:** create a campaign list with a budget of EUR {args.get('budget_eur', 0):,.0f}"
                    + "".join(f", {k} {args[k]}" for k in ("segment", "region") if args.get(k)))
        preview = platform.plan(float(args.get("budget_eur", 1)), args.get("segment"), args.get("region"))
        st.dataframe(preview[["account_id", "name", "offer", "cost", "expected_value"]].round(0),
                     hide_index=True, height=220, width="stretch")
        yes, no = st.columns(2)
        decision = True if yes.button("Approve and save", type="primary", width="stretch") else \
            False if no.button("Reject", width="stretch") else None
    if decision is not None:
        state.chat[-1]["pending"] = None
        run(lambda on_event: copilot.resume(state.thread, decision, on_event))
        st.rerun()

question = st.chat_input("Ask about churn, customers, policies or capacity", disabled=bool(pending))
if not state.chat and not question:
    choice = st.pills("Try one", EXAMPLES, label_visibility="collapsed")
    question = choice
if question:
    state.chat.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)
    run(lambda on_event: copilot.ask(question, state.thread, on_event))
    st.rerun()
