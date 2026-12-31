import streamlit as st

from telconova.agent.intake import extract_ticket
from telconova.llm import LLMError
from telconova.rag.answer import ABSTAIN
from ui.common import get_platform, page_header

platform = get_platform()
page_header("Knowledge & inbox", "Cited answers from company documents, and triage of incoming customer messages")

ask_tab, inbox_tab, library_tab = st.tabs(["Ask the documents", "Customer inbox", "Library"])

with ask_tab:
    question = st.text_input("Question", "What discount can an account manager grant without approval?")
    if st.button("Answer", type="primary", icon=":material/search:") and question:
        answerer = platform.answerer
        with st.spinner("Searching..."):
            chunks = answerer.retrieve(question)
        if not chunks:
            st.info(ABSTAIN, icon=":material/do_not_disturb:")
        else:
            answer = None
            if platform.gateway.available:
                try:
                    with st.container(border=True):
                        text = st.write_stream(platform.gateway.stream(answerer.messages(question, chunks)))
                    answer = answerer.verify(question, text, chunks, "llm")
                except LLMError as exc:
                    st.warning(f"Model unavailable, quoting sources instead. ({exc})")
            if answer is None:
                answer = answerer.verify(question, answerer.extractive(question, chunks), chunks, "extractive")
                with st.container(border=True):
                    st.markdown(answer.text)
            if answer.abstained:
                st.badge("No answer in the documents", color="gray")
            elif answer.verified:
                st.badge("Citations and numbers verified against sources", icon=":material/check:", color="green")
            else:
                problems = [f"unknown citations {answer.unknown_citations}"] if answer.unknown_citations else []
                if answer.unsupported_numbers:
                    problems.append(f"numbers not found in sources: {answer.unsupported_numbers}")
                st.badge("Needs review: " + "; ".join(problems), icon=":material/warning:", color="orange")
            for chunk in chunks:
                section = chunk.text.split("\n")[1]
                with st.expander(f"{chunk.doc_id} · {section}"):
                    st.write(chunk.text)

with inbox_tab:
    message = st.text_area("Paste a customer message", height=140, value=(
        "Hello, our line has been down again since this morning and nobody called us back. "
        "Blueline offered us the same bandwidth for much less, we may switch if this is not fixed. "
        "Please contact me at it.manager@client.example or +216 55 123 456."))
    if st.button("Triage", type="primary", icon=":material/inbox:") and message:
        with st.spinner("Reading..."):
            ticket, info = extract_ticket(platform, message)
        if info["injection_flag"]:
            st.error("This message contains instructions aimed at the AI. Review it manually.")
        a, b, c = st.columns(3)
        a.metric("Category", ticket.category, border=True)
        b.metric("Severity", f"{ticket.severity} / 4", border=True)
        c.metric("Sentiment", ticket.sentiment, border=True)
        if ticket.churn_signals:
            st.warning("Churn signals: " + " | ".join(ticket.churn_signals)
                       + (f" (competitor: {ticket.competitor})" if ticket.competitor else ""),
                       icon=":material/flag:")
        if ticket.severity >= 3:
            st.info("Policy POL-CONTACT: no marketing offers while this ticket is open.", icon=":material/policy:")
        st.caption(f"Extracted by {'the language model' if info['mode'] == 'llm' else 'keyword rules'}"
                   + (" · personal data redacted before processing" if info["redacted"] else ""))
        st.json(ticket.model_dump())

with library_tab:
    docs = platform.warehouse.query("SELECT doc_id, title, kind, month, body FROM documents ORDER BY month DESC")
    kind = st.pills("Type", sorted(docs.kind.unique()), selection_mode="single")
    shown = docs[docs.kind == kind] if kind else docs
    pick = st.selectbox("Document", shown.doc_id, format_func=lambda d: f"{d} · {docs.set_index('doc_id').title[d]}")
    if pick:
        st.markdown(docs.set_index("doc_id").body[pick])
