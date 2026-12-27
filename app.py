"""Part E4: Offline Streamlit care console using guard rails and selected RAG configuration."""
import json

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer_question, build_store


@st.cache_resource
def load_rag():
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        choice = json.load(f)
    store = build_store(strategy=choice["strategy"])
    return store, choice


def main():
    st.title("Airtel Care and Retention Desk")
    store, choice = load_rag()

    if "history" not in st.session_state:
        st.session_state.history = []

    question = st.text_input("Ask the care desk", key="question")
    if st.button("Ask", key="ask"):
        decision = guard(question)
        if decision != "allow":
            outcome = f"Blocked: {decision}"
            st.warning(outcome)
        else:
            outcome = answer_question(
                question,
                store,
                k=choice["k"],
                threshold=choice["threshold"],
            )
            if outcome in (FALLBACK, REFUSAL):
                st.error(outcome)
            else:
                st.success(outcome)
        st.session_state.history.append({"question": question, "outcome": outcome})

    st.sidebar.markdown("### Session History")
    for entry in st.session_state.history:
        st.sidebar.markdown(f"**Q:** {entry['question']}")
        st.sidebar.markdown(f"**A:** {entry['outcome']}")
        st.sidebar.divider()


if __name__ == "__main__":
    main()
