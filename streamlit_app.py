"""Streamlit UI for the Actual AI support-routing agent.

Run with: streamlit run streamlit_app.py
"""
import logging
from datetime import datetime, timezone

import streamlit as st

from agent import store
from agent.core import Agent

log = logging.getLogger("actual_ai.streamlit")


st.set_page_config(
    page_title="Actual AI Support Router",
    page_icon="AI",
    layout="centered",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading the intent model...")
def load_agent():
    return Agent()


def reset_conversation():
    st.session_state.messages = []


st.title("Actual AI Support Router")
st.caption("Private-by-default banking support triage with human escalation safeguards.")

with st.sidebar:
    st.header("Session")
    user_id = st.text_input("User ID", value=st.session_state.get("user_id", "demo-user"),
                            max_chars=64, help="Use a stable non-sensitive identifier.")
    st.session_state.user_id = user_id.strip() or "demo-user"
    st.divider()
    st.write("**Model**")
    try:
        sidebar_agent = load_agent()
        st.code(sidebar_agent.model.meta["version"], language="text")
        st.caption(f"Memory: {sidebar_agent.memory.name}")
    except Exception as exc:
        log.exception("failed to load agent: %s", exc)
        st.error("The model is not ready yet.")
        st.caption("Run `python -m agent.train` before starting Streamlit.")
    if st.button("Clear conversation", use_container_width=True):
        reset_conversation()
        st.rerun()
    st.divider()
    st.caption("Do not enter passwords, PINs, CVVs, OTPs, or full card numbers.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for item in st.session_state.messages:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])
        if item.get("result"):
            result = item["result"]
            cols = st.columns(3)
            cols[0].metric("Intent", result["intent"])
            cols[1].metric("Confidence", f'{result["confidence"]:.1%}')
            cols[2].metric("Action", result["action"])
            if result.get("warnings"):
                st.caption("Warnings: " + ", ".join(result["warnings"]))

prompt = st.chat_input("Describe the support issue...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        agent = load_agent()
        with st.chat_message("assistant"):
            with st.spinner("Routing your message..."):
                result = agent.handle(st.session_state.user_id, prompt)
            reply = result.get("reply") or (
                "Your request has been routed for human review. A support teammate will help with the next step."
                if result["action"] == "human_review"
                else "Your request has been classified and routed. A support teammate can follow up if needed."
            )
            st.markdown(reply)
            cols = st.columns(3)
            cols[0].metric("Intent", result["intent"])
            cols[1].metric("Confidence", f'{result["confidence"]:.1%}')
            cols[2].metric("Action", result["action"])
            if result.get("alternatives"):
                with st.expander("Alternative classifications"):
                    st.json(result["alternatives"])
            if result.get("warnings"):
                st.warning("; ".join(result["warnings"]))
            st.caption(f'Prediction ID: `{result["prediction_id"]}`')

            st.session_state.messages.append({"role": "assistant", "content": reply, "result": result})
            st.session_state.last_prediction_id = result["prediction_id"]
            st.session_state.last_intent = result["intent"]
    except Exception as exc:
        log.exception("failed to handle Streamlit message: %s", exc)
        st.error("The agent could not process this message.")

if st.session_state.get("last_prediction_id"):
    st.divider()
    st.subheader("Improve the router")
    st.caption("Optional feedback is stored for the next supervised retraining run.")
    labels = []
    try:
        labels = load_agent().model.labels
    except Exception:
        pass
    selected = st.selectbox(
        "Was the predicted intent correct?",
        ["No feedback", "Correct"] + [f"Correction: {label}" for label in labels],
        key="feedback_choice",
    )
    if st.button("Save feedback", disabled=selected == "No feedback"):
        if selected == "Correct":
            corrected = st.session_state.last_intent
        else:
            corrected = selected.removeprefix("Correction: ")
        if store.add_correction(st.session_state.last_prediction_id, corrected):
            st.success("Feedback saved for the next training run.")
            st.session_state.last_prediction_id = None
        else:
            st.error("That prediction is no longer available.")

st.caption("Actual AI · " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
