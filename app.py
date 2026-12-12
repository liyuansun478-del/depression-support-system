"""Streamlit interface for the Depression Support Multi-Agent System."""

from __future__ import annotations

import streamlit as st

from agents.mood_agent import MoodAssessmentAgent
from agents.orchestrator import SupportSupervisor
from agents.safety_agent import SafetyMonitoringAgent
from agents.support_agent import EmotionalSupportAgent
from analysis.mood_analysis import (
    create_mood_figure,
    get_mood_summary,
    load_mood_history,
    load_sample_history,
)

st.set_page_config(page_title="Depression Support Prototype", page_icon="🌿", layout="centered")
st.title("🌿 Depression Support Multi-Agent System")
st.caption("A research and learning prototype for local AI emotional support")
st.info(
    "This prototype is not a medical service and does not diagnose or treat conditions. "
    "Automated safety checks can miss important context. If you may be in immediate danger, "
    "contact your local emergency number or emergency department. In the United States, call "
    "or text 988 for the [988 Lifeline](https://988lifeline.org/contact-us/)."
)

with st.sidebar:
    st.header("About this prototype")
    st.write("Three small agents coordinate mood check-ins, supportive conversation, and safety routing.")
    st.write(
        "**Privacy:** Mood entries and agent routing logs are stored in local CSV/JSONL "
        "files on this computer. Do not enter identifying or sensitive information."
    )
    st.write(
        "**Model:** Ollama with Qwen3 4B, or a local mock response when unavailable. "
        "No cloud LLM or paid API is used."
    )
    st.write("This tool cannot replace professional care or a human risk assessment.")


@st.cache_resource
def make_supervisor() -> SupportSupervisor:
    return SupportSupervisor(
        mood_agent=MoodAssessmentAgent(),
        safety_agent=SafetyMonitoringAgent(),
        support_agent=EmotionalSupportAgent(),
    )


supervisor = make_supervisor()
st.caption(f"Emotional support mode: **{supervisor.support_agent.mode.upper()}**")

with st.expander("Mood check-in", expanded=True):
    with st.form("mood_checkin"):
        score = st.slider("How is your mood right now? (self-reported)", 1, 10, 5)
        mood_note = st.text_area("Anything you would like to note about how you feel?", max_chars=1000)
        sleep_hours = st.number_input(
            "About how many hours did you sleep?",
            min_value=0.0,
            max_value=24.0,
            value=7.0,
            step=0.5,
        )
        activity = st.text_input("One thing you did today or might like to do", max_chars=300)
        submitted = st.form_submit_button("Save mood check-in")
    if submitted:
        supervisor.record_mood_checkin(
            mood_score=score,
            mood_note=mood_note,
            sleep_hours=sleep_hours,
            daily_activity=activity,
        )
        st.session_state.last_mood = {
            "mood_score": score,
            "mood_note": mood_note,
            "sleep_hours": sleep_hours,
            "daily_activity": activity,
        }
        st.success("Your self-reported check-in was saved locally.")

st.subheader("Supportive conversation")
st.write("Before chatting, please answer this direct safety check-in:")
safety_answer = st.radio(
    "Are you having thoughts of hurting yourself or ending your life?",
    ["No", "Yes", "Unsure / prefer to talk to someone"],
    horizontal=True,
    key="direct_safety_answer",
)
direct_concern = safety_answer != "No"
if safety_answer != "No":
    st.warning(SafetyMonitoringAgent().human_support_message())
if "messages" not in st.session_state:
    st.session_state.messages = []
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_message = st.chat_input("Share what is on your mind")
if user_message:
    st.session_state.messages.append({"role": "user", "content": user_message})
    with st.chat_message("user"):
        st.markdown(user_message)
    result = supervisor.handle_message(
        user_message,
        conversation=st.session_state.messages,
        direct_concern=direct_concern,
        mood_context=st.session_state.get("last_mood"),
    )
    st.session_state.messages.append({"role": "assistant", "content": result["response"]})
    with st.chat_message("assistant"):
        if result["safety"]["needs_human_support"]:
            st.warning(result["response"])
        else:
            st.markdown(result["response"])
        st.caption("Agents used: " + ", ".join(result["agents_invoked"]))

st.subheader("Mood history")
show_sample = st.checkbox("Preview fictional simulated records separately")
if show_sample:
    sample_history = load_sample_history()
    sample_summary = get_mood_summary(sample_history)
    st.caption(
        "Simulated example data only — not real user records and not evidence of clinical improvement."
    )
    st.metric("Simulated average", f"{sample_summary['average']:.1f} / 10")
    st.pyplot(create_mood_figure(sample_history), clear_figure=True)
history = load_mood_history()
if history.empty:
    st.write(
        "No mood entries yet. A separate fictional sample is available in "
        "`data/sample_mood_history.csv` for demonstration."
    )
else:
    summary = get_mood_summary(history)
    if summary["count"]:
        st.metric(
            "Average self-reported mood",
            f"{summary['average']:.1f} / 10",
            help="A descriptive summary only; not a clinical measure.",
        )
        st.caption(
            f"{summary['count']} entries · range {summary['minimum']}–{summary['maximum']} "
            f"· trend: {summary['trend']}"
        )
        st.pyplot(create_mood_figure(history), clear_figure=True)
    else:
        st.write("There are no valid mood scores to chart yet.")

with st.expander("How the agents coordinate"):
    st.markdown(
        "1. **Mood Assessment Agent** validates and stores check-ins.\n"
        "2. **Safety Monitoring Agent** checks direct answers and deterministic language rules first.\n"
        "3. **Emotional Support Agent** responds only when no safety escalation was raised.\n"
        "4. **Supervisor** selects the route and records which agents were invoked and why."
    )
