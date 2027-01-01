"""Stage 8: chat page for the default system, or its LlamaIndex version.

Run (needs Ollama and the index):
    streamlit run app.py
    ASSISTANT_VERSION=llamaindex streamlit run app.py   # needs scripts.build_llamaindex too

Streamlit reruns this whole file on every click or message. Whatever must survive a rerun
is in st.session_state:
- city: the menu's choice (the selectbox's key)
- messages: the chat so far, redrawn on every run
- pending: the question that got ASK_CITY, until it's answered or replaced by a new one
- submitted: the city whose button was just clicked, handled like typed text
- next_city: a city to set the menu to. Streamlit doesn't allow changing the menu once it's
  drawn, so it waits here for the next run.

The logic is in src/chat.py; this file only draws the page and keeps its state.
"""
import os

import streamlit as st

from src.chat import error_message, next_turn, plain_dollars, sources
from src.config import ASK_CITY, CITIES

DETECT = "Detect"
VERSIONS = ("default", "llamaindex")   # choices for ASSISTANT_VERSION


@st.cache_resource(show_spinner="Loading the guides...")
def load_pipeline(version: str):
    if version == "llamaindex":   # LlamaIndex is only imported when it's chosen
        from src.llamaindex_version.system import load_llamaindex_pipeline
        return load_llamaindex_pipeline()
    from src.default_system import load_default_pipeline
    return load_default_pipeline()


def submit_city(city: str) -> None:
    st.session_state.submitted = city


def draw(message: dict) -> None:
    with st.chat_message(message["role"]):
        if message.get("is_error"):
            st.error(message["text"])
            return
        st.markdown(plain_dollars(message["text"]))
        if message.get("city"):
            st.caption(f"City used: {message['city']}")
        if message.get("sources"):
            with st.expander(f"Guide sections searched ({len(message['sources'])})"):
                st.markdown("\n".join(f"- [{label}]({url})" for label, url in message["sources"]))


def reply_to(text: str) -> dict:
    """Ask the pipeline, update the pending question and return the message to show."""
    state = st.session_state
    turn = next_turn(text, state.pending, None if state.city == DETECT else state.city)
    try:
        result = pipeline.answer(turn.question, city=turn.city)
    except Exception as error:
        advice = error_message(error)
        if advice is None:
            raise
        if not turn.is_city_reply:  # after a failed city reply, the user can click a city again
            state.pending = None
        return {"role": "assistant", "text": advice, "is_error": True}

    if result.answer == ASK_CITY:
        state.pending = turn.question
        return {"role": "assistant", "text": ASK_CITY}  # no sources: nothing was answered yet
    state.pending = None
    if turn.is_city_reply:
        state.next_city = turn.city
    return {"role": "assistant", "text": result.answer, "city": result.city,
            "sources": sources(result.retrieved)}


st.set_page_config(page_title="Ask the Guidebook")
st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending", None)
if "next_city" in st.session_state:
    st.session_state.city = st.session_state.pop("next_city")

st.title("Ask the Guidebook")
st.caption("Answers come only from the Wikivoyage guides for " + ", ".join(CITIES) + ".")
st.selectbox("City", [DETECT, *CITIES], key="city",
             help="Used when your question doesn't name a city.")

version = os.environ.get("ASSISTANT_VERSION", "default")
if version not in VERSIONS:
    st.error(f"Unknown ASSISTANT_VERSION `{version}`. Use " + " or ".join(f"`{v}`" for v in VERSIONS) + ".")
    st.stop()
try:
    pipeline = load_pipeline(version)
except Exception as error:
    advice = error_message(error)
    if advice is None:
        raise
    st.error(advice)
    st.stop()

for message in st.session_state.messages:
    draw(message)

typed = st.chat_input("Ask about one of the cities")
text = (st.session_state.pop("submitted", None) or typed or "").strip()
if text:
    question = {"role": "user", "text": text}
    st.session_state.messages.append(question)
    draw(question)
    with st.spinner("Searching the guides..."):
        reply = reply_to(text)
    st.session_state.messages.append(reply)
    st.rerun()  # redraw with the new message, menu and buttons

if st.session_state.pending is not None:
    with st.container(horizontal=True):
        for city in CITIES:
            st.button(city, key=f"city_{city}", on_click=submit_city, args=(city,))
