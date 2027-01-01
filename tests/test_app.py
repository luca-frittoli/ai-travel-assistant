"""Tests for app.py, run by Streamlit's AppTest with a fake pipeline (no Ollama, no index)."""
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import src.default_system as default_system
import src.llamaindex_version.system as llamaindex_system
from src.config import ASK_CITY
from src.pipeline import RAGResult

APP = str(Path(__file__).parent.parent / "app.py")
HERE = "Can I drink on the metro here?"
CHUNK = {"id": "Copenhagen-001", "city": "Copenhagen", "path": ["Drink"], "text": "",
         "url": "https://en.wikivoyage.org/wiki/Copenhagen#Drink"}


class FakePipeline:
    def __init__(self):
        self.calls = []
        self.error = None

    def answer(self, question, city=None):
        self.calls.append((question, city))
        if self.error:
            raise self.error
        if question == HERE and city is None:
            return RAGResult(ASK_CITY, [(0.9, CHUNK)], None)
        return RAGResult("An answer.", [(0.9, CHUNK)], city)


@pytest.fixture
def pipeline(monkeypatch):
    fake = FakePipeline()
    monkeypatch.delenv("ASSISTANT_VERSION", raising=False)
    monkeypatch.setattr(default_system, "load_default_pipeline", lambda: fake)
    st.cache_resource.clear()
    yield fake
    st.cache_resource.clear()


def open_page():
    return AppTest.from_file(APP, default_timeout=10).run()


def ask(at, text):
    return at.chat_input[0].set_value(text).run()


def page_text(at):
    return "\n".join(e.value for e in [*at.markdown, *at.caption, *at.error])


def test_answer_shows_the_sources(pipeline):
    at = ask(open_page(), "Beer in Copenhagen?")
    assert not at.exception
    assert "An answer." in page_text(at)
    assert "[Copenhagen > Drink](https://en.wikivoyage.org/wiki/Copenhagen#Drink)" in page_text(at)


def test_picked_city_is_used(pipeline):
    at = open_page()
    at.selectbox(key="city").select("Milan").run()
    at = ask(at, "Any markets?")
    assert pipeline.calls == [("Any markets?", "Milan")]
    assert "City used: Milan" in page_text(at)


@pytest.mark.parametrize("reply", [
    lambda at: at.button(key="city_Copenhagen").click().run(),
    lambda at: ask(at, "Copenhagen"),
])
def test_city_reply_asks_the_original_question_again(pipeline, reply):
    at = ask(open_page(), HERE)
    assert ASK_CITY in page_text(at)
    assert "wikivoyage.org" not in page_text(at)   # nothing was answered yet
    at = reply(at)
    assert pipeline.calls == [(HERE, None), (HERE, "Copenhagen")]
    assert "An answer." in page_text(at)
    assert len(at.button) == 0                     # the city buttons are gone
    assert at.selectbox(key="city").value == "Copenhagen"
    at = ask(at, "Any good bars here?")            # follow-ups keep the city
    assert pipeline.calls[-1] == ("Any good bars here?", "Copenhagen")


def test_named_city_beats_the_menu_for_one_question(pipeline):
    at = open_page()
    at.selectbox(key="city").select("Milan").run()
    at = ask(at, "Hotels in Lisbon?")
    assert at.selectbox(key="city").value == "Milan"
    at = ask(at, "And museums?")
    assert pipeline.calls == [("Hotels in Lisbon?", "Lisbon"), ("And museums?", "Milan")]


def test_error_on_a_city_reply_keeps_the_question(pipeline):
    at = ask(open_page(), HERE)
    pipeline.error = ConnectionError("down")
    at = at.button(key="city_Copenhagen").click().run()
    assert not at.exception
    assert "ollama serve" in page_text(at)
    assert at.selectbox(key="city").value == "Detect"
    pipeline.error = None
    at = at.button(key="city_Copenhagen").click().run()
    assert pipeline.calls[-1] == (HERE, "Copenhagen")
    assert "An answer." in page_text(at)


def test_missing_index_says_how_to_build_it(pipeline, monkeypatch):
    def missing():
        raise FileNotFoundError("chunks.json")
    monkeypatch.setattr(default_system, "load_default_pipeline", missing)
    at = open_page()
    assert not at.exception
    assert "python -m scripts.embedding" in page_text(at)


@pytest.mark.parametrize("version, expected", [(None, "default"), ("default", "default"), ("llamaindex", "llamaindex")])
def test_assistant_version_chooses_the_pipeline(pipeline, monkeypatch, version, expected):
    loaded = []
    monkeypatch.setattr(default_system, "load_default_pipeline", lambda: loaded.append("default") or pipeline)
    monkeypatch.setattr(llamaindex_system, "load_llamaindex_pipeline",
                        lambda: loaded.append("llamaindex") or pipeline, raising=False)
    if version is not None:
        monkeypatch.setenv("ASSISTANT_VERSION", version)
    at = ask(open_page(), "Beer in Copenhagen?")
    assert not at.exception
    assert loaded == [expected]
    assert "An answer." in page_text(at)


def test_unknown_version_names_the_choices(pipeline, monkeypatch):
    monkeypatch.setenv("ASSISTANT_VERSION", "lamaindex")
    at = open_page()
    assert not at.exception
    assert len(at.error) == 1
    assert all(f"`{name}`" in at.error[0].value for name in ("default", "llamaindex"))
    assert len(at.chat_input) == 0   # nothing to ask until it's fixed
