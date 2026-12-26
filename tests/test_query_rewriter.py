"""Tests for src.QueryRewriter: one LLM call that turns a question into a city and a search query.

No Ollama needed: FakeCaller returns a fixed reply. A reply that can't be used gives None
(the pipeline then searches with the original question only), but connection errors are
raised, so a run without Ollama can't pass for a real result.
"""
import json

import pytest

from src.config import CITIES, REWRITE_RULES
from src.QueryRewriter import QueryRewriter, Rewrite

QUESTION = "What are the traditional fast foods there?"


class FakeCaller:
    def __init__(self, reply="", error=None):
        self.reply, self.error = reply, error
        self.calls = []

    def ask_llm(self, prompt, system=None, format=None, options=None):
        self.calls.append({"prompt": prompt, "system": system, "format": format, "options": options})
        if self.error is not None:
            raise self.error
        return self.reply


def reply(city="Sofia", query="fast food Eat"):
    return json.dumps({"city": city, "query": query})


class TestRewrite:
    def test_returns_city_and_query(self):
        rewriter = QueryRewriter(FakeCaller(reply()))
        assert rewriter.rewrite(QUESTION) == Rewrite(query="fast food Eat", city="Sofia")

    def test_unknown_city_is_none(self):
        rewriter = QueryRewriter(FakeCaller(reply(city="unknown")))
        assert rewriter.rewrite(QUESTION) == Rewrite(query="fast food Eat", city=None)

    def test_city_outside_the_guides_is_none(self):
        # The schema should prevent it, but a wrong city name would filter out every chunk.
        rewriter = QueryRewriter(FakeCaller(reply(city="Madrid")))
        assert rewriter.rewrite(QUESTION) == Rewrite(query="fast food Eat", city=None)

    def test_spaces_around_the_query_are_removed(self):
        rewriter = QueryRewriter(FakeCaller(reply(query="  fast food Eat\n")))
        assert rewriter.rewrite(QUESTION).query == "fast food Eat"


class TestLLMCall:
    def test_sends_the_question_with_the_rewrite_rules(self):
        caller = FakeCaller(reply())
        QueryRewriter(caller).rewrite(QUESTION)
        assert caller.calls[0]["prompt"] == QUESTION
        assert caller.calls[0]["system"] == REWRITE_RULES

    def test_schema_allows_only_our_cities_or_unknown(self):
        caller = FakeCaller(reply())
        QueryRewriter(caller).rewrite(QUESTION)
        schema = caller.calls[0]["format"]
        assert set(schema["properties"]["city"]["enum"]) == {*CITIES, "unknown"}
        assert set(schema["required"]) == {"city", "query"}

    def test_output_is_repeatable_and_short(self):
        # num_predict: without a cap, structured output can loop inside a string (see LLMCaller).
        caller = FakeCaller(reply())
        QueryRewriter(caller).rewrite(QUESTION)
        assert caller.calls[0]["options"] == {"temperature": 0, "num_predict": 100}


class TestFallback:
    @pytest.mark.parametrize("bad_reply", [
        '{"city": "Sof',                    # cut short by num_predict
        "Sofia, fast food",                 # not JSON
        '["Sofia", "fast food"]',           # JSON, but not an object
        '{"city": "Sofia"}',                # no query
        '{"city": "Sofia", "query": 3}',    # query isn't text
        '{"city": "Sofia", "query": "  "}', # empty query
    ])
    def test_unusable_reply_gives_none(self, bad_reply):
        rewriter = QueryRewriter(FakeCaller(bad_reply))
        assert rewriter.rewrite(QUESTION) is None
        assert rewriter.log == {QUESTION: None}   # logged, so failures can be counted

    def test_connection_errors_are_raised(self):
        rewriter = QueryRewriter(FakeCaller(error=ConnectionError("Ollama is not running")))
        with pytest.raises(ConnectionError):
            rewriter.rewrite(QUESTION)
        assert rewriter.log == {}   # not a fallback: asking again must call the LLM


class TestLog:
    def test_starts_empty(self):
        rewriter = QueryRewriter(FakeCaller(reply()))
        assert rewriter.log == {}
        assert rewriter.seconds == []

    def test_keeps_every_rewrite_by_question(self):
        rewriter = QueryRewriter(FakeCaller(reply()))
        rewriter.rewrite("A?")
        rewriter.rewrite("B?")
        assert rewriter.log == {"A?": Rewrite("fast food Eat", "Sofia"), "B?": Rewrite("fast food Eat", "Sofia")}
        assert len(rewriter.seconds) == 2
        assert all(s >= 0 for s in rewriter.seconds)

    @pytest.mark.parametrize("llm_reply", [reply(), "not JSON"])
    def test_same_question_is_rewritten_once(self, llm_reply):
        # Failures are cached too: at temperature 0 a second try would give the same reply.
        caller = FakeCaller(llm_reply)
        rewriter = QueryRewriter(caller)
        assert rewriter.rewrite(QUESTION) == rewriter.rewrite(QUESTION)
        assert len(caller.calls) == 1
        assert len(rewriter.seconds) == 1
