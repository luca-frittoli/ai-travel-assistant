"""Tests for src.llamaindex_version.llm: answers and query rewrites through LlamaIndex's Ollama.

    LlamaIndexCaller(model_name=DEFAULT_LLM, llm=None)     .ask_llm(prompt, system=None) -> str
    LlamaIndexRewriter(model_name=DEFAULT_LLM, llm=None)   .rewrite(question) -> Rewrite | None

No Ollama needed: FakeClient replaces the client inside LlamaIndex's Ollama object, so the
tests see exactly what would be sent. The settings must match LLMCaller and QueryRewriter,
or a change in the scores could come from them.
"""
import pytest

from src.config import DEFAULT_LLM, REWRITE_RULES
from src.llamaindex_version.llm import LlamaIndexCaller, LlamaIndexRewriter
from src.QueryRewriter import ELIGIBLE_CITIES, Rewrite


class FakeClient:
    def __init__(self, reply="", error=None):
        self.reply, self.error = reply, error
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return {"message": {"role": "assistant", "content": self.reply}}


def with_client(cls, client):
    """The caller or rewriter with its own default settings, talking to a fake client."""
    llm = cls().llm.model_copy()
    llm._client = client
    return cls(llm=llm)


# --------------------------------------------------------------------------- answers

def test_answer_sends_rules_and_question():
    client = FakeClient("Take the metro.")
    caller = with_client(LlamaIndexCaller, client)
    assert caller.ask_llm("How?", system="RULES") == "Take the metro."
    call = client.calls[0]
    assert call["model"] == DEFAULT_LLM
    assert [(m["role"], m["content"]) for m in call["messages"]] == [("system", "RULES"), ("user", "How?")]
    assert call["options"]["num_ctx"] == 4096
    assert call["options"]["temperature"] is None   # Ollama's default, as in LLMCaller


def test_answer_without_rules_sends_only_the_question():
    client = FakeClient("Take the metro.")
    with_client(LlamaIndexCaller, client).ask_llm("How?")
    assert [(m["role"], m["content"]) for m in client.calls[0]["messages"]] == [("user", "How?")]


@pytest.mark.parametrize("cls", [LlamaIndexCaller, LlamaIndexRewriter])
def test_timeout_allows_slow_cpu_answers(cls):
    # LlamaIndex's default is 30 seconds
    assert cls().llm.request_timeout == 600


# --------------------------------------------------------------------------- rewrites

def test_rewrite_sends_rules_question_and_settings():
    client = FakeClient('{"city": "Lisbon", "query": " metro "}')
    rewriter = with_client(LlamaIndexRewriter, client)
    # braces in a question must not be read as a template variable
    assert rewriter.rewrite("Metro {here}?") == Rewrite(query="metro", city="Lisbon")
    call = client.calls[0]
    assert [(m["role"], m["content"]) for m in call["messages"]] == [
        ("system", REWRITE_RULES), ("user", "Metro {here}?")]
    assert call["options"]["num_ctx"] == 4096
    assert (call["options"]["temperature"], call["options"]["num_predict"]) == (0, 100)


def test_rewrite_schema_has_city_first_and_only_our_cities():
    client = FakeClient('{"city": "Lisbon", "query": "metro"}')
    with_client(LlamaIndexRewriter, client).rewrite("Metro?")
    schema = client.calls[0]["format"]
    assert list(schema["properties"]) == ["city", "query"]   # the model writes the fields in this order
    assert schema["properties"]["city"]["enum"] == ELIGIBLE_CITIES
    assert set(schema["required"]) == {"city", "query"}


def test_unknown_city_becomes_none():
    rewriter = with_client(LlamaIndexRewriter, FakeClient('{"city": "unknown", "query": "metro"}'))
    assert rewriter.rewrite("Metro?") == Rewrite(query="metro", city=None)


@pytest.mark.parametrize("reply", ['{"city": "Lisbon", "que', '{"city": "Lisbon", "query": "  "}'],
                         ids=["cut off", "blank query"])
def test_bad_rewrite_is_none_and_not_retried(reply):
    client = FakeClient(reply)
    rewriter = with_client(LlamaIndexRewriter, client)
    assert rewriter.rewrite("Metro?") is None
    assert rewriter.rewrite("Metro?") is None
    assert rewriter.log == {"Metro?": None}
    assert len(client.calls) == len(rewriter.seconds) == 1


def test_connection_errors_are_raised():
    # otherwise a run without Ollama could pass for a real result
    rewriter = with_client(LlamaIndexRewriter, FakeClient(error=ConnectionError("no Ollama")))
    with pytest.raises(ConnectionError):
        rewriter.rewrite("Metro?")
    assert rewriter.log == {}
