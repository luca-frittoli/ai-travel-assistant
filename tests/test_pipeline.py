"""Tests for src.pipeline.RAGPipeline: retrieval + the LLM call, plus asking for the city.

With ask_city_flag=True, a question that can't be answered without knowing the city
("Can I drink a beer on the metro here?") gets ASK_CITY back instead of an LLM
answer, when no city was given or detected. Retrieval still runs, so hit rates stay
comparable with other runs.
"""
from src.config import ASK_CITY
from src.pipeline import RAGPipeline

CHUNK = {"id": "Copenhagen-001", "city": "Copenhagen", "sections": ["Drink"], "text": "Copenhagen>Drink\nBeer."}


class StubRetriever:
    def __init__(self):
        self.calls = []

    def search(self, query, k=5, city=None):
        self.calls.append({"query": query, "k": k, "city": city})
        return [(0.9, CHUNK)]


class FakeCaller:
    def __init__(self, reply="An answer."):
        self.reply = reply
        self.calls = []

    def ask_llm(self, prompt, system=None, **kwargs):
        self.calls.append({"prompt": prompt, "system": system})
        return self.reply


HERE = "Can I drink a beer on the metro here?"


class TestAnswer:
    def test_calls_the_llm_with_the_chunks(self):
        caller = FakeCaller()
        result = RAGPipeline(StubRetriever(), caller, k=1).answer("Beer in Copenhagen?")
        assert result.answer == "An answer."
        assert "Copenhagen-001" in caller.calls[0]["system"]


class TestAskForCity:
    def test_off_by_default(self):
        caller = FakeCaller()
        assert RAGPipeline(StubRetriever(), caller, k=1).answer(HERE).answer == "An answer."

    def test_asks_without_calling_the_llm(self):
        caller = FakeCaller()
        result = RAGPipeline(StubRetriever(), caller, k=1, ask_city_flag=True).answer(HERE)
        assert result.answer == ASK_CITY
        assert caller.calls == []
        assert result.city is None

    def test_still_retrieves(self):
        retriever = StubRetriever()
        result = RAGPipeline(retriever, FakeCaller(), k=1, ask_city_flag=True).answer(HERE)
        assert result.retrieved == [(0.9, CHUNK)]
        assert len(retriever.calls) == 1

    def test_given_city_is_answered(self):
        # The city comes from outside (the UI or session, or the eval's city oracle).
        result = RAGPipeline(StubRetriever(), FakeCaller(), k=1, ask_city_flag=True).answer(HERE, city="Copenhagen")
        assert result.answer == "An answer."

    def test_questions_that_name_a_city_are_answered(self):
        pipeline = RAGPipeline(StubRetriever(), FakeCaller(), k=1, detect_city_flag=True, ask_city_flag=True)
        assert pipeline.answer("Can I drink a beer on the metro here in Copenhagen?").answer == "An answer."

    def test_questions_that_dont_need_a_city_are_answered(self):
        pipeline = RAGPipeline(StubRetriever(), FakeCaller(), k=1, ask_city_flag=True)
        assert pipeline.answer("What is the Itsasmuseum?").answer == "An answer."
