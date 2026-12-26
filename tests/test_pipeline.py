"""Tests for src.pipeline.RAGPipeline: retrieval + the LLM call, plus asking for the city.

With ask_city_flag=True, a question that can't be answered without knowing the city
("Can I drink a beer on the metro here?") gets ASK_CITY back instead of an LLM
answer, when no city was given or detected. Retrieval still runs, so hit rates stay
comparable with other runs.

With a rewriter, it searches with the original question and with the rewrite, and merges
the two. The LLM's city is only a guess, so it never filters the original search.
"""
import pytest

from src.config import ASK_CITY, RULE_VERSIONS
from src.pipeline import RAGPipeline
from src.QueryRewriter import Rewrite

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
        assert "Copenhagen>Drink\nBeer." in caller.calls[0]["system"]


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


class TestExcerpts:
    # Prompt v6 sends excerpts without their chunk ids, so the model can't copy them
    # into answers ("according to Milan-032: Milan>Do"). The text starts with its section path.
    def test_default_prompt_is_v7_without_ids(self):
        # v7's rules were written for excerpts without ids, so the two defaults go together.
        caller = FakeCaller()
        RAGPipeline(StubRetriever(), caller, k=1).answer("Beer in Copenhagen?")
        system = caller.calls[0]["system"]
        assert system.startswith(RULE_VERSIONS["v7"]["question_rules"])
        assert "Copenhagen-001" not in system

    def test_ids_can_be_sent(self):
        caller = FakeCaller()
        RAGPipeline(StubRetriever(), caller, k=1, excerpt_ids=True).answer("Beer in Copenhagen?")
        assert "Copenhagen-001: Copenhagen>Drink" in caller.calls[0]["system"]

    def test_ids_can_be_left_out(self):
        caller = FakeCaller()
        RAGPipeline(StubRetriever(), caller, k=1, excerpt_ids=False).answer("Beer in Copenhagen?")
        system = caller.calls[0]["system"]
        assert "Copenhagen-001" not in system
        assert "Copenhagen>Drink\nBeer." in system

    def test_uses_the_given_rules(self):
        caller = FakeCaller()
        RAGPipeline(StubRetriever(), caller, k=1, question_rules="RULES\n").answer("Beer in Copenhagen?")
        assert caller.calls[0]["system"].startswith("RULES\n")


def make_chunk(chunk_id):
    return {"id": chunk_id, "city": "Pamplona", "sections": ["Do"], "text": f"Pamplona>Do\n{chunk_id}"}


class RankedRetriever(StubRetriever):
    """Returns the chunks listed for each query, best first, and at most k of them like a real retriever."""
    def __init__(self, ids_by_query):
        super().__init__()
        self.ids_by_query = ids_by_query

    def search(self, query, k=5, city=None):
        super().search(query, k=k, city=city)
        return [(0.9, make_chunk(chunk_id)) for chunk_id in self.ids_by_query[query][:k]]


class FakeRewriter:
    def __init__(self, rewrite):
        self.result = rewrite
        self.calls = []

    def rewrite(self, question):
        self.calls.append(question)
        return self.result


def searches(retriever):
    return [(call["query"], call["city"]) for call in retriever.calls]


def ids(retrieved):
    return [chunk["id"] for _, chunk in retrieved]


TXUPINAZO = "What is the txupinazo?"                                      # names no city
TWO_CITIES = "I'm going from Bilbao to Pamplona. What shoes should I avoid?"


class TestRewriteSearches:
    # Two searches: the original question, filtered only on a city we're sure of (given or
    # detected), and the rewrite, filtered on that city or else on the LLM's.
    def test_without_a_rewriter_searches_once(self):
        retriever = StubRetriever()
        RAGPipeline(retriever, FakeCaller(), k=3).answer(TXUPINAZO)
        assert retriever.calls == [{"query": TXUPINAZO, "k": 3, "city": None}]

    def test_searches_original_and_rewrite(self):
        retriever = StubRetriever()
        rewriter = FakeRewriter(Rewrite(query="txupinazo Do", city="Pamplona"))
        RAGPipeline(retriever, FakeCaller(), detect_city_flag=True, rewriter=rewriter).answer(TXUPINAZO)
        assert rewriter.calls == [TXUPINAZO]
        assert searches(retriever) == [(TXUPINAZO, None), ("txupinazo Do", "Pamplona")]

    def test_unknown_city_searches_everywhere(self):
        retriever = StubRetriever()
        rewriter = FakeRewriter(Rewrite(query="tipping Eat", city=None))
        RAGPipeline(retriever, FakeCaller(), rewriter=rewriter).answer("How much should I tip?")
        assert searches(retriever) == [("How much should I tip?", None), ("tipping Eat", None)]

    def test_detected_city_wins(self):
        retriever = StubRetriever()
        rewriter = FakeRewriter(Rewrite(query="beer Drink", city="Munich"))
        RAGPipeline(retriever, FakeCaller(), detect_city_flag=True, rewriter=rewriter).answer("Beer in Copenhagen?")
        assert searches(retriever) == [("Beer in Copenhagen?", "Copenhagen"), ("beer Drink", "Copenhagen")]

    def test_given_city_wins(self):
        retriever = StubRetriever()
        rewriter = FakeRewriter(Rewrite(query="beer Drink", city="Munich"))
        RAGPipeline(retriever, FakeCaller(), rewriter=rewriter).answer(HERE, city="Copenhagen")
        assert searches(retriever) == [(HERE, "Copenhagen"), ("beer Drink", "Copenhagen")]

    def test_llm_chooses_between_the_named_cities(self):
        retriever = StubRetriever()
        rewriter = FakeRewriter(Rewrite(query="shoes to avoid", city="Pamplona"))
        RAGPipeline(retriever, FakeCaller(), detect_city_flag=True, rewriter=rewriter).answer(TWO_CITIES)
        assert searches(retriever) == [(TWO_CITIES, None), ("shoes to avoid", "Pamplona")]

    def test_unnamed_city_is_ignored_when_several_are_named(self):
        retriever = StubRetriever()
        rewriter = FakeRewriter(Rewrite(query="shoes to avoid", city="Lisbon"))
        RAGPipeline(retriever, FakeCaller(), detect_city_flag=True, rewriter=rewriter).answer(TWO_CITIES)
        assert searches(retriever) == [(TWO_CITIES, None), ("shoes to avoid", None)]

    def test_failed_rewrite_searches_once(self):
        # Exactly the search done without a rewriter.
        retriever = StubRetriever()
        result = RAGPipeline(retriever, FakeCaller(), k=3, rewriter=FakeRewriter(None)).answer(TXUPINAZO)
        assert searches(retriever) == [(TXUPINAZO, None)]
        assert result.retrieved == [(0.9, CHUNK)]

    def test_asking_for_the_city_skips_the_rewriter(self):
        retriever, rewriter = StubRetriever(), FakeRewriter(Rewrite(query="beer metro", city="Munich"))
        result = RAGPipeline(retriever, FakeCaller(), ask_city_flag=True, rewriter=rewriter).answer(HERE)
        assert result.answer == ASK_CITY
        assert rewriter.calls == []
        assert searches(retriever) == [(HERE, None)]

    @pytest.mark.parametrize("question, expected_calls", [(TXUPINAZO, [TXUPINAZO]), (HERE, [])])
    def test_retrieve_chunks_decides_when_to_rewrite(self, question, expected_calls):
        # --retrieval-only calls retrieve_chunks directly, so it must behave like answer().
        rewriter = FakeRewriter(Rewrite(query="rewritten", city="Pamplona"))
        pipeline = RAGPipeline(StubRetriever(), FakeCaller(), ask_city_flag=True, rewriter=rewriter)
        city, _ = pipeline.retrieve_chunks(None, question)
        assert rewriter.calls == expected_calls
        assert city is None


class TestRewriteMerge:
    REWRITE = Rewrite(query="txupinazo Do", city="Pamplona")

    def retrieve(self, original, rewritten, k=3):
        retriever = RankedRetriever({TXUPINAZO: original, "txupinazo Do": rewritten})
        pipeline = RAGPipeline(retriever, FakeCaller(), k=k, rewriter=FakeRewriter(self.REWRITE))
        return retriever, pipeline.answer(TXUPINAZO).retrieved

    def test_chunk_found_by_both_comes_first(self):
        _, retrieved = self.retrieve(["a", "both"], ["b", "both"])
        assert ids(retrieved)[0] == "both"

    def test_original_search_wins_ties(self):
        _, retrieved = self.retrieve(["original"], ["rewritten"])
        assert ids(retrieved) == ["original", "rewritten"]

    def test_uses_k_rrf_10(self):
        _, retrieved = self.retrieve(["a"], ["a"])
        assert retrieved[0][0] == pytest.approx(2 / 11)   # 1/(10 + 1) from each search

    def test_returns_k_chunks(self):
        _, retrieved = self.retrieve(["a"], ["b"], k=1)
        assert ids(retrieved) == ["a"]

    @pytest.mark.parametrize("k, fetched", [(3, 20), (30, 30)])
    def test_each_search_fetches_at_least_20(self, k, fetched):
        # A chunk both searches rank 4th or lower can still reach the top 3 once merged.
        retriever, _ = self.retrieve(["a"], ["b"], k=k)
        assert [call["k"] for call in retriever.calls] == [fetched, fetched]


class TestRewriteAnswer:
    REWRITE = Rewrite(query="txupinazo Do", city="Pamplona")

    def test_llm_answers_the_original_question(self):
        caller = FakeCaller()
        RAGPipeline(StubRetriever(), caller, rewriter=FakeRewriter(self.REWRITE)).answer(TXUPINAZO)
        assert [call["prompt"] for call in caller.calls] == [TXUPINAZO]

    def test_guessed_city_is_not_reported(self):
        # result.city is only a city we're sure of; the guess is in the rewriter's log.
        pipeline = RAGPipeline(StubRetriever(), FakeCaller(), rewriter=FakeRewriter(self.REWRITE))
        assert pipeline.answer(TXUPINAZO).city is None
