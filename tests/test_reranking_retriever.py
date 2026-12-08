"""Tests for src.RerankingRetriever: a cross-encoder second stage on top of any retriever.

    RerankingRetriever(base, reranker, n_candidates=20)
    .search(query, k=5, city=None) -> [(rerank_score, chunk), ...]   best first

search() asks `base` for max(k, n_candidates) chunks (passing the city filter
through), has the reranker score every (query, chunk["text"]) pair, and returns
the top k sorted by that score. Ties keep the base order.

    CrossEncoderReranker(model_name=DEFAULT_RERANKER)
    .rerank(query, documents) -> [score, ...]   one plain float per document, in input order

A thin wrapper around fastembed's TextCrossEncoder, so RerankingRetriever never
imports fastembed and unit tests can pass a fake reranker.

Most tests use a stub base retriever and a scripted reranker, so they check the
wiring, not the model (the integration tests at the bottom use the real one).
"""
import numpy as np
import pytest

import src.RerankingRetriever as reranking_module
from src.config import DEFAULT_RERANKER
from src.pipeline import RAGPipeline
from src.RerankingRetriever import CrossEncoderReranker, RerankingRetriever


def chunk(chunk_id: str, text: str = "") -> dict:
    city = chunk_id.split("-")[0]
    return {"id": chunk_id, "city": city, "sections": ["See"], "text": text or f"text of {chunk_id}"}


A, B, C, D = (chunk(i) for i in ["Lisbon-001", "Lisbon-002", "Lisbon-003", "Lisbon-004"])


class StubRetriever:
    """Returns a fixed ranking (cut to k) and records how it was called."""

    def __init__(self, *chunks):
        self.ranking = [(1.0 - i / 10, c) for i, c in enumerate(chunks)]
        self.calls = []

    def search(self, query, k=5, city=None):
        self.calls.append({"query": query, "k": k, "city": city})
        return self.ranking[:k]


class ScriptedReranker:
    """Scores each document by looking up its text; records every call."""

    def __init__(self, scores_by_text: dict[str, float] | None = None, default: float = 0.0):
        self.scores_by_text = scores_by_text or {}
        self.default = default
        self.calls = []

    def rerank(self, query, documents):
        self.calls.append({"query": query, "documents": list(documents)})
        return [self.scores_by_text.get(doc, self.default) for doc in documents]


def scores_for(**by_id) -> ScriptedReranker:
    """ScriptedReranker keyed by chunk id suffix, e.g. scores_for(c3=5.0) -> Lisbon-003 scores 5."""
    return ScriptedReranker({f"text of Lisbon-00{key[1:]}": score for key, score in by_id.items()})


def ids(results):
    return [c["id"] for _, c in results]


# --------------------------------------------------------------------------- RerankingRetriever

class TestCallsBase:
    def test_passes_query_candidates_and_city_to_base(self):
        base = StubRetriever(A)
        RerankingRetriever(base, ScriptedReranker(), n_candidates=7).search("metro", k=3, city="Lisbon")
        assert base.calls == [{"query": "metro", "k": 7, "city": "Lisbon"}]

    def test_default_is_20_candidates_and_no_city(self):
        base = StubRetriever(A)
        RerankingRetriever(base, ScriptedReranker()).search("metro")
        assert base.calls == [{"query": "metro", "k": 20, "city": None}]

    def test_asks_for_k_when_k_is_bigger_than_n_candidates(self):
        # Retrieval-only mode asks for k=10: 5 candidates can't fill it.
        base = StubRetriever(A)
        RerankingRetriever(base, ScriptedReranker(), n_candidates=5).search("metro", k=10)
        assert base.calls[0]["k"] == 10

    def test_reranker_scores_query_against_every_candidate_text_in_base_order(self):
        reranker = ScriptedReranker()
        RerankingRetriever(StubRetriever(A, B, C), reranker).search("metro", k=1)
        assert reranker.calls == [{"query": "metro",
                                   "documents": [A["text"], B["text"], C["text"]]}]


class TestReordering:
    def test_sorts_by_reranker_score(self):
        # Base order A, B, C, D; the reranker likes C best, then A.
        reranker = scores_for(c1=2.0, c2=-1.0, c3=5.0, c4=0.5)
        results = RerankingRetriever(StubRetriever(A, B, C, D), reranker).search("q", k=4)
        assert ids(results) == ["Lisbon-003", "Lisbon-001", "Lisbon-004", "Lisbon-002"]

    def test_returns_top_k(self):
        reranker = scores_for(c1=2.0, c2=-1.0, c3=5.0, c4=0.5)
        results = RerankingRetriever(StubRetriever(A, B, C, D), reranker).search("q", k=2)
        assert ids(results) == ["Lisbon-003", "Lisbon-001"]

    def test_chunk_outside_base_top_k_can_reach_the_top(self):
        # What reranking is for: D is 4th for the base retriever, so a plain top 3
        # would drop it, but the cross-encoder rates it best.
        reranker = scores_for(c4=9.0)
        results = RerankingRetriever(StubRetriever(A, B, C, D), reranker).search("q", k=3)
        assert ids(results)[0] == "Lisbon-004"

    def test_scores_are_reranker_scores(self):
        # Cross-encoder logits, not the base scores: they can be negative.
        reranker = scores_for(c1=-3.5, c2=-7.25)
        results = RerankingRetriever(StubRetriever(A, B), reranker).search("q", k=2)
        assert [s for s, _ in results] == [-3.5, -7.25]
        assert all(isinstance(s, float) for s, _ in results)

    def test_ties_keep_base_order(self):
        results = RerankingRetriever(StubRetriever(A, B, C), ScriptedReranker(default=1.0)).search("q", k=3)
        assert ids(results) == ["Lisbon-001", "Lisbon-002", "Lisbon-003"]

    def test_returns_the_same_chunk_dicts(self):
        _, top = RerankingRetriever(StubRetriever(A), ScriptedReranker()).search("q", k=1)[0]
        assert top is A


class TestFewerResults:
    def test_base_finds_nothing_returns_empty_without_calling_reranker(self):
        # BM25 returns [] when no chunk shares a word with the query.
        reranker = ScriptedReranker()
        assert RerankingRetriever(StubRetriever(), reranker).search("q", k=3) == []
        assert reranker.calls == []

    def test_fewer_candidates_than_k(self):
        results = RerankingRetriever(StubRetriever(A, B), ScriptedReranker()).search("q", k=5)
        assert ids(results) == ["Lisbon-001", "Lisbon-002"]


class TestSettings:
    def test_keeps_base_reranker_and_n_candidates(self):
        # evaluate.py logs these (and reaches base.bm25 for the hybrid settings).
        base, reranker = StubRetriever(A), ScriptedReranker()
        retriever = RerankingRetriever(base, reranker, n_candidates=12)
        assert (retriever.base, retriever.reranker, retriever.n_candidates) == (base, reranker, 12)


class TestFusion:
    """fuse=True: RRF of the base ranking and the reranked ranking, instead of replacing.

    The case it's for: BM25 puts a chunk first on a rare word ("Itsasmuseum") that
    the cross-encoder doesn't know, and replacing the order drops it.
    Below, the base says A, B, C, D and the reranker says B, C, A, D.
    """

    @staticmethod
    def reranker():
        return scores_for(c2=9.0, c3=5.0, c1=1.0, c4=-2.0)

    def test_defaults_replace_the_base_order(self):
        retriever = RerankingRetriever(StubRetriever(A), ScriptedReranker())
        assert (retriever.fuse, retriever.k_rrf, retriever.rerank_weight) == (False, 60, 1.0)

    def test_replacing_drops_the_base_favourite(self):
        results = RerankingRetriever(StubRetriever(A, B, C, D), self.reranker()).search("q", k=2)
        assert ids(results) == ["Lisbon-002", "Lisbon-003"]

    def test_fusing_keeps_the_base_favourite(self):
        # A: 1/61 + 1/63, B: 1/62 + 1/61, C: 1/63 + 1/62, D: 1/64 + 1/64
        results = RerankingRetriever(StubRetriever(A, B, C, D), self.reranker(), fuse=True).search("q", k=4)
        assert ids(results) == ["Lisbon-002", "Lisbon-001", "Lisbon-003", "Lisbon-004"]

    def test_returns_top_k(self):
        results = RerankingRetriever(StubRetriever(A, B, C, D), self.reranker(), fuse=True).search("q", k=2)
        assert ids(results) == ["Lisbon-002", "Lisbon-001"]

    def test_scores_are_rrf_scores(self):
        results = RerankingRetriever(StubRetriever(A, B, C, D), self.reranker(), fuse=True).search("q", k=1)
        assert results[0][0] == pytest.approx(1 / 61 + 1 / 62)

    def test_k_rrf_is_used(self):
        retriever = RerankingRetriever(StubRetriever(A, B, C, D), self.reranker(), fuse=True, k_rrf=10)
        assert retriever.search("q", k=1)[0][0] == pytest.approx(1 / 11 + 1 / 12)

    def test_heavy_rerank_weight_follows_the_reranker(self):
        # A: 1/61 + 5/63 < C: 1/63 + 5/62
        retriever = RerankingRetriever(StubRetriever(A, B, C, D), self.reranker(), fuse=True, rerank_weight=5.0)
        assert ids(retriever.search("q", k=4)) == ["Lisbon-002", "Lisbon-003", "Lisbon-001", "Lisbon-004"]

    def test_reranker_wins_ties(self):
        # A is 1st for the base, B 1st for the reranker: both score 1/61 + 1/62.
        retriever = RerankingRetriever(StubRetriever(A, B), scores_for(c2=1.0, c1=0.0), fuse=True)
        assert ids(retriever.search("q", k=2)) == ["Lisbon-002", "Lisbon-001"]

    def test_base_finds_nothing(self):
        assert RerankingRetriever(StubRetriever(), ScriptedReranker(), fuse=True).search("q", k=3) == []


class TestInPipeline:
    def test_works_as_the_pipeline_retriever(self):
        # Same search() interface as the other retrievers, so RAGPipeline needs no changes.
        retriever = RerankingRetriever(StubRetriever(A, B, C), scores_for(c3=5.0))
        pipeline = RAGPipeline(retriever=retriever, caller=None, k=2)
        city, retrieved = pipeline.retrieve_chunks(city="Lisbon", question="metro")
        assert city == "Lisbon"
        assert ids(retrieved) == ["Lisbon-003", "Lisbon-001"]


# --------------------------------------------------------------------------- CrossEncoderReranker

class FakeCrossEncoder:
    """Stands in for fastembed's TextCrossEncoder: scores = document length, as numpy floats."""
    instances = []

    def __init__(self, model_name, **kwargs):
        self.model_name = model_name
        self.calls = []
        FakeCrossEncoder.instances.append(self)

    def rerank(self, query, documents, **kwargs):
        documents = list(documents)
        self.calls.append((query, documents))
        # fastembed yields numpy float32 scores, lazily
        return (np.float32(len(doc)) for doc in documents)


@pytest.fixture
def fake_cross_encoder(monkeypatch):
    FakeCrossEncoder.instances = []
    monkeypatch.setattr(reranking_module, "TextCrossEncoder", FakeCrossEncoder)
    return FakeCrossEncoder


class TestCrossEncoderReranker:
    def test_loads_the_default_model(self, fake_cross_encoder):
        reranker = CrossEncoderReranker()
        assert reranker.model_name == DEFAULT_RERANKER
        assert fake_cross_encoder.instances[0].model_name == DEFAULT_RERANKER

    def test_loads_a_chosen_model(self, fake_cross_encoder):
        reranker = CrossEncoderReranker("BAAI/bge-reranker-base")
        assert reranker.model_name == "BAAI/bge-reranker-base"
        assert fake_cross_encoder.instances[0].model_name == "BAAI/bge-reranker-base"

    def test_returns_one_plain_float_per_document_in_input_order(self, fake_cross_encoder):
        scores = CrossEncoderReranker().rerank("q", ["aaa", "a", "aa"])
        assert scores == [3.0, 1.0, 2.0]
        assert all(type(s) is float for s in scores)   # not numpy.float32: results get saved as JSON

    def test_passes_query_and_documents_to_the_model(self, fake_cross_encoder):
        CrossEncoderReranker().rerank("metro", ["x", "y"])
        assert fake_cross_encoder.instances[0].calls == [("metro", ["x", "y"])]

    def test_no_documents(self, fake_cross_encoder):
        assert CrossEncoderReranker().rerank("q", []) == []


# --------------------------------------------------------------------------- real model

BILBAO_GET_IN = chunk("Bilbao-005", "Bilbao>Get in>By bus\nThe Bizkaibus A3247 runs from the airport "
                                    "to the city centre every 20 minutes; a ticket costs €3.")
BILBAO_EAT = chunk("Bilbao-020", "Bilbao>Eat\nPintxos bars in the old town serve small snacks on bread, "
                                 "usually eaten standing at the counter with a glass of txakoli.")
BILBAO_SEE = chunk("Bilbao-030", "Bilbao>See\nThe Guggenheim Museum, designed by Frank Gehry, "
                                 "is covered in titanium panels.")


@pytest.fixture(scope="module")
def reranker():
    """The real DEFAULT_RERANKER (downloads it if needed), loaded once for the module."""
    return CrossEncoderReranker()


@pytest.mark.integration
class TestWithRealCrossEncoder:
    def test_relevant_chunk_scores_higher(self, reranker):
        on_topic, off_topic = reranker.rerank("How much is the A3247 bus from the airport?",
                                              [BILBAO_GET_IN["text"], BILBAO_EAT["text"]])
        assert on_topic > off_topic

    def test_fixes_a_bad_base_order(self, reranker):
        # The base retriever ranks the answer last; the cross-encoder brings it to the top.
        retriever = RerankingRetriever(StubRetriever(BILBAO_EAT, BILBAO_SEE, BILBAO_GET_IN), reranker)
        results = retriever.search("How do I get from Bilbao airport to the centre by bus?", k=1)
        assert ids(results) == ["Bilbao-005"]
