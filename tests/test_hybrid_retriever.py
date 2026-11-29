"""Tests for src.HybridRetriever: dense + BM25, fused with Reciprocal Rank Fusion.

    HybridRetriever(dense, bm25, n_candidates=20)
    .search(query, k=5, city=None) -> [(rrf_score, chunk), ...]   best first

search() asks each retriever for n_candidates chunks (passing the city filter to
both), fuses the two rankings with rrf_fuse (dense first), and keeps the top k.

Most tests use stub retrievers that return fixed rankings, so they check the
wiring, not BM25 or embeddings (those have their own tests).
"""
import pytest

from src.BM25Retriever import BM25Retriever
from src.HybridRetriever import HybridRetriever
from src.pipeline import RAGPipeline


def chunk(chunk_id: str, text: str = "") -> dict:
    city = chunk_id.split("-")[0]
    return {"id": chunk_id, "city": city, "sections": ["See"], "text": text or chunk_id}


A, B, C, D, E = (chunk(i) for i in ["Lisbon-001", "Lisbon-002", "Munich-001", "Dublin-001", "Zurich-001"])


class StubRetriever:
    """Returns a fixed ranking (cut to k) and records how it was called."""

    def __init__(self, *chunks):
        self.ranking = [(1.0 - i / 10, c) for i, c in enumerate(chunks)]
        self.calls = []

    def search(self, query, k=5, city=None):
        self.calls.append({"query": query, "k": k, "city": city})
        return self.ranking[:k]


def ids(results):
    return [c["id"] for _, c in results]


class TestCallsBothRetrievers:
    def test_passes_query_candidates_and_city_to_both(self):
        dense, bm25 = StubRetriever(A), StubRetriever(A)
        HybridRetriever(dense, bm25, n_candidates=7).search("metro", k=3, city="Lisbon")
        expected = [{"query": "metro", "k": 7, "city": "Lisbon"}]
        assert dense.calls == expected
        assert bm25.calls == expected

    def test_default_is_20_candidates_and_no_city(self):
        dense, bm25 = StubRetriever(A), StubRetriever(A)
        HybridRetriever(dense, bm25).search("metro")
        assert dense.calls == bm25.calls == [{"query": "metro", "k": 20, "city": None}]

    def test_asks_for_candidates_not_k(self):
        # Fusion needs a pool deeper than k: a chunk ranked 8th by dense and 2nd by
        # BM25 can end up in the top 3, but only if dense returned its 8th result.
        dense, bm25 = StubRetriever(A), StubRetriever(A)
        HybridRetriever(dense, bm25, n_candidates=20).search("metro", k=3)
        assert dense.calls[0]["k"] == 20


class TestFusion:
    def test_returns_top_k_best_first(self):
        dense, bm25 = StubRetriever(A, B, C, D), StubRetriever(B, A, E)
        results = HybridRetriever(dense, bm25).search("q", k=3)
        assert len(results) == 3
        scores = [s for s, _ in results]
        assert scores == sorted(scores, reverse=True)
        assert all(isinstance(s, float) for s in scores)

    def test_chunk_both_retrievers_like_wins(self):
        # C is 3rd for dense and 1st for BM25: 1/63 + 1/61 beats A's 1/61 alone.
        dense, bm25 = StubRetriever(A, B, C), StubRetriever(C)
        assert ids(HybridRetriever(dense, bm25).search("q", k=3))[0] == "Munich-001"

    def test_chunk_only_bm25_found_comes_back(self):
        # What hybrid search is for: an exact name dense search missed entirely.
        dense, bm25 = StubRetriever(A, B), StubRetriever(E)
        assert "Zurich-001" in ids(HybridRetriever(dense, bm25).search("q", k=3))

    def test_dense_wins_ties(self):
        # A (dense 1st) and E (BM25 1st) both score 1/61. Dense goes first into
        # rrf_fuse, so it wins ties: it's the retriever with the better track record.
        dense, bm25 = StubRetriever(A), StubRetriever(E)
        assert ids(HybridRetriever(dense, bm25).search("q", k=2)) == ["Lisbon-001", "Zurich-001"]

    def test_scores_are_rrf_scores(self):
        dense, bm25 = StubRetriever(A, B), StubRetriever(A)
        score, _ = HybridRetriever(dense, bm25).search("q", k=1)[0]
        assert score == pytest.approx(2 / 61)


class TestFewerResults:
    def test_bm25_finds_nothing(self):
        # BM25 returns [] when no chunk shares a word with the query: dense order is kept.
        dense, bm25 = StubRetriever(A, B, C), StubRetriever()
        assert ids(HybridRetriever(dense, bm25).search("q", k=2)) == ["Lisbon-001", "Lisbon-002"]

    def test_fewer_fused_chunks_than_k(self):
        dense, bm25 = StubRetriever(A), StubRetriever(A, B)
        assert ids(HybridRetriever(dense, bm25).search("q", k=5)) == ["Lisbon-001", "Lisbon-002"]


class TestWithRealBM25:
    CORPUS = [
        chunk("Bilbao-005", "Bilbao>Get in\nTake Bizkaibus A3247 from the arrivals hall to the city."),
        chunk("Bilbao-011", "Bilbao>Get around\nThe metro has two lines along the river."),
        chunk("Lisbon-013", "Lisbon>Get in\nThe metro red line connects the airport to the city."),
        chunk("Munich-030", "Munich>Drink\nBeer gardens and beer halls serve beer all day."),
        chunk("Dublin-001", "Dublin>Get in\nLocal buses from the airport take up to one hour."),
    ]

    def test_exact_code_reaches_the_top_k(self):
        # Dense (stubbed) ranks the A3247 chunk last; BM25 puts it first, which is
        # enough to lift it into the top 3.
        dense = StubRetriever(*[c for c in self.CORPUS if c["id"] != "Bilbao-005"], self.CORPUS[0])
        hybrid = HybridRetriever(dense, BM25Retriever(self.CORPUS))
        assert "Bilbao-005" in ids(hybrid.search("How much is the A3247 bus?", k=3))

    def test_unknown_city_error_comes_through(self):
        hybrid = HybridRetriever(StubRetriever(*self.CORPUS), BM25Retriever(self.CORPUS))
        with pytest.raises(ValueError):
            hybrid.search("metro", k=3, city="Atlantis")


class TestInPipeline:
    def test_works_as_the_pipeline_retriever(self):
        # Same search() interface as DenseRetriever, so RAGPipeline needs no changes.
        hybrid = HybridRetriever(StubRetriever(A, B, C), StubRetriever(C, A))
        pipeline = RAGPipeline(retriever=hybrid, caller=None, k=2)
        city, retrieved = pipeline.retrieve_chunks(city="Lisbon", question="metro")
        assert city == "Lisbon"
        assert ids(retrieved) == ["Lisbon-001", "Munich-001"]


class TestFusionSettings:
    def test_defaults(self):
        hybrid = HybridRetriever(StubRetriever(A), StubRetriever(A))
        assert (hybrid.k_rrf, hybrid.bm25_weight) == (60, 1.0)

    def test_k_rrf_is_used(self):
        score, _ = HybridRetriever(StubRetriever(A), StubRetriever(), k_rrf=10).search("q", k=1)[0]
        assert score == pytest.approx(1 / 11)

    def test_bm25_weight_can_win_a_disagreement(self):
        # A is dense's 1st, E is BM25's 1st: equal weights -> dense wins the tie,
        # a heavier BM25 -> E wins.
        dense, bm25 = StubRetriever(A), StubRetriever(E)
        assert ids(HybridRetriever(dense, bm25).search("q", k=1)) == ["Lisbon-001"]
        assert ids(HybridRetriever(dense, bm25, bm25_weight=1.5).search("q", k=1)) == ["Zurich-001"]
