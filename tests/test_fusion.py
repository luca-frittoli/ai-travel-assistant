"""Tests for src.fusion.rrf_fuse: Reciprocal Rank Fusion of several rankings.

    rrf_fuse(rankings, k_rrf=60) -> [(rrf_score, chunk), ...]   best first

Each ranking is a retriever's output, [(score, chunk), ...] best first. A chunk
gets 1 / (k_rrf + rank) from every ranking it appears in (rank starts at 1),
summed. The input scores are ignored: only positions count, which is why dense
(~0.3-0.9) and BM25 (0-20+) can be fused without normalising them.

Pure function, no models: rankings are built by hand.
"""
import copy

import pytest

from src.fusion import rrf_fuse


def chunk(chunk_id: str) -> dict:
    return {"id": chunk_id, "city": chunk_id.split("-")[0], "sections": ["See"], "text": chunk_id}


A, B, C, D = chunk("Lisbon-001"), chunk("Lisbon-002"), chunk("Munich-001"), chunk("Dublin-001")


def ranking(*chunks, scores=None) -> list[tuple[float, dict]]:
    """A retriever-style result: (score, chunk) pairs, best first, with made-up decreasing scores."""
    scores = scores or [10.0 - i for i in range(len(chunks))]
    return list(zip(scores, chunks))


def ids(results):
    return [c["id"] for _, c in results]


class TestSingleRanking:
    def test_keeps_the_order(self):
        assert ids(rrf_fuse([ranking(A, B, C)])) == ["Lisbon-001", "Lisbon-002", "Munich-001"]

    def test_scores_are_one_over_k_plus_rank(self):
        scores = [s for s, _ in rrf_fuse([ranking(A, B)])]
        assert scores == pytest.approx([1 / 61, 1 / 62])

    def test_k_rrf_changes_the_scores(self):
        scores = [s for s, _ in rrf_fuse([ranking(A, B)], k_rrf=0)]
        assert scores == pytest.approx([1.0, 1 / 2])


class TestFusion:
    def test_scores_add_up_across_rankings(self):
        fused = dict((c["id"], s) for s, c in rrf_fuse([ranking(A, B), ranking(A, C)]))
        assert fused["Lisbon-001"] == pytest.approx(2 / 61)

    def test_first_in_both_beats_first_in_one(self):
        assert ids(rrf_fuse([ranking(A, B), ranking(A, C)]))[0] == "Lisbon-001"

    def test_agreement_beats_a_single_top_spot(self):
        # The point of RRF: 2nd in both lists (2/62) beats 1st in only one (1/61).
        assert ids(rrf_fuse([ranking(B, A), ranking(C, A)]))[0] == "Lisbon-001"

    def test_chunk_in_only_one_ranking_still_comes_back(self):
        # BM25 may find a chunk dense search missed entirely: that's what hybrid search is for.
        assert set(ids(rrf_fuse([ranking(A, B), ranking(C)]))) == {"Lisbon-001", "Lisbon-002", "Munich-001"}

    def test_returns_every_chunk_once(self):
        # No top-k cut here: the caller (HybridRetriever) decides how many to keep.
        assert sorted(ids(rrf_fuse([ranking(A, B, C), ranking(C, D, A)]))) == \
            ["Dublin-001", "Lisbon-001", "Lisbon-002", "Munich-001"]

    def test_three_rankings(self):
        # Works for any number of lists (multi-query rewriting will fuse 3 or more).
        fused = rrf_fuse([ranking(A, B), ranking(B, A), ranking(B, C)])
        assert ids(fused)[0] == "Lisbon-002"


class TestInputScoresAreIgnored:
    def test_only_positions_matter(self):
        dense = ranking(A, B, scores=[0.82, 0.79])
        bm25_small = ranking(C, A, scores=[0.5, 0.4])
        bm25_huge = ranking(C, A, scores=[25.0, 3.0])
        assert rrf_fuse([dense, bm25_small]) == rrf_fuse([dense, bm25_huge])


class TestChunkIdentity:
    def test_chunks_are_matched_by_id_not_by_object(self):
        # Two retrievers may load their own copies of chunks.json: same id, different dicts.
        a_copy = copy.deepcopy(A)
        fused = rrf_fuse([ranking(A, B), ranking(a_copy, C)])
        assert ids(fused).count("Lisbon-001") == 1
        assert fused[0][0] == pytest.approx(2 / 61)

    def test_returns_chunk_dicts(self):
        _, first = rrf_fuse([ranking(A, B)])[0]
        assert first == A


class TestTiesAndEdgeCases:
    def test_ties_keep_first_appearance_order(self):
        # A and C are both 1st in one list (1/61 each). A design choice: on a tie,
        # the chunk seen first wins (first ranking, then position), so results are
        # deterministic. Put the ranking you trust more first.
        assert ids(rrf_fuse([ranking(A), ranking(C)])) == ["Lisbon-001", "Munich-001"]
        assert ids(rrf_fuse([ranking(C), ranking(A)])) == ["Munich-001", "Lisbon-001"]

    @pytest.mark.parametrize("rankings", [[], [[]], [[], []]])
    def test_empty_input_gives_empty_output(self, rankings):
        assert rrf_fuse(rankings) == []

    def test_an_empty_ranking_is_just_skipped(self):
        # BM25 returns [] when no chunk shares a word with the query.
        assert ids(rrf_fuse([ranking(A, B), []])) == ["Lisbon-001", "Lisbon-002"]

    def test_input_is_not_modified(self):
        rankings = [ranking(A, B), ranking(B, C)]
        before = copy.deepcopy(rankings)
        rrf_fuse(rankings)
        assert rankings == before

    def test_scores_are_floats(self):
        assert all(isinstance(s, float) for s, _ in rrf_fuse([ranking(A, B), ranking(C)]))


class TestWeights:
    def test_weight_scales_a_rankings_contribution(self):
        fused = dict((c["id"], s) for s, c in rrf_fuse([ranking(A), ranking(C)], weights=[1.0, 2.0]))
        assert fused["Lisbon-001"] == pytest.approx(1 / 61)
        assert fused["Munich-001"] == pytest.approx(2 / 61)

    def test_heavier_ranking_wins_a_disagreement(self):
        assert ids(rrf_fuse([ranking(A), ranking(C)], weights=[1.0, 1.5]))[0] == "Munich-001"

    def test_default_is_equal_weights(self):
        rankings = [ranking(A, B), ranking(C, A)]
        assert rrf_fuse(rankings) == rrf_fuse(rankings, weights=[1.0, 1.0])

    def test_one_weight_per_ranking(self):
        with pytest.raises(ValueError):
            rrf_fuse([ranking(A), ranking(C)], weights=[1.0])
