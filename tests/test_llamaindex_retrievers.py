"""Tests for src.llamaindex_version.retrievers: LlamaIndex search behind the project's interface.

    LlamaIndexDense(index, n_candidates=20)
    LlamaIndexBM25(nodes, n_candidates=20)
    .for_city(city) -> the LlamaIndex retriever for that city (None: no filter)
    .search(query, k=5, city=None) -> [(score, chunk), ...]   best first
"""
import pytest

from src.llamaindex_version.index import build_index, chunk_to_node
from src.llamaindex_version.retrievers import LlamaIndexBM25, LlamaIndexDense


@pytest.fixture(params=["dense", "bm25"])
def retriever(request, tmp_path, chunks, llamaindex_embedding):
    """Each test using this runs twice, once per class."""
    if request.param == "dense":
        return LlamaIndexDense(build_index(chunks, llamaindex_embedding, str(tmp_path)))
    return LlamaIndexBM25([chunk_to_node(c) for c in chunks])


def test_returns_scores_and_original_chunks(retriever, chunks):
    results = retriever.search("beer halls", k=1)
    assert len(results) == 1
    assert results[0][1] == chunks[2]
    assert isinstance(results[0][0], float)


def test_city_filter_in_any_case(retriever):
    results = retriever.search("airport", k=4, city="dublin")
    assert [c["id"] for _, c in results] == ["Dublin-001"]


def test_unknown_city_raises(retriever):
    with pytest.raises(ValueError):
        retriever.search("metro", city="Atlantis")


def test_bm25_returns_nothing_when_no_word_matches(chunks):
    # LlamaIndex always returns n_candidates chunks, and fills up with chunks that score 0,
    # even from other cities. Those must be dropped.
    bm25 = LlamaIndexBM25([chunk_to_node(c) for c in chunks])
    assert bm25.search("txupinazo", k=3, city="Lisbon") == []


def test_builtin_fusion_uses_k_60(tmp_path, chunks, llamaindex_embedding):
    # LlamaIndex's RRF constant is fixed at 60 and its ranks start at 0, so a chunk that is
    # first in both lists scores 1/60 + 1/60. Temporary: replaced by HybridRetriever (k_rrf=10).
    from src.llamaindex_version.retrievers import LlamaIndexFusion

    dense = LlamaIndexDense(build_index(chunks, llamaindex_embedding, str(tmp_path)))
    bm25 = LlamaIndexBM25([chunk_to_node(c) for c in chunks])
    results = LlamaIndexFusion(dense, bm25).search("beer halls", k=1)
    assert len(results) == 1
    score, chunk = results[0]
    assert chunk == chunks[2]
    assert score == pytest.approx(2 / 60)
