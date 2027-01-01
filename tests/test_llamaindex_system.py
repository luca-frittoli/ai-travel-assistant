"""Tests for src.llamaindex_version.system: the LlamaIndex version, built in one place."""
import json

import pytest

from src.config import DEFAULT_LLM, EXCERPT_IDS, QUESTION_RULES
from src.HybridRetriever import HybridRetriever
import src.llamaindex_version.system as system
from src.llamaindex_version.index import build_index
from src.llamaindex_version.llm import LlamaIndexCaller, LlamaIndexRewriter


@pytest.fixture
def paths(tmp_path, chunks, llamaindex_embedding, monkeypatch):
    """A small chunks.json and a saved LlamaIndex index, with no model download."""
    monkeypatch.setattr(system, "FastEmbedEmbedding", lambda model_name: llamaindex_embedding)
    (tmp_path / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    build_index(chunks, llamaindex_embedding, str(tmp_path / "llamaindex"))
    return {"indexes_path": str(tmp_path), "llamaindex_path": str(tmp_path / "llamaindex")}


def test_retriever_searches_the_saved_index(paths, chunks):
    results = system.load_llamaindex_retriever(**paths).search("beer halls", k=1)
    assert [chunk for _, chunk in results] == [chunks[2]]


def test_missing_index_raises_file_not_found(paths):
    with pytest.raises(FileNotFoundError):
        system.load_llamaindex_retriever(**{**paths, "llamaindex_path": "nothing"})

def test_load_hybrid_retriever_has_the_correct_form(paths):
    hybrid_retriever = system.load_llamaindex_retriever(**paths)
    assert isinstance(hybrid_retriever, HybridRetriever)
    assert hybrid_retriever.k_rrf == 10
    assert hybrid_retriever.n_candidates == 20


def test_pipeline_uses_the_default_systems_settings(paths):
    pipeline = system.load_llamaindex_pipeline(**paths)
    assert pipeline.k == 3
    assert pipeline.detect_city_flag and pipeline.ask_city_flag
    assert pipeline.question_rules == QUESTION_RULES
    assert pipeline.excerpt_ids == EXCERPT_IDS
    assert isinstance(pipeline.retriever, HybridRetriever)
    assert isinstance(pipeline.caller, LlamaIndexCaller)
    assert isinstance(pipeline.rewriter, LlamaIndexRewriter)
    assert pipeline.caller.model_name == pipeline.rewriter.model_name == DEFAULT_LLM
