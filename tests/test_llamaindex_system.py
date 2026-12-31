"""Tests for src.llamaindex_version.system: the LlamaIndex version, built in one place."""
import json

import pytest

import src.llamaindex_version.system as system
from src.llamaindex_version.index import build_index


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
