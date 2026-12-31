"""Tests for src.llamaindex_version.index: chunks to LlamaIndex nodes, and the saved index.

    chunk_to_node(chunk) -> TextNode          node_to_chunk(node) -> the same chunk
    build_index(chunks, embed_model, path)    builds the index and saves it
    load_index(chunks, embed_model, path)     loads it, or raises if it's missing or out of date
"""
import pytest
from llama_index.core.schema import MetadataMode

from src.llamaindex_version.index import build_index, chunk_to_node, load_index, node_to_chunk

CHUNK = {"id": "Lisbon-001", "city": "Lisbon", "path": ["Get in", "By plane"], "sections": ["Get in"],
         "text": "Lisbon>Get in\nThe metro red line.", "url": "https://example.org/Lisbon#Get_in"}


def test_chunk_survives_the_round_trip():
    assert node_to_chunk(chunk_to_node(CHUNK)) == CHUNK


@pytest.mark.parametrize("mode", [MetadataMode.EMBED, MetadataMode.LLM])
def test_only_the_text_is_embedded_or_sent(mode):
    # By default LlamaIndex puts the metadata in front of the text, which changes the vectors.
    assert chunk_to_node(CHUNK).get_content(metadata_mode=mode) == CHUNK["text"]


def test_saved_index_loads_with_the_same_chunks(tmp_path, chunks, llamaindex_embedding):
    build_index(chunks, llamaindex_embedding, str(tmp_path))
    index = load_index(chunks, llamaindex_embedding, str(tmp_path))
    assert [node_to_chunk(n) for n in index.docstore.docs.values()] == chunks


def test_missing_index_raises_file_not_found(tmp_path, chunks, llamaindex_embedding):
    with pytest.raises(FileNotFoundError):
        load_index(chunks, llamaindex_embedding, str(tmp_path / "nothing"))


def test_changed_chunk_text_is_refused(tmp_path, chunks, llamaindex_embedding):
    # chunks.json was rebuilt but the index wasn't: fail instead of answering from old text.
    build_index(chunks, llamaindex_embedding, str(tmp_path))
    changed = [{**chunks[0], "text": "new text"}, *chunks[1:]]
    with pytest.raises(ValueError, match="build_llamaindex"):
        load_index(changed, llamaindex_embedding, str(tmp_path))
