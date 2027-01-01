"""The LlamaIndex version of the default system, built in one place."""
import json
from pathlib import Path

from llama_index.embeddings.fastembed import FastEmbedEmbedding

from src.config import DEFAULT_EMBEDDING
from src.llamaindex_version.index import LLAMAINDEX_PATH, chunk_to_node, load_index
from src.llamaindex_version.retrievers import LlamaIndexBM25, LlamaIndexDense
from src.HybridRetriever import HybridRetriever
from src.retriever import Retriever


def load_llamaindex_retriever(indexes_path: str = "indexes/sections_max_len",
                              llamaindex_path: str = LLAMAINDEX_PATH) -> Retriever:
    """Raises FileNotFoundError if the index hasn't been built, ValueError if it's out of date."""
    with open(Path(indexes_path) / "chunks.json", 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    index = load_index(chunks, FastEmbedEmbedding(model_name=DEFAULT_EMBEDDING), llamaindex_path)
    return HybridRetriever(
        LlamaIndexDense(index), LlamaIndexBM25([chunk_to_node(c) for c in chunks]),
        k_rrf=10
    )
