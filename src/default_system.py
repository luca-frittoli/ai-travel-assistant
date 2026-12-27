"""The default system chosen in Stage 7 (docs/stage7_guide.md), built in one place.

It is what `python -m scripts.evaluate --systems hybrid_city_detect --rewrite` runs.
"""
from src.BM25Retriever import QUESTION_WORDS, BM25Retriever
from src.DenseRetriever import DenseRetriever
from src.HybridRetriever import HybridRetriever
from src.LLMCaller import LLMCaller
from src.pipeline import RAGPipeline
from src.QueryRewriter import QueryRewriter


def load_default_pipeline(indexes_path: str = "indexes/sections_max_len") -> RAGPipeline:
    """Raises FileNotFoundError if the index hasn't been built."""
    dense = DenseRetriever.load(indexes_path=indexes_path)
    bm25 = BM25Retriever.load(indexes_path=indexes_path, query_stopwords=QUESTION_WORDS)
    caller = LLMCaller()
    return RAGPipeline(
        retriever=HybridRetriever(dense, bm25, k_rrf=10),
        caller=caller,
        detect_city_flag=True,
        ask_city_flag=True,
        rewriter=QueryRewriter(caller),
    )
