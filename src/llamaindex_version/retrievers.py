from abc import ABC, abstractmethod

from llama_index.core import VectorStoreIndex
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.llms import MockLLM
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.retrievers.bm25 import BM25Retriever

from src.llamaindex_version.index import node_to_chunk


class LlamaIndexABC(ABC):
    retrievers: dict[str | None, BaseRetriever]

    def for_city(self, city: str | None) -> BaseRetriever:
        if city is None:
            return self.retrievers[None]
        if city.lower() not in self.retrievers:
            raise ValueError(f"No chunks for city {city!r}")
        return self.retrievers[city.lower()]

    @abstractmethod
    def search(self, query: str, k: int = 5, city: str | None = None) -> list[tuple[float, dict]]:
        """Best first: (score, chunk) pairs, at most k."""


class LlamaIndexDense(LlamaIndexABC):
    def __init__(self, index: VectorStoreIndex, n_candidates: int = 20):
        self.retrievers = {None: index.as_retriever(similarity_top_k=n_candidates)}
        cities = {node.metadata["city"] for node in index.docstore.docs.values()}
        for city in cities:
            filters = MetadataFilters(filters=[MetadataFilter(key="city", value=city)])
            self.retrievers[city.lower()] = index.as_retriever(similarity_top_k=n_candidates, filters=filters)

    def search(self, query: str, k: int = 5, city: str | None = None) -> list[tuple[float, dict]]:
        retriever = self.for_city(city)
        results = retriever.retrieve(query)[:k]
        return [
            (result.score, node_to_chunk(result.node))
            for result in results
        ]


class LlamaIndexBM25(LlamaIndexABC):
    def __init__(self, nodes: list[TextNode], n_candidates: int = 20):
        self.retrievers = {None: BM25Retriever(nodes=nodes, similarity_top_k=n_candidates)}
        cities = {node.metadata["city"] for node in nodes}
        for city in cities:
            filters = MetadataFilters(filters=[MetadataFilter(key="city", value=city)])
            self.retrievers[city.lower()] = BM25Retriever(nodes=nodes, similarity_top_k=n_candidates, filters=filters)

    def search(self, query: str, k: int = 5, city: str | None = None) -> list[tuple[float, dict]]:
        retriever = self.for_city(city)
        results = [
            r for r in retriever.retrieve(query) if r.score > 0
        ][:k]
        return [
            (result.score, node_to_chunk(result.node))
            for result in results
        ]


class LlamaIndexFusion(LlamaIndexABC):
    def __init__(self, dense: LlamaIndexDense, bm25: LlamaIndexBM25, n_candidates: int = 20):
        self.retrievers = {
            city: QueryFusionRetriever(
                [dense.retrievers[city], bm25.retrievers[city]],
                mode="reciprocal_rerank",
                num_queries=1,
                similarity_top_k=n_candidates,
                use_async=False,
                llm=MockLLM(),
            )
            for city in dense.retrievers
        }

    def search(self, query: str, k: int = 5, city: str | None = None) -> list[tuple[float, dict]]:
        retriever = self.for_city(city)
        results = retriever.retrieve(query)[:k]
        return [
            (result.score, node_to_chunk(result.node))
            for result in results
        ]
