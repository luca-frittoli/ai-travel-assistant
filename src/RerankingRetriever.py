from fastembed.rerank.cross_encoder import TextCrossEncoder

from src.config import DEFAULT_RERANKER
from src.fusion import rrf_fuse
from src.retriever import Retriever, Reranker


class CrossEncoderReranker:
    def __init__(
            self,
            model_name: str = DEFAULT_RERANKER
    ):
        self.model_name = model_name
        self.model = TextCrossEncoder(model_name=model_name)

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        return [float(score) for score in self.model.rerank(query, documents)]


class RerankingRetriever:
    def __init__(
            self,
            base: Retriever,
            reranker: Reranker,
            n_candidates: int = 20,
            fuse: bool = False,
            k_rrf: int = 60,
            rerank_weight: float = 1.0,
    ):
        self.base = base
        self.reranker = reranker
        self.n_candidates = n_candidates
        # fuse=False: the reranker's order replaces the base order.
        # fuse=True: RRF of both orders, so a chunk the base ranked first on a rare word
        # the cross-encoder doesn't know can't drop out. Scores are then RRF scores.
        self.fuse = fuse
        self.k_rrf = k_rrf
        self.rerank_weight = rerank_weight  # the reranker's RRF weight relative to the base (1.0)

    def search(self, query: str, k: int = 3, city: str | None = None) -> list[tuple[float, dict]]:

        ranking = self.base.search(query, k=max(k, self.n_candidates), city=city)

        if not ranking:
            return []

        documents = [
            document["text"] for score, document in ranking
        ]
        scores = self.reranker.rerank(query, documents=documents)

        reranked = [
            (new_score, document)
            for new_score, (_, document) in zip(scores, ranking)
        ]
        reranked.sort(key=lambda pair: pair[0], reverse=True)
        if self.fuse:
            # reranked first: it wins ties in rrf_fuse
            reranked = rrf_fuse([reranked, ranking], k_rrf=self.k_rrf, weights=[self.rerank_weight, 1.0])
        return reranked[:k]

