from src.fusion import rrf_fuse
from src.retriever import Retriever


class HybridRetriever:
    def __init__(
            self,
            dense: Retriever,
            bm25: Retriever,
            n_candidates: int = 20
    ):
        self.dense = dense
        self.bm25 = bm25
        self.n_candidates = n_candidates

    def search(self, query: str, k: int = 5, city: str | None = None) -> list[tuple[float, dict]]:
        """Fuses dense and BM25 candidates with RRF and returns the top k."""
        # dense first: it wins ties in rrf_fuse
        rankings = [
            retriever.search(query, k=self.n_candidates, city=city)
            for retriever in [self.dense, self.bm25]
        ]
        fused_ranking = rrf_fuse(rankings)
        return fused_ranking[:k]
