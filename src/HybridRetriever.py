from src.fusion import rrf_fuse
from src.retriever import Retriever


class HybridRetriever:
    def __init__(
            self,
            dense: Retriever,
            bm25: Retriever,
            n_candidates: int = 20,
            k_rrf: int = 60,
            bm25_weight: float = 1.0,
    ):
        self.dense = dense
        self.bm25 = bm25
        self.n_candidates = n_candidates
        self.k_rrf = k_rrf              # smaller: top ranks count more than middle ones
        self.bm25_weight = bm25_weight  # BM25's RRF weight relative to dense (1.0)

    def search(self, query: str, k: int = 5, city: str | None = None) -> list[tuple[float, dict]]:
        """Fuses dense and BM25 candidates with RRF and returns the top k."""
        # dense first: it wins ties in rrf_fuse
        rankings = [
            retriever.search(query, k=self.n_candidates, city=city)
            for retriever in [self.dense, self.bm25]
        ]
        fused_ranking = rrf_fuse(rankings, k_rrf=self.k_rrf, weights=[1.0, self.bm25_weight])
        return fused_ranking[:k]
