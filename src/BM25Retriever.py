import json
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from src.retriever import Retriever
from src.utils import tokenize


# Words every question starts with: rare in guide prose, so BM25 gives them a high IDF
# ("how" is in 12 of 571 chunks) and they add noise. Optional, see query_stopwords.
QUESTION_WORDS = frozenset({
    "how", "what", "where", "which", "when", "who", "why",
    "much", "many", "is", "are", "do", "does", "can", "i",
})


class BM25Retriever(Retriever):
    def __init__(
            self,
            chunks: list[dict],
            epsilon: float = 0.25,
            query_stopwords: frozenset[str] = frozenset(),
    ):
        """epsilon: BM25Okapi's IDF floor for words in more than half the chunks
        (as a fraction of the average IDF; 0 means they count for nothing).
        query_stopwords: tokens dropped from queries before scoring (chunks are untouched).
        """
        self.chunks = chunks
        self.chunk_cities = np.array([c['id'].split('-')[0].lower() for c in self.chunks])
        self.tokenized_chunks = [tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(self.tokenized_chunks, epsilon=epsilon)
        self.query_stopwords = query_stopwords

    @classmethod
    def load(cls, indexes_path: str = "indexes/sections_max_len", **kwargs):
        chunk_file_name = Path(indexes_path) / "chunks.json"
        with open(chunk_file_name, 'r', encoding='utf-8') as f:
            chunks = json.load(f)

        return cls(chunks, **kwargs)

    def search(self, query: str, k: int = 5, city: str | None = None) -> list[tuple[float, dict]]:
        query_tokens = [t for t in tokenize(query) if t not in self.query_stopwords]
        scores = self.bm25.get_scores(query_tokens)

        # keep chunks that share at least one word with the query (and are in the city, if given)
        mask = scores > 0
        if city:
            in_city = self.chunk_cities == city.lower()
            if not in_city.any():
                raise ValueError(f"No chunks for city {city!r}")
            mask &= in_city
        candidates = np.flatnonzero(mask)

        # sort the candidates by score; values stay global indexes into self.chunks
        top_k = candidates[np.argsort(scores[candidates])[::-1][:k]]
        return [
            (float(scores[i]), self.chunks[i])
            for i in top_k
        ]
