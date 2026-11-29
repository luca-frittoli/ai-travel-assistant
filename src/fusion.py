from collections import defaultdict


def rrf_fuse(rankings: list[list[tuple[float, dict]]], k_rrf: int = 60,
             weights: list[float] | None = None) -> list[tuple[float, dict]]:
    """Reciprocal Rank Fusion: sum weight / (k_rrf + rank) over rankings; input scores are ignored.

    weights: one per ranking (default 1.0 each), to trust one retriever more than another.
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError(f"{len(weights)} weights for {len(rankings)} rankings")

    score_dict = defaultdict(float)
    chunk_dict = {}
    for ranking, weight in zip(rankings, weights):
        for rank, (_, chunk) in enumerate(ranking, start=1):
            chunk_dict.setdefault(chunk["id"], chunk)
            score_dict[chunk["id"]] += weight / (k_rrf + rank)

    sorted_chunk_ids = sorted(score_dict, key=score_dict.get, reverse=True)
    return [
        (score_dict[chunk_id], chunk_dict[chunk_id]) for chunk_id in sorted_chunk_ids
    ]
