from collections import defaultdict


def rrf_fuse(rankings: list[list[tuple[float, dict]]], k_rrf: int = 60) -> list[tuple[float, dict]]:
    """Reciprocal Rank Fusion: sum 1 / (k_rrf + rank) over rankings; input scores are ignored."""
    score_dict = defaultdict(float)
    chunk_dict = {}
    for ranking in rankings:
        for rank, (_, chunk) in enumerate(ranking, start=1):
            chunk_dict.setdefault(chunk["id"], chunk)
            score_dict[chunk["id"]] += 1 / (k_rrf + rank)

    sorted_chunk_ids = sorted(score_dict, key=score_dict.get, reverse=True)
    return [
        (score_dict[chunk_id], chunk_dict[chunk_id]) for chunk_id in sorted_chunk_ids
    ]
