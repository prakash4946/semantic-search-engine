"""Ranking metrics over graded relevance judgements."""
from __future__ import annotations

import math


def dcg_at_k(ranked_ids: list[str], judgements: dict[str, int], k: int) -> float:
    return sum((2 ** judgements.get(doc_id, 0) - 1) / math.log2(rank + 2)
               for rank, doc_id in enumerate(ranked_ids[:k]))


def ndcg_at_k(ranked_ids: list[str], judgements: dict[str, int], k: int = 10) -> float:
    ideal = sorted(judgements.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(rank + 2) for rank, g in enumerate(ideal))
    return dcg_at_k(ranked_ids, judgements, k) / idcg if idcg else 0.0


def reciprocal_rank(ranked_ids: list[str], judgements: dict[str, int]) -> float:
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if judgements.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def recall_at_k(ranked_ids: list[str], judgements: dict[str, int], k: int = 10) -> float:
    relevant = {d for d, g in judgements.items() if g > 0}
    if not relevant:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)


def evaluate(rankings: dict[str, list[str]], queries, k: int = 10) -> dict[str, float]:
    """Mean NDCG@k / MRR / recall@k for {query_id: ranked doc_ids}."""
    n = len(queries)
    return {
        f"ndcg@{k}": round(sum(ndcg_at_k(rankings[q.query_id], q.judgements, k) for q in queries) / n, 4),
        "mrr": round(sum(reciprocal_rank(rankings[q.query_id], q.judgements) for q in queries) / n, 4),
        f"recall@{k}": round(sum(recall_at_k(rankings[q.query_id], q.judgements, k) for q in queries) / n, 4),
    }
