import math

from app.evaluation.metrics import (
    deduplicate_ids_preserve_order,
    hit_at_k,
    mrr_at_k,
    precision_at_k,
    recall_at_k,
    returned_precision_at_k,
)


def ndcg_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """
    Calculate binary NDCG@K over unique document IDs in rank order.

    Deduplicates retrieved_ids before scoring so multiple chunks from the same
    relevant document cannot inflate DCG above IDCG.
    """
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if not relevant_ids:
        return 0.0

    unique_ids = deduplicate_ids_preserve_order(retrieved_ids)[:k]
    dcg = 0.0
    for rank, doc_id in enumerate(unique_ids, start=1):
        if doc_id in relevant_ids:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(k, len(relevant_ids))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    if idcg == 0.0:
        return 0.0

    return dcg / idcg


__all__ = [
    "deduplicate_ids_preserve_order",
    "hit_at_k",
    "mrr_at_k",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "returned_precision_at_k",
]
