def deduplicate_ids_preserve_order(retrieved_ids: list[str]) -> list[str]:
    """Deduplicate retrieved document IDs while preserving first-seen rank."""
    return list(dict.fromkeys(doc_id for doc_id in retrieved_ids if doc_id))


def precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """
    Calculate Precision@K with fixed cutoff denominator k.

    Denominator: k (evaluates top-k ranking slots over answerable queries).
    """
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if not relevant_ids:
        return 0.0

    retrieved = set(retrieved_ids[:k])
    return len(retrieved & relevant_ids) / k


def returned_precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """
    Calculate precision over actually returned results within top-k.

    Denominator: min(k, len(retrieved_ids)) when non-empty, else 0.0.
    Useful after threshold filtering where fewer than k items are returned.
    """
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if not relevant_ids:
        return 0.0

    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0

    return len(set(top_k) & relevant_ids) / len(top_k)


def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """
    Calculate the fraction of relevant documents retrieved in top-k.

    Denominator: |relevant_ids| per answerable query.
    """
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if not relevant_ids:
        return 0.0

    retrieved = set(retrieved_ids[:k])
    return len(retrieved & relevant_ids) / len(relevant_ids)


def mrr_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """
    Calculate reciprocal rank of the first relevant result in top-k.

    Denominator: N_answerable when averaged across answerable queries.
    """
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    for rank, document_id in enumerate(retrieved_ids[:k], start=1):
        if document_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def hit_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """
    Return 1.0 if at least one relevant document appears in top-k, else 0.0.

    Denominator: N_answerable when averaged across answerable queries.
    """
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if not relevant_ids:
        return 0.0

    return 1.0 if (set(retrieved_ids[:k]) & relevant_ids) else 0.0


def multi_source_coverage_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float | None:
    """
    Return 1.0 if all relevant documents appear in top-k for multi-source queries.

    Returns None when |relevant_ids| < 2 so single-source queries are excluded
    from the multi-source coverage denominator.
    """
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if len(relevant_ids) < 2:
        return None

    return 1.0 if relevant_ids.issubset(set(retrieved_ids[:k])) else 0.0


def unanswerable_rejection_rate(retrieved_counts: list[int]) -> float | None:
    """
    Fraction of unanswerable queries returning zero chunks after filtering.

    Denominator: N_unanswerable (returns None when no unanswerable cases exist).
    """
    if not retrieved_counts:
        return None

    rejected = sum(1 for count in retrieved_counts if count == 0)
    return rejected / len(retrieved_counts)