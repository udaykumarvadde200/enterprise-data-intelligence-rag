# IBM watsonxDocsQA Retriever Baseline (live, split=test)

- **Generated (UTC):** `2026-12-12T11:48:51.215236+00:00`
- **Dataset:** `ibm-research/watsonxDocsQA` (`split=test`, `n=30` queries, `1144` docs -> `8390` chunks)
- **Relevance granularity:** `document_level (chunks mapped to doc_id)`
- **Hashes:** corpus `a29a27c19dca...`, split `e2f09efcca9c...`
- **Backends:** dense=`ollama:nomic-embed-text`, sparse=`BM25Okapi`, reranker=`cross-encoder/ms-marco-MiniLM-L6-v2`
- **Config:** `chunk_size=800`, `chunk_overlap=150`, `dense_k=10`, `sparse_k=10`, `fusion_k=60`, `candidate_k=10`, `rerank_k=5`, `max_chunks=5`, `min_score=-8.0`
- **Chroma collection:** `ibm_watsonx_docsqa_v1` in `evaluation\chroma_db_benchmark` (`count=8390`)

> **Note on K=10 & sample size:** `rerank_k=5` and `max_chunks=5` cap reranked stages at 5 chunks, so `@10` equals `@5` for reranked stages. Because `n=30`, treat small metric deltas cautiously.

## Stage Comparison (Document-Level Metrics)

| Stage | P@1 | P@5 | R@1 | R@3 | R@5 | R@10 | Hit@5 | MRR@5 | NDCG@5 | Zero-Res | Chunks | Mean ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense_only` | 0.733 | 0.187 | 0.733 | 0.933 | 0.933 | 0.933 | 0.933 | 0.828 | 0.855 | 0.000 (0) | 10.00 | 44.85 | 65.95 |
| `bm25_only` | 0.633 | 0.173 | 0.633 | 0.733 | 0.867 | 0.867 | 0.867 | 0.709 | 0.748 | 0.000 (0) | 10.00 | 177.07 | 212.30 |
| `hybrid_rrf` | 0.667 | 0.187 | 0.667 | 0.933 | 0.933 | 0.933 | 0.933 | 0.778 | 0.817 | 0.000 (0) | 10.00 | 264.80 | 303.16 |
| `hybrid_rrf_rerank` | 0.867 | 0.187 | 0.867 | 0.933 | 0.933 | 0.933 | 0.933 | 0.900 | 0.909 | 0.000 (0) | 5.00 | 416.34 | 484.08 |
| `hybrid_rrf_rerank_filter` | 0.867 | 0.187 | 0.867 | 0.933 | 0.933 | 0.933 | 0.933 | 0.900 | 0.909 | 0.000 (0) | 4.80 | 422.78 | 475.59 |

## Full K Breakdown (1, 3, 5, 10)

| Stage | K | Precision@K | ReturnedP@K | Recall@K | HitRate@K | MRR@K | NDCG@K |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense_only` | 1 | 0.733 | 0.733 | 0.733 | 0.733 | 0.733 | 0.733 |
| `dense_only` | 3 | 0.311 | 0.311 | 0.933 | 0.933 | 0.828 | 0.855 |
| `dense_only` | 5 | 0.187 | 0.193 | 0.933 | 0.933 | 0.828 | 0.855 |
| `dense_only` | 10 | 0.093 | 0.144 | 0.933 | 0.933 | 0.828 | 0.855 |
| `bm25_only` | 1 | 0.633 | 0.633 | 0.633 | 0.633 | 0.633 | 0.633 |
| `bm25_only` | 3 | 0.244 | 0.244 | 0.733 | 0.733 | 0.678 | 0.692 |
| `bm25_only` | 5 | 0.173 | 0.178 | 0.867 | 0.867 | 0.709 | 0.748 |
| `bm25_only` | 10 | 0.087 | 0.131 | 0.867 | 0.867 | 0.709 | 0.748 |
| `hybrid_rrf` | 1 | 0.667 | 0.667 | 0.667 | 0.667 | 0.667 | 0.667 |
| `hybrid_rrf` | 3 | 0.311 | 0.311 | 0.933 | 0.933 | 0.778 | 0.817 |
| `hybrid_rrf` | 5 | 0.187 | 0.190 | 0.933 | 0.933 | 0.778 | 0.817 |
| `hybrid_rrf` | 10 | 0.093 | 0.142 | 0.933 | 0.933 | 0.778 | 0.817 |
| `hybrid_rrf_rerank` | 1 | 0.867 | 0.867 | 0.867 | 0.867 | 0.867 | 0.867 |
| `hybrid_rrf_rerank` | 3 | 0.311 | 0.328 | 0.933 | 0.933 | 0.900 | 0.909 |
| `hybrid_rrf_rerank` | 5 | 0.187 | 0.261 | 0.933 | 0.933 | 0.900 | 0.909 |
| `hybrid_rrf_rerank` | 10 | 0.093 | 0.261 | 0.933 | 0.933 | 0.900 | 0.909 |
| `hybrid_rrf_rerank_filter` | 1 | 0.867 | 0.867 | 0.867 | 0.867 | 0.867 | 0.867 |
| `hybrid_rrf_rerank_filter` | 3 | 0.311 | 0.367 | 0.933 | 0.933 | 0.900 | 0.909 |
| `hybrid_rrf_rerank_filter` | 5 | 0.187 | 0.307 | 0.933 | 0.933 | 0.900 | 0.909 |
| `hybrid_rrf_rerank_filter` | 10 | 0.093 | 0.307 | 0.933 | 0.933 | 0.900 | 0.909 |

## Failure Cases in `hybrid_rrf_rerank_filter` (Recall@5 < 1.0: 2/30)

| Question ID | Target Doc ID | Retrieved Doc IDs | Chunks | Top Rerank Scores |
|---|---|---|---:|---|
| `test_5` | `F003581774D3028EF53E61A002C20A6D36BA8E00` | `42AE491240EF740E6A8C5CF32B817E606F554E49, 51747F17F413F1F34CFD73D170DE392D874D03DD, B6DC15D9F3F199C8BAB5F85EDA67D50627BB3E08, 2372AEEEB4DA6A3E94273CB46224ED09CD84CD9E, E5D702E67E93752155510B56A3B2F464E190EBA2` | 5 | 3.30, 3.14, 1.94 |
| `test_8` | `42AE491240EF740E6A8C5CF32B817E606F554E49` | `E59B59312D1EB3B2BA78D7E78993883BB3784C2B, 15A014C514B00FF78C689585F393E21BAE922DB2, 51747F17F413F1F34CFD73D170DE392D874D03DD, 2372AEEEB4DA6A3E94273CB46224ED09CD84CD9E` | 5 | 4.61, 3.41, 3.04 |
