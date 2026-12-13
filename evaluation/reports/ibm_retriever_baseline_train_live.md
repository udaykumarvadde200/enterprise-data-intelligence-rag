# IBM watsonxDocsQA Retriever Baseline (live, split=train)

- **Generated (UTC):** `2026-12-12T11:47:50.272342+00:00`
- **Dataset:** `ibm-research/watsonxDocsQA` (`split=train`, `n=45` queries, `1144` docs -> `8390` chunks)
- **Relevance granularity:** `document_level (chunks mapped to doc_id)`
- **Hashes:** corpus `a29a27c19dca...`, split `dff47d1239de...`
- **Backends:** dense=`ollama:nomic-embed-text`, sparse=`BM25Okapi`, reranker=`cross-encoder/ms-marco-MiniLM-L6-v2`
- **Config:** `chunk_size=800`, `chunk_overlap=150`, `dense_k=10`, `sparse_k=10`, `fusion_k=60`, `candidate_k=10`, `rerank_k=5`, `max_chunks=5`, `min_score=-8.0`
- **Chroma collection:** `ibm_watsonx_docsqa_v1` in `evaluation\chroma_db_benchmark` (`count=8390`)

> **Note on K=10 & sample size:** `rerank_k=5` and `max_chunks=5` cap reranked stages at 5 chunks, so `@10` equals `@5` for reranked stages. Because `n=45`, treat small metric deltas cautiously.

## Stage Comparison (Document-Level Metrics)

| Stage | P@1 | P@5 | R@1 | R@3 | R@5 | R@10 | Hit@5 | MRR@5 | NDCG@5 | Zero-Res | Chunks | Mean ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense_only` | 0.689 | 0.187 | 0.689 | 0.911 | 0.933 | 1.000 | 0.933 | 0.791 | 0.827 | 0.000 (0) | 10.00 | 56.87 | 53.01 |
| `bm25_only` | 0.556 | 0.156 | 0.556 | 0.733 | 0.778 | 0.822 | 0.778 | 0.643 | 0.677 | 0.000 (0) | 10.00 | 181.32 | 209.79 |
| `hybrid_rrf` | 0.711 | 0.182 | 0.711 | 0.778 | 0.911 | 0.978 | 0.911 | 0.774 | 0.808 | 0.000 (0) | 10.00 | 242.61 | 292.11 |
| `hybrid_rrf_rerank` | 0.867 | 0.196 | 0.867 | 0.978 | 0.978 | 0.978 | 0.978 | 0.919 | 0.934 | 0.000 (0) | 5.00 | 379.65 | 461.24 |
| `hybrid_rrf_rerank_filter` | 0.867 | 0.196 | 0.867 | 0.978 | 0.978 | 0.978 | 0.978 | 0.919 | 0.934 | 0.000 (0) | 4.98 | 414.29 | 479.99 |

## Full K Breakdown (1, 3, 5, 10)

| Stage | K | Precision@K | ReturnedP@K | Recall@K | HitRate@K | MRR@K | NDCG@K |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense_only` | 1 | 0.689 | 0.689 | 0.689 | 0.689 | 0.689 | 0.689 |
| `dense_only` | 3 | 0.304 | 0.304 | 0.911 | 0.911 | 0.785 | 0.817 |
| `dense_only` | 5 | 0.187 | 0.197 | 0.933 | 0.933 | 0.791 | 0.827 |
| `dense_only` | 10 | 0.100 | 0.159 | 1.000 | 1.000 | 0.801 | 0.850 |
| `bm25_only` | 1 | 0.556 | 0.556 | 0.556 | 0.556 | 0.556 | 0.556 |
| `bm25_only` | 3 | 0.244 | 0.244 | 0.733 | 0.733 | 0.633 | 0.659 |
| `bm25_only` | 5 | 0.156 | 0.159 | 0.778 | 0.778 | 0.643 | 0.677 |
| `bm25_only` | 10 | 0.082 | 0.124 | 0.822 | 0.822 | 0.650 | 0.692 |
| `hybrid_rrf` | 1 | 0.711 | 0.711 | 0.711 | 0.711 | 0.711 | 0.711 |
| `hybrid_rrf` | 3 | 0.259 | 0.259 | 0.778 | 0.778 | 0.744 | 0.753 |
| `hybrid_rrf` | 5 | 0.182 | 0.190 | 0.911 | 0.911 | 0.774 | 0.808 |
| `hybrid_rrf` | 10 | 0.098 | 0.153 | 0.978 | 0.978 | 0.784 | 0.830 |
| `hybrid_rrf_rerank` | 1 | 0.867 | 0.867 | 0.867 | 0.867 | 0.867 | 0.867 |
| `hybrid_rrf_rerank` | 3 | 0.326 | 0.363 | 0.978 | 0.978 | 0.919 | 0.934 |
| `hybrid_rrf_rerank` | 5 | 0.196 | 0.296 | 0.978 | 0.978 | 0.919 | 0.934 |
| `hybrid_rrf_rerank` | 10 | 0.098 | 0.296 | 0.978 | 0.978 | 0.919 | 0.934 |
| `hybrid_rrf_rerank_filter` | 1 | 0.867 | 0.867 | 0.867 | 0.867 | 0.867 | 0.867 |
| `hybrid_rrf_rerank_filter` | 3 | 0.326 | 0.367 | 0.978 | 0.978 | 0.919 | 0.934 |
| `hybrid_rrf_rerank_filter` | 5 | 0.196 | 0.299 | 0.978 | 0.978 | 0.919 | 0.934 |
| `hybrid_rrf_rerank_filter` | 10 | 0.098 | 0.299 | 0.978 | 0.978 | 0.919 | 0.934 |

## Failure Cases in `hybrid_rrf_rerank_filter` (Recall@5 < 1.0: 1/45)

| Question ID | Target Doc ID | Retrieved Doc IDs | Chunks | Top Rerank Scores |
|---|---|---|---:|---|
| `train_29` | `777F72F32FD20E96C4A5F0CCA461FE9A79334E96` | `812C39CF410F9FE3F0D0E7C62ED1BC015370C849, E45EEB80195E54D02A6F6CB7505F1FB73B4D4DAB, C6223EEB52369B6B2BAA2B489C9DA41C882154B9, 6E25D98279484E1D63CDEEFDD1D6A9F1917F1BA8, 2BB452B4C9E3458BC02A9D392961E9C643E402DE` | 5 | 8.58, 7.10, 7.07 |
