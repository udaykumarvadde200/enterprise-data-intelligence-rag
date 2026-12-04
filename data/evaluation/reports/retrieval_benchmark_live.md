# Retrieval Quality Benchmark Report (live)

- **Generated (UTC):** `2026-12-04T03:21:17.424404+00:00`
- **Execution mode:** `live`
- **Dataset version:** `2.0.0` (22 docs -> 44 chunks at `chunk_size=800`, `chunk_overlap=150`)
- **Dataset SHA-256:** corpus `14e506ba36da...`, validation `c5266892b549...`, diagnostic_test `0edf08c1159c...`
- **Backends:** dense=`ollama:nomic-embed-text`, sparse=`BM25Okapi`, reranker=`cross-encoder/ms-marco-MiniLM-L6-v2`, multi_query=`live_ollama:llama3.2:3b(max_alternatives=2)`
- **Config:** `dense_k=10`, `sparse_k=10`, `fusion_k=60`, `candidate_k=10`, `rerank_k=5`, `max_chunks=5`, `max_characters=6000`, `min_score=-8.0`, `multi_query_alternatives=0`
- **Ollama Runtime:** server=`0.40.10`, embed=`nomic-embed-text:latest` (137M, F16, digest `0a109f422b47`), llm=`llama3.2:3b` (3.2B, Q4_K_M, digest `a80c4f17acd5`)

## Metric Denominators

- **`precision_at_k`:** Fixed cutoff k per query, averaged over N_answerable (|relevant_ids| > 0).
- **`returned_precision_at_k`:** min(k, len(unique_retrieved_docs)) per non-empty query (0.0 if empty), averaged over N_answerable.
- **`recall_at_k`:** |relevant_ids| per query, averaged over N_answerable.
- **`mrr_at_k`:** N_answerable (reciprocal rank of first relevant doc in top-k unique docs; 0.0 if none).
- **`hit_at_k`:** N_answerable (1.0 if >= 1 relevant doc in top-k unique docs; 0.0 otherwise).
- **`multi_source_coverage_at_k`:** N_multi_source (queries with |relevant_ids| >= 2 where ALL relevant docs appear in top-k).
- **`unanswerable_rejection_rate`:** N_unanswerable (queries with |relevant_ids| == 0 returning 0 chunks after filtering).

## Validation Split — Stage Comparison

| Stage | P@1 | P@3 | P@5 | RetP@5 | R@1 | R@3 | R@5 | MRR@1 | MRR@3 | MRR@5 | Hit@1 | Hit@3 | Hit@5 | MultiCov@5 | UnansRej | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense_only` | 1.000 | 0.489 | 0.293 | 0.371 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 23.14 |
| `bm25_only` | 1.000 | 0.489 | 0.293 | 0.368 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.05 |
| `hybrid_rrf` | 1.000 | 0.489 | 0.293 | 0.293 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 20.19 |
| `hybrid_rrf_rerank` | 1.000 | 0.489 | 0.293 | 0.398 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 125.69 |
| `hybrid_rrf_rerank_filter` | 1.000 | 0.489 | 0.293 | 0.756 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 123.92 |
| `full_pipeline_multiquery` | 1.000 | 0.489 | 0.293 | 0.778 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 769.09 |

### Validation Split — Exact Keyword Multi-Query Precision Delta

| K | Single-Query P@K | Multi-Query P@K | Single-Query MRR@K | Multi-Query MRR@K |
|---|---:|---:|---:|---:|
| @1 | 1.000 | 1.000 | 1.000 | 1.000 |
| @3 | 0.333 | 0.333 | 1.000 | 1.000 |
| @5 | 0.200 | 0.200 | 1.000 | 1.000 |

### Validation Split — Category Breakdown (`hybrid_rrf_rerank_filter`)

| Category | N | R@1 | R@3 | R@5 | MRR@5 | Hit@5 | MultiCov@5 | UnansRej |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `distractor` | 3 | 0.833 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | n/a |
| `exact_keyword` | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | n/a | n/a |
| `multi_hop` | 3 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | n/a |
| `multi_source` | 3 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | n/a |
| `semantic` | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | n/a | n/a |
| `unanswerable` | 3 | n/a | n/a | n/a | n/a | n/a | n/a | 1.000 |

## Test Split — Stage Comparison

| Stage | P@1 | P@3 | P@5 | RetP@5 | R@1 | R@3 | R@5 | MRR@1 | MRR@3 | MRR@5 | Hit@1 | Hit@3 | Hit@5 | MultiCov@5 | UnansRej | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense_only` | 0.947 | 0.474 | 0.295 | 0.368 | 0.711 | 0.947 | 0.974 | 0.947 | 0.965 | 0.965 | 0.947 | 1.000 | 1.000 | 0.900 | 0.000 | 27.23 |
| `bm25_only` | 0.895 | 0.474 | 0.284 | 0.347 | 0.658 | 0.947 | 0.947 | 0.895 | 0.947 | 0.947 | 0.895 | 1.000 | 1.000 | 0.800 | 0.000 | 1.17 |
| `hybrid_rrf` | 0.947 | 0.474 | 0.284 | 0.284 | 0.711 | 0.947 | 0.947 | 0.947 | 0.965 | 0.965 | 0.947 | 1.000 | 1.000 | 0.800 | 0.000 | 17.43 |
| `hybrid_rrf_rerank` | 1.000 | 0.491 | 0.295 | 0.392 | 0.737 | 0.974 | 0.974 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.900 | 0.000 | 126.03 |
| `hybrid_rrf_rerank_filter` | 1.000 | 0.491 | 0.295 | 0.597 | 0.737 | 0.974 | 0.974 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.900 | 0.667 | 149.13 |
| `full_pipeline_multiquery` | 1.000 | 0.491 | 0.295 | 0.600 | 0.737 | 0.974 | 0.974 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.900 | 0.667 | 658.64 |

### Test Split — Exact Keyword Multi-Query Precision Delta

| K | Single-Query P@K | Multi-Query P@K | Single-Query MRR@K | Multi-Query MRR@K |
|---|---:|---:|---:|---:|
| @1 | 1.000 | 1.000 | 1.000 | 1.000 |
| @3 | 0.333 | 0.333 | 1.000 | 1.000 |
| @5 | 0.200 | 0.200 | 1.000 | 1.000 |

### Test Split — Category Breakdown (`hybrid_rrf_rerank_filter`)

| Category | N | R@1 | R@3 | R@5 | MRR@5 | Hit@5 | MultiCov@5 | UnansRej |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `distractor` | 4 | 0.625 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | n/a |
| `exact_keyword` | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | n/a | n/a |
| `multi_hop` | 3 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | n/a |
| `multi_source` | 4 | 0.500 | 0.875 | 0.875 | 1.000 | 1.000 | 0.750 | n/a |
| `semantic` | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | n/a | n/a |
| `unanswerable` | 3 | n/a | n/a | n/a | n/a | n/a | n/a | 0.667 |

## Validation Ablations

### Dedup Order (`rerank_before_dedup` vs `dedup_before_rerank`)

| Order | P@5 | RetP@5 | R@5 | MRR@5 | MultiCov@5 | UnansRej |
|---|---:|---:|---:|---:|---:|---:|
| `rerank_before_dedup` | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 |
| `dedup_before_rerank` | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 |

### `ContextFilter.min_score` Sweep (Cross-Encoder Raw Logits on Validation)

| `min_score` | R@5 | MRR@5 | P@5 | RetP@5 | MultiCov@5 | UnansRej | Mean Chunks |
|---|---:|---:|---:|---:|---:|---:|---:|
| `None` | 1.000 | 1.000 | 0.293 | 0.398 | 1.000 | 0.000 | 5.00 |
| `-12.0` | 1.000 | 1.000 | 0.293 | 0.398 | 1.000 | 0.000 | 5.00 |
| `-10.0` | 1.000 | 1.000 | 0.293 | 0.557 | 1.000 | 1.000 | 3.22 |
| `-8.0` | 1.000 | 1.000 | 0.293 | 0.756 | 1.000 | 1.000 | 2.44 |
| `-6.0` | 0.967 | 1.000 | 0.280 | 0.900 | 0.857 | 1.000 | 1.78 |
| `-4.0` | 0.967 | 1.000 | 0.280 | 0.956 | 0.857 | 1.000 | 1.50 |
| `-2.0` | 0.967 | 1.000 | 0.280 | 0.956 | 0.857 | 1.000 | 1.39 |
| `0.0` | 0.833 | 0.933 | 0.227 | 0.933 | 0.429 | 1.000 | 1.00 |

### Multi-Query Execution Diagnostics

| Split | Calls | With Alts | Fallbacks | Mean Alts/Query | Mean Gen ms |
|---|---:|---:|---:|---:|---:|
| `validation` | 18 | 18 | 0 | 2.000 | 603.14 |
| `test` | 22 | 22 | 0 | 1.955 | 507.73 |

### Validation Parameter Grid (Default Feeder: dense_k=10, sparse_k=10) (54 Validation Configs)

#### Top Ranked Validation Configurations

| Rank | `cand_k` | `rerank_k` | `min_score` | Dedup Order | Cand | Chunks | P@5 | RetP@5 | R@5 | MRR@5 | MultiCov@5 | UnansRej | Mean ms |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 5 | -8.0 | `rerank_before_dedup` | 10.00 | 2.44 | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 | 164.95 |
| 2 | 10 | 8 | -8.0 | `rerank_before_dedup` | 10.00 | 2.44 | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 | 164.95 |
| 3 | 10 | 10 | -8.0 | `rerank_before_dedup` | 10.00 | 2.44 | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 | 164.95 |
| 4 | 10 | 5 | -8.0 | `dedup_before_rerank` | 10.00 | 2.44 | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 | 166.61 |
| 5 | 10 | 8 | -8.0 | `dedup_before_rerank` | 10.00 | 2.44 | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 | 166.61 |
| 6 | 10 | 10 | -8.0 | `dedup_before_rerank` | 10.00 | 2.44 | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 | 166.61 |
| 7 | 15 | 5 | -8.0 | `rerank_before_dedup` | 14.72 | 2.44 | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 | 205.17 |
| 8 | 15 | 8 | -8.0 | `rerank_before_dedup` | 14.72 | 2.44 | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 | 205.17 |
| 9 | 15 | 10 | -8.0 | `rerank_before_dedup` | 14.72 | 2.44 | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 | 205.17 |
| 10 | 15 | 5 | -8.0 | `dedup_before_rerank` | 14.72 | 2.44 | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 | 205.56 |

#### Paired Dedup Order Means

| Order | Mean R@5 | Mean MultiCov@5 | Mean UnansRej | Mean RetP@5 | Mean ms |
|---|---:|---:|---:|---:|---:|
| `rerank_before_dedup` | 0.989 | 0.952 | 1.000 | 0.735 | 194.35 |
| `dedup_before_rerank` | 0.989 | 0.952 | 1.000 | 0.735 | 195.29 |

#### Marginal Factor Averages

| Factor | Value | Configs | Mean Cand | Mean R@5 | Mean MultiCov@5 | Mean UnansRej | Mean RetP@5 | Mean Chunks | Mean ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `candidate_k` | `10` | 18 | 10.00 | 0.989 | 0.952 | 1.000 | 0.737 | 2.48 | 165.78 |
| `candidate_k` | `15` | 18 | 14.72 | 0.989 | 0.952 | 1.000 | 0.734 | 2.50 | 205.37 |
| `candidate_k` | `20` | 18 | 15.72 | 0.989 | 0.952 | 1.000 | 0.734 | 2.50 | 213.31 |
| `rerank_k` | `5` | 18 | 13.48 | 0.989 | 0.952 | 1.000 | 0.735 | 2.49 | 194.82 |
| `rerank_k` | `8` | 18 | 13.48 | 0.989 | 0.952 | 1.000 | 0.735 | 2.49 | 194.82 |
| `rerank_k` | `10` | 18 | 13.48 | 0.989 | 0.952 | 1.000 | 0.735 | 2.49 | 194.82 |
| `min_score` | `-10.0` | 18 | 13.48 | 1.000 | 1.000 | 1.000 | 0.557 | 3.22 | 194.82 |
| `min_score` | `-8.0` | 18 | 13.48 | 1.000 | 1.000 | 1.000 | 0.756 | 2.44 | 194.82 |
| `min_score` | `-6.0` | 18 | 13.48 | 0.967 | 0.857 | 1.000 | 0.893 | 1.81 | 194.82 |

### Validation Parameter Grid (Scaled Feeder: dense_k=sparse_k=candidate_k) (54 Validation Configs)

#### Top Ranked Validation Configurations

| Rank | `cand_k` | `rerank_k` | `min_score` | Dedup Order | Cand | Chunks | P@5 | RetP@5 | R@5 | MRR@5 | MultiCov@5 | UnansRej | Mean ms |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15 | 5 | -8.0 | `rerank_before_dedup` | 15.00 | 2.44 | 0.293 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 205.68 |
| 2 | 15 | 8 | -8.0 | `rerank_before_dedup` | 15.00 | 2.44 | 0.293 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 205.68 |
| 3 | 15 | 10 | -8.0 | `rerank_before_dedup` | 15.00 | 2.44 | 0.293 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 205.68 |
| 4 | 15 | 5 | -8.0 | `dedup_before_rerank` | 15.00 | 2.44 | 0.293 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 205.79 |
| 5 | 15 | 8 | -8.0 | `dedup_before_rerank` | 15.00 | 2.44 | 0.293 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 205.79 |
| 6 | 15 | 10 | -8.0 | `dedup_before_rerank` | 15.00 | 2.44 | 0.293 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 205.79 |
| 7 | 10 | 5 | -8.0 | `rerank_before_dedup` | 10.00 | 2.44 | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 | 164.84 |
| 8 | 10 | 8 | -8.0 | `rerank_before_dedup` | 10.00 | 2.44 | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 | 164.84 |
| 9 | 10 | 10 | -8.0 | `rerank_before_dedup` | 10.00 | 2.44 | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 | 164.84 |
| 10 | 10 | 5 | -8.0 | `dedup_before_rerank` | 10.00 | 2.44 | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 | 165.18 |

#### Paired Dedup Order Means

| Order | Mean R@5 | Mean MultiCov@5 | Mean UnansRej | Mean RetP@5 | Mean ms |
|---|---:|---:|---:|---:|---:|
| `rerank_before_dedup` | 0.989 | 0.952 | 1.000 | 0.739 | 208.82 |
| `dedup_before_rerank` | 0.989 | 0.952 | 1.000 | 0.739 | 209.74 |

#### Marginal Factor Averages

| Factor | Value | Configs | Mean Cand | Mean R@5 | Mean MultiCov@5 | Mean UnansRej | Mean RetP@5 | Mean Chunks | Mean ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `candidate_k` | `10` | 18 | 10.00 | 0.989 | 0.952 | 1.000 | 0.737 | 2.48 | 165.01 |
| `candidate_k` | `15` | 18 | 15.00 | 0.989 | 0.952 | 1.000 | 0.745 | 2.48 | 205.74 |
| `candidate_k` | `20` | 18 | 20.00 | 0.989 | 0.952 | 1.000 | 0.734 | 2.50 | 257.08 |
| `rerank_k` | `5` | 18 | 15.00 | 0.989 | 0.952 | 1.000 | 0.739 | 2.49 | 209.28 |
| `rerank_k` | `8` | 18 | 15.00 | 0.989 | 0.952 | 1.000 | 0.739 | 2.49 | 209.28 |
| `rerank_k` | `10` | 18 | 15.00 | 0.989 | 0.952 | 1.000 | 0.739 | 2.49 | 209.28 |
| `min_score` | `-10.0` | 18 | 15.00 | 1.000 | 1.000 | 1.000 | 0.560 | 3.22 | 209.28 |
| `min_score` | `-8.0` | 18 | 15.00 | 1.000 | 1.000 | 1.000 | 0.759 | 2.44 | 209.28 |
| `min_score` | `-6.0` | 18 | 15.00 | 0.967 | 0.857 | 1.000 | 0.896 | 1.80 | 209.28 |
