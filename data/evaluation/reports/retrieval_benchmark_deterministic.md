# Retrieval Quality Benchmark Report (deterministic)

- **Generated (UTC):** `2026-12-04T03:17:56.708775+00:00`
- **Execution mode:** `deterministic`
- **Dataset version:** `2.0.0` (22 docs -> 44 chunks at `chunk_size=800`, `chunk_overlap=150`)
- **Dataset SHA-256:** corpus `14e506ba36da...`, validation `c5266892b549...`, diagnostic_test `0edf08c1159c...`
- **Backends:** dense=`local-sentence-transformer:sentence-transformers/all-MiniLM-L6-v2`, sparse=`BM25Okapi`, reranker=`cross-encoder/ms-marco-MiniLM-L6-v2`, multi_query=`deterministic_paraphrases`
- **Config:** `dense_k=10`, `sparse_k=10`, `fusion_k=60`, `candidate_k=10`, `rerank_k=5`, `max_chunks=5`, `max_characters=6000`, `min_score=-8.0`, `multi_query_alternatives=0`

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
| `dense_only` | 0.933 | 0.467 | 0.280 | 0.362 | 0.700 | 0.967 | 0.967 | 0.933 | 0.967 | 0.967 | 0.933 | 1.000 | 1.000 | 0.857 | 0.000 | 11.25 |
| `bm25_only` | 1.000 | 0.489 | 0.293 | 0.368 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.17 |
| `hybrid_rrf` | 1.000 | 0.467 | 0.293 | 0.293 | 0.767 | 0.967 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 12.88 |
| `hybrid_rrf_rerank` | 1.000 | 0.489 | 0.293 | 0.390 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 115.15 |
| `hybrid_rrf_rerank_filter` | 1.000 | 0.489 | 0.293 | 0.767 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 113.77 |
| `full_pipeline_multiquery` | 1.000 | 0.489 | 0.293 | 0.767 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 136.55 |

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
| `dense_only` | 0.947 | 0.491 | 0.305 | 0.375 | 0.711 | 0.974 | 1.000 | 0.947 | 0.974 | 0.974 | 0.947 | 1.000 | 1.000 | 1.000 | 0.000 | 10.73 |
| `bm25_only` | 0.895 | 0.474 | 0.284 | 0.347 | 0.658 | 0.947 | 0.947 | 0.895 | 0.947 | 0.947 | 0.895 | 1.000 | 1.000 | 0.800 | 0.000 | 1.02 |
| `hybrid_rrf` | 0.947 | 0.474 | 0.305 | 0.305 | 0.711 | 0.947 | 1.000 | 0.947 | 0.974 | 0.974 | 0.947 | 1.000 | 1.000 | 1.000 | 0.000 | 12.73 |
| `hybrid_rrf_rerank` | 1.000 | 0.491 | 0.295 | 0.377 | 0.737 | 0.974 | 0.974 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.900 | 0.000 | 113.33 |
| `hybrid_rrf_rerank_filter` | 1.000 | 0.491 | 0.295 | 0.603 | 0.737 | 0.974 | 0.974 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.900 | 0.667 | 114.45 |
| `full_pipeline_multiquery` | 1.000 | 0.491 | 0.295 | 0.615 | 0.737 | 0.974 | 0.974 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.900 | 0.667 | 134.72 |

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
| `rerank_before_dedup` | 0.293 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 |
| `dedup_before_rerank` | 0.293 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 |

### `ContextFilter.min_score` Sweep (Cross-Encoder Raw Logits on Validation)

| `min_score` | R@5 | MRR@5 | P@5 | RetP@5 | MultiCov@5 | UnansRej | Mean Chunks |
|---|---:|---:|---:|---:|---:|---:|---:|
| `None` | 1.000 | 1.000 | 0.293 | 0.390 | 1.000 | 0.000 | 5.00 |
| `-12.0` | 1.000 | 1.000 | 0.293 | 0.390 | 1.000 | 0.000 | 5.00 |
| `-10.0` | 1.000 | 1.000 | 0.293 | 0.582 | 1.000 | 1.000 | 3.11 |
| `-8.0` | 1.000 | 1.000 | 0.293 | 0.767 | 1.000 | 1.000 | 2.39 |
| `-6.0` | 0.967 | 1.000 | 0.280 | 0.933 | 0.857 | 1.000 | 1.72 |
| `-4.0` | 0.967 | 1.000 | 0.280 | 0.956 | 0.857 | 1.000 | 1.50 |
| `-2.0` | 0.967 | 1.000 | 0.280 | 0.956 | 0.857 | 1.000 | 1.39 |
| `0.0` | 0.833 | 0.933 | 0.227 | 0.933 | 0.429 | 1.000 | 1.00 |

### Multi-Query Execution Diagnostics

| Split | Calls | With Alts | Fallbacks | Mean Alts/Query | Mean Gen ms |
|---|---:|---:|---:|---:|---:|
| `validation` | 18 | 15 | 3 | 1.667 | 0.00 |
| `test` | 22 | 19 | 3 | 1.727 | 0.00 |

### Validation Parameter Grid (Default Feeder: dense_k=10, sparse_k=10) (54 Validation Configs)

#### Top Ranked Validation Configurations

| Rank | `cand_k` | `rerank_k` | `min_score` | Dedup Order | Cand | Chunks | P@5 | RetP@5 | R@5 | MRR@5 | MultiCov@5 | UnansRej | Mean ms |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 5 | -8.0 | `rerank_before_dedup` | 10.00 | 2.39 | 0.293 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 112.89 |
| 2 | 10 | 8 | -8.0 | `rerank_before_dedup` | 10.00 | 2.39 | 0.293 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 112.89 |
| 3 | 10 | 10 | -8.0 | `rerank_before_dedup` | 10.00 | 2.39 | 0.293 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 112.89 |
| 4 | 10 | 5 | -8.0 | `dedup_before_rerank` | 10.00 | 2.39 | 0.293 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 113.58 |
| 5 | 10 | 8 | -8.0 | `dedup_before_rerank` | 10.00 | 2.39 | 0.293 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 113.58 |
| 6 | 10 | 10 | -8.0 | `dedup_before_rerank` | 10.00 | 2.39 | 0.293 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 113.58 |
| 7 | 15 | 5 | -8.0 | `rerank_before_dedup` | 14.56 | 2.44 | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 | 150.86 |
| 8 | 15 | 8 | -8.0 | `rerank_before_dedup` | 14.56 | 2.44 | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 | 150.86 |
| 9 | 15 | 10 | -8.0 | `rerank_before_dedup` | 14.56 | 2.44 | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 | 150.86 |
| 10 | 15 | 5 | -8.0 | `dedup_before_rerank` | 14.56 | 2.44 | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 | 151.14 |

#### Paired Dedup Order Means

| Order | Mean R@5 | Mean MultiCov@5 | Mean UnansRej | Mean RetP@5 | Mean ms |
|---|---:|---:|---:|---:|---:|
| `rerank_before_dedup` | 0.989 | 0.952 | 1.000 | 0.745 | 142.41 |
| `dedup_before_rerank` | 0.989 | 0.952 | 1.000 | 0.745 | 142.03 |

#### Marginal Factor Averages

| Factor | Value | Configs | Mean Cand | Mean R@5 | Mean MultiCov@5 | Mean UnansRej | Mean RetP@5 | Mean Chunks | Mean ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `candidate_k` | `10` | 18 | 10.00 | 0.989 | 0.952 | 1.000 | 0.761 | 2.41 | 113.23 |
| `candidate_k` | `15` | 18 | 14.56 | 0.989 | 0.952 | 1.000 | 0.737 | 2.48 | 151.00 |
| `candidate_k` | `20` | 18 | 15.67 | 0.989 | 0.952 | 1.000 | 0.737 | 2.48 | 162.43 |
| `rerank_k` | `5` | 18 | 13.41 | 0.989 | 0.952 | 1.000 | 0.745 | 2.46 | 142.22 |
| `rerank_k` | `8` | 18 | 13.41 | 0.989 | 0.952 | 1.000 | 0.745 | 2.46 | 142.22 |
| `rerank_k` | `10` | 18 | 13.41 | 0.989 | 0.952 | 1.000 | 0.745 | 2.46 | 142.22 |
| `min_score` | `-10.0` | 18 | 13.41 | 1.000 | 1.000 | 1.000 | 0.565 | 3.19 | 142.22 |
| `min_score` | `-8.0` | 18 | 13.41 | 1.000 | 1.000 | 1.000 | 0.759 | 2.43 | 142.22 |
| `min_score` | `-6.0` | 18 | 13.41 | 0.967 | 0.857 | 1.000 | 0.911 | 1.76 | 142.22 |

### Validation Parameter Grid (Scaled Feeder: dense_k=sparse_k=candidate_k) (54 Validation Configs)

#### Top Ranked Validation Configurations

| Rank | `cand_k` | `rerank_k` | `min_score` | Dedup Order | Cand | Chunks | P@5 | RetP@5 | R@5 | MRR@5 | MultiCov@5 | UnansRej | Mean ms |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 5 | -8.0 | `rerank_before_dedup` | 10.00 | 2.39 | 0.293 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 113.60 |
| 2 | 10 | 8 | -8.0 | `rerank_before_dedup` | 10.00 | 2.39 | 0.293 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 113.60 |
| 3 | 10 | 10 | -8.0 | `rerank_before_dedup` | 10.00 | 2.39 | 0.293 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 113.60 |
| 4 | 10 | 5 | -8.0 | `dedup_before_rerank` | 10.00 | 2.39 | 0.293 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 116.78 |
| 5 | 10 | 8 | -8.0 | `dedup_before_rerank` | 10.00 | 2.39 | 0.293 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 116.78 |
| 6 | 10 | 10 | -8.0 | `dedup_before_rerank` | 10.00 | 2.39 | 0.293 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 116.78 |
| 7 | 15 | 5 | -8.0 | `rerank_before_dedup` | 15.00 | 2.44 | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 | 155.84 |
| 8 | 15 | 8 | -8.0 | `rerank_before_dedup` | 15.00 | 2.44 | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 | 155.84 |
| 9 | 15 | 10 | -8.0 | `rerank_before_dedup` | 15.00 | 2.44 | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 | 155.84 |
| 10 | 15 | 5 | -8.0 | `dedup_before_rerank` | 15.00 | 2.44 | 0.293 | 0.756 | 1.000 | 1.000 | 1.000 | 1.000 | 157.18 |

#### Paired Dedup Order Means

| Order | Mean R@5 | Mean MultiCov@5 | Mean UnansRej | Mean RetP@5 | Mean ms |
|---|---:|---:|---:|---:|---:|
| `rerank_before_dedup` | 0.989 | 0.952 | 1.000 | 0.744 | 157.72 |
| `dedup_before_rerank` | 0.989 | 0.952 | 1.000 | 0.744 | 159.32 |

#### Marginal Factor Averages

| Factor | Value | Configs | Mean Cand | Mean R@5 | Mean MultiCov@5 | Mean UnansRej | Mean RetP@5 | Mean Chunks | Mean ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `candidate_k` | `10` | 18 | 10.00 | 0.989 | 0.952 | 1.000 | 0.761 | 2.41 | 115.19 |
| `candidate_k` | `15` | 18 | 15.00 | 0.989 | 0.952 | 1.000 | 0.737 | 2.48 | 156.51 |
| `candidate_k` | `20` | 18 | 20.00 | 0.989 | 0.952 | 1.000 | 0.734 | 2.50 | 203.85 |
| `rerank_k` | `5` | 18 | 15.00 | 0.989 | 0.952 | 1.000 | 0.744 | 2.46 | 158.52 |
| `rerank_k` | `8` | 18 | 15.00 | 0.989 | 0.952 | 1.000 | 0.744 | 2.46 | 158.52 |
| `rerank_k` | `10` | 18 | 15.00 | 0.989 | 0.952 | 1.000 | 0.744 | 2.46 | 158.52 |
| `min_score` | `-10.0` | 18 | 15.00 | 1.000 | 1.000 | 1.000 | 0.565 | 3.19 | 158.52 |
| `min_score` | `-8.0` | 18 | 15.00 | 1.000 | 1.000 | 1.000 | 0.759 | 2.43 | 158.52 |
| `min_score` | `-6.0` | 18 | 15.00 | 0.967 | 0.857 | 1.000 | 0.907 | 1.78 | 158.52 |
