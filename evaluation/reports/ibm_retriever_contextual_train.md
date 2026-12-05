# IBM watsonxDocsQA Retriever Contextual Metrics (split=train)

- **Generated (UTC):** `2026-12-04T15:07:07.056628+00:00`
- **Sample size:** `n=20`
- **Judge model:** `ollama:qwen2.5:7b` (`threshold=0.5`)

| Stage | Contextual Precision | Contextual Recall | Valid (P / R) | Judge Errors |
|---|---:|---:|---:|---:|
| `dense_only` | 0.845 | 1.000 | 20 / 20 | 0 |
| `bm25_only` | 0.820 | 0.900 | 20 / 20 | 0 |
| `hybrid_rrf` | 0.865 | 0.950 | 20 / 20 | 0 |
| `hybrid_rrf_rerank_filter` | 0.928 | 1.000 | 20 / 20 | 0 |
