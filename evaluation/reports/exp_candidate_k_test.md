# Experiment 1: Pre-Rerank Candidate Pool (`k=10` vs `k=20`, split=test, n=30)

- **Hypothesis:** Increasing pre-rerank pool (dense_k=20, sparse_k=20, candidate_k=20) prevents RRF truncation of relevant docs before CrossEncoder reranking.

| Config | P@1 | R@5 | Hit@5 | MRR@5 | NDCG@5 | Mean ms |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (`k=10`) | 0.867 | 0.933 | 0.933 | 0.900 | 0.909 | 337.33 |
| Improved (`k=20`) | 0.867 | 0.933 | 0.933 | 0.900 | 0.909 | 447.93 |
