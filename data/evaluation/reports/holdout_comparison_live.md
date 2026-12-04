# Sealed Holdout Generalization Report (live)

- **Generated (UTC):** `2026-12-04T03:10:24.861452+00:00`
- **Dataset version:** `2.0.0` (22 docs -> 44 chunks, 22 holdout queries)
- **Hashes:** corpus `14e506ba36da...`, holdout `8dce28a135e7...`, validation `c5266892b549...`, diagnostic_test `0edf08c1159c...`
- **Independence:** val ID overlap=0, val norm-query overlap=0, test ID overlap=0, test norm-query overlap=0, max token Jaccard vs val=`0.3000`
- **Backends:** dense=`ollama:nomic-embed-text`, sparse=`BM25Okapi`, reranker=`cross-encoder/ms-marco-MiniLM-L6-v2`, multi_query=`disabled (max_alternatives=0)`
- **Configuration A (Baseline):** `min_score=-10.0` | **Configuration B (Candidate):** `min_score=-8.0` (all other fields identical: `dense_k=10`, `sparse_k=10`, `candidate_k=10`, `rerank_k=5`, `max_chunks=5`, `dedup_before_rerank=False`)
- **Ollama Runtime:** server=`0.40.10`, embed=`nomic-embed-text:latest` (137M, F16, digest `0a109f422b47`)

## Overall Holdout Comparison

| Config | `min_score` | P@1 | P@3 | P@5 | RetP@5 | R@1 | R@3 | R@5 | MRR@5 | Hit@5 | MultiCov@5 | UnansRej | Mean Chunks | Mean ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Config A (Baseline) | `-10.0` | 1.000 | 0.456 | 0.274 | 0.461 | 0.789 | 0.974 | 0.974 | 1.000 | 1.000 | 0.875 | 0.000 | 3.82 | 127.14 | 137.05 |
| Config B (Candidate) | `-8.0` | 1.000 | 0.456 | 0.274 | 0.604 | 0.789 | 0.974 | 0.974 | 1.000 | 1.000 | 0.875 | 1.000 | 2.82 | 138.22 | 160.48 |

## Category Breakdown (Baseline A vs Candidate B)

| Category | N | R@5 (A / B) | MRR@5 (A / B) | RetP@5 (A / B) | MultiCov@5 (A / B) | UnansRej (A / B) | Chunks (A / B) |
|---|---:|---|---|---|---|---|---|
| `distractor` | 4 | 1.000 / 1.000 | 1.000 / 1.000 | 0.417 / 0.688 | 1.000 / 1.000 | n/a / n/a | 4.25 / 2.75 |
| `exact_keyword` | 4 | 1.000 / 1.000 | 1.000 / 1.000 | 0.467 / 0.583 | n/a / n/a | n/a / n/a | 4.00 / 3.00 |
| `multi_hop` | 3 | 0.833 / 0.833 | 1.000 / 1.000 | 0.439 / 0.500 | 0.667 / 0.667 | n/a / n/a | 4.67 / 4.00 |
| `multi_source` | 4 | 1.000 / 1.000 | 1.000 / 1.000 | 0.425 / 0.550 | 1.000 / 1.000 | n/a / n/a | 5.00 / 4.50 |
| `semantic` | 4 | 1.000 / 1.000 | 1.000 / 1.000 | 0.550 / 0.675 | n/a / n/a | n/a / n/a | 3.00 / 2.25 |
| `unanswerable` | 3 | n/a / n/a | n/a / n/a | n/a / n/a | n/a / n/a | 0.000 / 1.000 | 1.67 / 0.00 |

## Per-Query Differences (`status != unchanged`)

| Query ID | Category | Status | Chunks A->B | RetP@5 Delta | R@5 Delta | UnansRej Delta | Dropped Docs |
|---|---|---|---:|---:|---:|---:|---|
| `hold_exact_02` | `exact_keyword` | `improved` | 4->3 | 0.167 | 0.000 | n/a | fin_refund_policy |
| `hold_exact_03` | `exact_keyword` | `improved` | 5->2 | 0.300 | 0.000 | n/a | hr_leave_policy, legal_retention_schedule, fin_procurement_approval |
| `hold_sem_02` | `semantic` | `improved` | 2->1 | 0.500 | 0.000 | n/a | eng_api_rate_limits |
| `hold_sem_03` | `semantic` | `chunks_trimmed_same_doc_metrics` | 2->1 | 0.000 | 0.000 | n/a | (same unique docs) |
| `hold_sem_04` | `semantic` | `chunks_trimmed_same_doc_metrics` | 3->2 | 0.000 | 0.000 | n/a | (same unique docs) |
| `hold_multi_04` | `multi_source` | `improved` | 5->3 | 0.500 | 0.000 | n/a | support_escalation_tiers, hr_expense_reimbursement |
| `hold_hop_01` | `multi_hop` | `improved` | 5->4 | 0.083 | 0.000 | n/a | sec_access_control |
| `hold_hop_03` | `multi_hop` | `improved` | 5->4 | 0.100 | 0.000 | n/a | legal_vendor_dpa |
| `hold_dist_01` | `distractor` | `improved` | 5->3 | 0.333 | 0.000 | n/a | sec_data_classification |
| `hold_dist_02` | `distractor` | `improved` | 2->1 | 0.500 | 0.000 | n/a | hr_remote_work |
| `hold_dist_04` | `distractor` | `improved` | 5->2 | 0.250 | 0.000 | n/a | legal_retention_schedule, sec_access_control |
| `hold_unans_01` | `unanswerable` | `improved` | 1->0 | 0.000 | 0.000 | 1.000 | hr_remote_work |
| `hold_unans_02` | `unanswerable` | `improved` | 3->0 | 0.000 | 0.000 | 1.000 | hr_expense_reimbursement, ops_platform_sla |
| `hold_unans_03` | `unanswerable` | `improved` | 1->0 | 0.000 | 0.000 | 1.000 | prod_enterprise_skus |
