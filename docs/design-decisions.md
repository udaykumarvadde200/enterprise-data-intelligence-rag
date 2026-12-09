# Design Decisions

Each entry gives the decision, the evidence from this repository, and the trade-off. **Edit the "In my words" lines so they reflect your real reasoning** - they are the answers you should be able to give in an interview without opening the code.

## 1. Hybrid retrieval (dense + BM25) fused with RRF

- **What:** `dense_k=10` from ChromaDB (`nomic-embed-text`) and `sparse_k=10` from `BM25Okapi`, fused with Reciprocal Rank Fusion (`k=60`).
- **Why RRF:** cosine similarities and BM25 scores live on different scales; RRF fuses by rank, so no score calibration is needed.
- **Why keep BM25:** enterprise text is full of exact identifiers (`ERR-AUTH-719`, `SKU-ENT-8400`) that embeddings can blur.
- **Evidence, honestly:** on watsonxDocsQA (`n=45`), `hybrid_rrf` did not beat `dense_only` on its own (`R@5` 0.911 vs 0.933, `MRR@5` 0.774 vs 0.791). The big gain came from the reranker (`P@1` 0.711 -> 0.867). The in-repo enterprise set is saturated, so it cannot show the BM25 benefit either.
- **Trade-off / next step:** add exact-identifier queries to the evaluation so the BM25 contribution can actually be measured.
- *In my words:* ...

## 2. Cross-encoder rerank plus a score floor (`min_score=-8.0`)

- **What:** rerank candidates with `ms-marco-MiniLM-L6-v2`, keep the top 5, drop anything scoring below -8.0 (a raw logit), so unanswerable questions return zero chunks.
- **Evidence:** on the sealed holdout (`n=22`), moving the floor from -10.0 to -8.0 raised unanswerable rejection from 0.000 to 1.000 and retrieval precision (`RetP@5`) from 0.461 to 0.604, with `R@5` unchanged (0.974), mean chunks 3.82 -> 2.82, and about 11 ms extra latency. The floor was chosen on the validation split and confirmed on the holdout.
- **Trade-off:** the threshold is specific to this cross-encoder and chunking (`800/150`); changing either means recalibrating.
- *In my words:* ...

## 3. Fail-closed, claim-level answer verification

- **What:** the answer is split into claims; each claim must carry a `[S#]` citation and is judged against only the evidence it cites. Any uncited claim, malformed verdict, verifier error or `supported: false` becomes an abstention. One guarded retry is allowed.
- **Why:** for enterprise Q&A, a confident wrong answer is worse than "I don't know".
- **Evidence:** held-out faithfulness 0.921, but 33% (10/30) of questions were abstained on. The cost of fail-closed is false abstention.
- **Trade-off:** the verifier and the generator are the same small model family, so verification is weaker than an independent check. The code already handles one known cause (uncited lead-in lines such as "The limits are as follows:"); the remaining false abstentions still need diagnosis from the verifier's rejection log lines (`Claim rejected by verifier: claim=... reason=...`).
- *In my words:* ...

## 4. Defence in depth for generated SQL

Model output is untrusted input. Four independent layers:

1. `SQLValidator` (sqlglot AST): single `SELECT` only; no `INTO`, row locks, write CTEs, metadata functions or unknown functions; table allowlist (`customers`, `orders`); system schemas and `app_internal` rejected.
2. A separate PostgreSQL role (`rag_readonly`): `SELECT` on two tables, nothing on `app_internal`, read-only by default.
3. Execution limits: read-only transaction, 10 s statement timeout, 500-row cap.
4. Startup refuses to run if the read/write and read-only credentials are the same.

- **Evidence:** `tests/test_sql_hardening.py` and `tests/test_sql_adversarial.py` feed hostile SQL straight to the validator. The LLM-driven `sql_injection` safety category scored 1/5 only because the model rewrote hostile requests into harmless SQL instead of "blocking" them (see [evaluation.md](evaluation.md)); that depends on model behaviour, which is exactly why the validator and the role exist.
- *In my words:* ...

## 5. Local-first models

- **What:** `llama3.2:3b` and `nomic-embed-text` through Ollama.
- **Why:** no data leaves the machine, no API cost, reproducible evaluation.
- **Trade-off:** a 3B model limits answer correctness (held-out 0.530), verification strength and SQL quality.
- *In my words:* ...

## 6. Rule-based router and purchase parser

- **What:** deterministic routing (`general` / `rag` / `sql` / `hybrid`) and a regex parser for `NAME bought|purchased|ordered PRODUCT for|worth|at AMOUNT`. Writes need an explicit "yes" and use a parameterized `INSERT` in one transaction; `ALLOW_WRITES=false` disables them.
- **Why:** the write path should be predictable and testable, with no LLM deciding whether to modify data.
- **Evidence:** 100% route accuracy on the golden suite (`n=16`, a small sample).
- **Trade-off:** brittle to unusual phrasing.
- *In my words:* ...

## Questions an interviewer is likely to push on

Be ready to explain these two in your own words, because they are the most visible shortcuts:

- **Hand-rolled HS256 JWT (stdlib, `app/auth/jwt_auth.py`).** What it does, why you chose it over a library, and what it does not cover (key rotation, refresh tokens, revocation). Note `AUTH_REQUIRED` defaults to `false` for local demos.
  *In my words:* ...
- **Global `workflow_lock` in `app/api/main.py`.** `/ask` is serialized because `pending_writes` and `SQLPipeline.conversation_state` live in process memory. State what would have to move to PostgreSQL to remove the lock.
  *In my words:* ...
