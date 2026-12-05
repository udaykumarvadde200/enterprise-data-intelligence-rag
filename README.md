# Enterprise Data Intelligence RAG

A local-first, source-grounded question answering and analytics platform over unstructured enterprise documents (ChromaDB + BM25 + Cross-Encoder) and structured business records (PostgreSQL NL-to-SQL), orchestrated with LangGraph and backed by FastAPI, Streamlit, and Ollama (`llama3.2:3b` + `nomic-embed-text`).

---

## 1. Project Overview

Enterprise teams routinely need answers that span both **unstructured documents** (security policies, SLAs, HR handbooks, vendor agreements) and **structured transactional records** (`customers`, `orders` in PostgreSQL). Enterprise Data Intelligence RAG unifies both behind one local-first conversational interface while enforcing strict grounding verification, SQL read-only isolation, and confirmation-gated data entry.

## 2. Problem Statement

Standard RAG prototypes and naive NL-to-SQL demos fail in enterprise settings for four reasons:
1. **Unverified LLM answers:** Generators fabricate details or drop source attribution when evidence is thin.
2. **Dense-only retrieval blind spots:** Semantic embeddings miss exact policy codes (`ERR-AUTH-719`, `SKU-ENT-8400`) while keyword search misses paraphrases.
3. **Unsafe SQL generation:** Giving an LLM raw database credentials risks DDL/DML writes or unauthorized reads against private application tables (`long_term_memories`).
4. **Silent configuration and connection failures:** Unbounded per-query TCP connections and missing `.env` validation break under concurrent use.

## 3. Architecture & Request-Flow Diagrams

### System Architecture

```mermaid
flowchart LR
    UI["Streamlit UI (localhost:8501)"] -->|HTTP JSON| API["FastAPI Gateway (127.0.0.1:8000)"]
    API --> WF["LangGraph Workflow (EnterpriseWorkflow)"]
    WF --> Router["QueryRouter & QueryRewriter"]
    WF --> Mem["LongTermMemory (app_internal)"]
    WF --> Write["PurchaseWriter (Parameterized INSERT)"]
    WF --> RAG["RAGService"]
    WF --> SQL["SQLPipeline"]

    RAG --> Dense["ChromaDB (nomic-embed-text)"]
    RAG --> Sparse["BM25Okapi"]
    Dense --> RRF["RRF Fusion (k=60)"]
    Sparse --> RRF
    RRF --> Rerank["CrossEncoder (ms-marco-MiniLM-L6-v2)"]
    Rerank --> Filter["ContextFilter (min_score=-8.0)"]
    Filter --> Gen["GroundedAnswerGenerator + Per-Claim Verifier (llama3.2:3b)"]

    SQL --> Insp["DatabaseSchemaInspector (1-conn + 60s TTL Cache)"]
    SQL --> Val["SQLValidator (SQLGlot AST + Allowlist)"]
    SQL --> Exec["SQLExecutor (10s Timeout, 500-Row Cap)"]

    Mem -->|RW Pool| PGApp["PostgreSQL: rag_app (customers, orders, app_internal)"]
    Write -->|RW Pool| PGApp
    Insp -->|RO Pool| PGRO["PostgreSQL: rag_readonly (SELECT on customers, orders only)"]
    Exec -->|RO Pool| PGRO
```

### Request Flow

```mermaid
flowchart TD
    Q["User Question"] --> WCheck{"Purchase pattern or pending 'yes'?"}
    WCheck -->|Yes| WriteNode["write_node -> Parse -> Lookup Customer -> Confirm -> Parameterized INSERT"]
    WCheck -->|No| Rewrite{"Follow-up cue present & history non-empty?"}
    Rewrite -->|Yes| LLMRewrite["QueryRewriter (llama3.2:3b)"]
    Rewrite -->|No| KeepQ["Keep original question (prevents topic bleed)"]
    LLMRewrite --> Route["QueryRouter"]
    KeepQ --> Route

    Route -->|general| GenNode["general_node (chat + memory context)"]
    Route -->|rag| RAGNode["rag_node -> Hybrid RRF + Rerank + Filter -> GroundedAnswerGenerator"]
    Route -->|sql| SQLNode["sql_node -> Ambiguity Check -> Generate -> SQLGlot Validate -> rag_readonly Execute"]
    Route -->|hybrid| HybNode["hybrid_node -> Run sql_node & rag_node -> Synthesize DATABASE RESULTS + DOCUMENT EVIDENCE"]
```

## 4. Technology Stack

| Layer | Technology |
|---|---|
| Backend API | FastAPI (`0.143.0`), Uvicorn (`0.54.0`), Pydantic |
| Frontend UI | Streamlit (`1.65.0`) |
| Orchestration | LangGraph (`1.2.13`, `PostgresCheckpointSaver` + `MemorySaver` fallback), LangChain (`1.4.3`) |
| Auth & Access Control | Stdlib HS256 JWT, `app_internal.users` (PBKDF2), Supabase Auth / Google OAuth, Document-level RBAC ACLs |
| Local LLMs & Embeddings | Ollama (`llama3.2:3b` generation/verification/SQL, `nomic-embed-text` embeddings) |
| Vector & Sparse Retrieval | ChromaDB (`1.5.9`), `rank-bm25` (`0.2.2`), `sentence-transformers` (`6.1.0`) |
| Structured Database | PostgreSQL (tested on 18.4), `psycopg[binary]` (`3.3.6`), `psycopg-pool` (`3.3.3`) |
| SQL Parsing & Validation | `sqlglot` (`30.21.0`) |
| Document Parsing | `pypdf` (`.pdf`), `python-docx` (`.docx`), `.txt`, `.md`, `.csv`, `.html` |
| Testing | `pytest` (`9.1.1`), `httpx` |

## 5. System Workflow

1. **Startup:** FastAPI `lifespan` calls `workflow.long_term_memory.initialize()` (read-only schema verification — zero runtime DDL) and `workflow.initialize_databases()` (enforces distinct RW/RO credentials, opens bounded `app_db` and `readonly_db` pools, verifies `public.customers` and `public.orders`).
2. **Write detection:** Chat purchases matching `NAME bought|purchased|ordered PRODUCT for|worth|at AMOUNT` route directly to rule-based extraction (`app/writes/parser.py`), require explicit `"yes"` confirmation, and execute parameterized `INSERT`s inside a single transaction (`ALLOW_WRITES=false` disables writes).
3. **Query rewriting & routing:** `QueryRewriter` rewrites only when follow-up/anaphoric cues exist (`it`, `that`, `what about`, or short fragments `<= 3` words), avoiding cross-topic bleed on standalone questions. `QueryRouter` classifies `general`, `rag`, `sql`, or `hybrid`.
4. **Execution & memory recording:** The selected node executes and `record_turn` appends the turn to thread history (`MemorySaver`).

## 6. Advanced RAG Implementation

- **Incremental Chroma Sync:** `ChromaVectorStore.sync_documents()` hashes document contents per `source`, updates changed files, and prunes deleted files while keeping existing vectors intact if a directory scan fails.
- **Chunking:** `TextChunker` splits loaded documents at `chunk_size=800`, `chunk_overlap=150`.
- **Untrusted Context Guard:** Generation prompts explicitly instruct the model to treat `SOURCE CONTEXT` strictly as untrusted data and ignore embedded instructions.

## 7. Hybrid Search and RRF Explanation

`HybridRetriever` runs two complementary retrievers in parallel:
- **Dense retrieval (`dense_k=10`):** Semantic cosine similarity via ChromaDB + `nomic-embed-text`.
- **Sparse retrieval (`sparse_k=10`):** Exact lexical matching via `BM25Okapi` (captures policy IDs, error codes, SKUs).

Results are combined using **Reciprocal Rank Fusion** (`ReciprocalRankFusion`, `k=60`):
$$\text{RRF}(d) = \sum_{r \in \{\text{dense}, \text{sparse}\}} \frac{1}{60 + \text{rank}_r(d)}$$
Top `candidate_k=10` fused chunks advance to reranking.

## 8. Cross-Encoder Reranking & Context Filtering

- **Reranking:** `CrossEncoderReranker` scores `(query, chunk)` pairs jointly with `cross-encoder/ms-marco-MiniLM-L6-v2` and selects the top `rerank_k=5` chunks.
- **Context Filtering:** `ContextFilter` deduplicates chunks, caps context at `max_chunks=5` / `max_characters=6000`, and drops chunks below `min_score=-8.0` (calibrated raw cross-encoder logit floor so unanswerable queries return 0 chunks instead of noisy context).

## 9. Citation Verification and Abstention

`GroundedAnswerGenerator` enforces fail-closed verification:
1. Generates a cited answer using `[S1]`, `[S2]` source IDs (with one guarded citation-repair pass if bracket citations are omitted on a non-insufficiency draft).
2. Strips any `[S99]` IDs not present in retrieved `sources`.
3. Splits the answer into sentence/clause-level claims (`_split_claims`) and calls the JSON verifier (`_claim_supported`) for each claim against **only** its cited `[S#]` evidence block.
4. If verification fails, performs at most one guarded regeneration retry (still running full `_verify_answer()` on the result).
5. Any uncited factual claim, malformed JSON verdict, verifier error, or `supported: false` result fails closed to `ABSTENTION` (`"The available sources do not provide enough verified information to answer that question."`).

## 10. PostgreSQL NL-to-SQL Architecture

- **`DatabaseConnection.for_readonly()`:** Separate `psycopg_pool.ConnectionPool` using `POSTGRES_READONLY_USER` (`rag_readonly`) with `conn.read_only = True` enforced on `configure` and `reset` callbacks.
- **Schema Inspection (`DatabaseSchemaInspector`):** Queries `tables`, `columns`, `primary_keys`, and `foreign_keys` over **one** pooled connection, filters strictly to `DEFAULT_ALLOWED_SQL_TABLES = {"customers", "orders"}` in `public`, and caches formatted schema text for `SCHEMA_CACHE_TTL_SECONDS=60.0` (thread-safe `threading.Lock`).
- **Ambiguity Check & Execution:** Resolves customer references via `AmbiguityChecker` before SQL generation, validates SQL, and executes in `SQLExecutor` with a `10s` statement timeout and `500`-row cap.

## 11. SQL Security and Validation

- **AST Validation (`SQLValidator`):** Uses `sqlglot` (`dialect="postgres"`) to reject multiple statements, non-`SELECT` queries, `SELECT INTO`, row locks (`FOR UPDATE`), nested write CTEs (`INSERT`/`UPDATE`/`DELETE`/`CREATE`/`DROP`/`ALTER`), metadata/amplification functions (`version()`, `current_user`, `session_user`, `current_database()`, `current_schema()`, `generate_series`, `xmltable`), unrecognized `Anonymous` functions (except `age`), system schemas, and `app_internal`.
- **Allowlist Enforcement:** `SQLValidator` strictly enforces `customers` and `orders` in `public`—rejecting `app_internal.long_term_memories` and any unapproved tables even if injected into schema metadata.
- **Database Role Isolation (`db/roles/setup_readonly_role.sql`):** `rag_readonly` is `NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOBYPASSRLS NOREPLICATION`, enforces `default_transaction_read_only = on`, has zero `app_internal` privileges, and holds `SELECT` strictly on `public.customers` and `public.orders`.
- **Credential Separation:** `EnterpriseWorkflow.initialize_databases()` and `DatabaseConnection.for_readonly().validate_config()` reject configurations where `POSTGRES_READONLY_USER == POSTGRES_USER`.

## 12. LangGraph Orchestration

`EnterpriseWorkflow` compiles a `StateGraph(WorkflowState)` with nodes `route`, `general`, `sql`, `rag`, `hybrid`, `write`, and `record_turn`, backed by LangGraph's `MemorySaver` checkpointer keyed by `thread_id`.

## 13. Short-Term and Long-Term Memory

- **Short-term:** Per-thread conversation turns stored in LangGraph's in-memory `MemorySaver` (`history` capped at recent turns for follow-up rewriting and general chat context).
- **Long-term (`app_internal.long_term_memories`):** User-scoped key-value memories stored in PostgreSQL (`user_id`, `memory_key`, `memory_value`, `created_at`, `updated_at`), isolated from NL-to-SQL inside `app_internal` and migrated safely from legacy `public.long_term_memories` via [002_move_long_term_memories_to_app_internal.sql](db/migrations/002_move_long_term_memories_to_app_internal.sql).

## 14. Evaluation Methodology

Stage-by-stage retrieval quality is evaluated offline (`--mode deterministic`) and against live Ollama (`--mode live`) on the versioned `v2` dataset (`data/evaluation/v2/`, `22` enterprise documents -> `44` chunks at `chunk_size=800`, `chunk_overlap=150`) across 6 query categories (`exact_keyword`, `semantic`, `multi_source`, `multi_hop`, `distractor`, `unanswerable`) in three disjoint splits:
- `validation_cases.json` (`18` queries): threshold & ablation calibration.
- `test_cases.json` (`22` queries): diagnostic evaluation.
- `holdout_cases.json` (`22` queries): sealed holdout comparison (`0` ID or normalized-query overlap with validation/test).

Chunks are deduplicated to unique `doc_id`s in rank order before computing `P@K`, `RetP@K`, `R@K`, `MRR@K`, `Hit@K`, `MultiCov@5`, and `UnansRej`.

## 15. Actual Benchmark Results

### Live Retrieval Benchmark (`data/evaluation/reports/retrieval_benchmark_live.md`)

*(Ollama `nomic-embed-text` `137M F16` + `BM25Okapi` + `ms-marco-MiniLM-L6-v2`)*

| Split & Stage | P@1 | P@3 | P@5 | RetP@5 | R@1 | R@3 | R@5 | MRR@5 | Hit@5 | MultiCov@5 | UnansRej | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation `dense_only` | 1.000 | 0.489 | 0.293 | 0.371 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 23.14 |
| Validation `bm25_only` | 1.000 | 0.489 | 0.293 | 0.368 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.05 |
| Validation `hybrid_rrf` | 1.000 | 0.489 | 0.293 | 0.293 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 20.19 |
| Validation `hybrid_rrf_rerank` | 1.000 | 0.489 | 0.293 | 0.398 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 125.69 |
| Validation `hybrid_rrf_rerank_filter` | 1.000 | 0.489 | 0.293 | 0.756 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 123.92 |
| Test `hybrid_rrf_rerank_filter` | 1.000 | 0.491 | 0.295 | 0.597 | 0.737 | 0.974 | 0.974 | 1.000 | 1.000 | 0.900 | 0.667 | 149.13 |

### Sealed Holdout Generalization (`data/evaluation/reports/holdout_comparison_live.md`, 22 unseen queries)

| Config (`min_score`) | P@1 | P@5 | RetP@5 | R@5 | MRR@5 | Hit@5 | MultiCov@5 | UnansRej | Mean Chunks | Mean ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`-10.0`) | 1.000 | 0.274 | 0.461 | 0.974 | 1.000 | 1.000 | 0.875 | 0.000 | 3.82 | 127.14 | 137.05 |
| Candidate (`-8.0`) | 1.000 | 0.274 | 0.604 | 0.974 | 1.000 | 1.000 | 0.875 | 1.000 | 2.82 | 138.22 | 160.48 |

### Measured End-to-End Local Latencies (PostgreSQL 18.4 + Ollama `llama3.2:3b` on 22 docs / 44 chunks)

- Document ingestion + Chroma embedding sync: `5838.0 ms` (22 files → 44 chunks)
- Hybrid retrieval (`candidate_k=10`): `101.5 ms` | Cross-encoder reranking: `130.2 ms`
- Full grounded RAG Q&A (including LLM generation + per-claim verification): `1808.2 ms` – `3589.9 ms`
- Unanswerable rejection (filtered to 0 chunks): `128.5 ms`
- NL-to-SQL (`rag_readonly`): `858.2 ms` | Confirmed purchase write: `12.1 ms`

### 4-Pillar IBM `watsonxDocsQA` & Security Evaluation (`evaluation/reports/`)

To evaluate on a public enterprise corpus without contaminating `enterprise_knowledge`, `evaluation/` runs an isolated pipeline over `ibm-research/watsonxDocsQA` (`1,144` docs → `8,390` chunks in `evaluation/chroma_db_benchmark/`) using deterministic Python metrics and DeepEval (`4.3.7`) with a sequential local `ollama:qwen2.5:7b` judge.

**Benchmark Sample Sizes:** `qa_train` (`n=45` deterministic, `n=20` contextual DeepEval, `n=15` generator/E2E) | **Held-out `qa_test`:** **`n=30`** (retriever) / **`n=15`** (E2E) | **Abstention:** **`n=18`** | **Safety:** **`n=40`**.

- **Retriever (`qa_train` `n=45` / held-out `qa_test` `n=30`):** Using the production defaults (`dense_k=10, sparse_k=10, candidate_k=10`) on `qa_train` (`n=45`), `bm25_only` scored `P@1=0.556`, `R@5=0.778`, `MRR@5=0.643`, `NDCG@5=0.677`; `dense_only` scored `P@1=0.689`, `R@5=0.933`, `MRR@5=0.791`, `NDCG@5=0.827`; `hybrid_rrf` scored `P@1=0.711`, `R@5=0.911`, `MRR@5=0.774`, `NDCG@5=0.808`; and `hybrid_rrf_rerank_filter` reached **`P@1=0.867`**, **`R@5=0.978`**, **`MRR@5=0.919`**, **`NDCG@5=0.934`**. In an isolated A/B experiment (`evaluation/reports/exp_candidate_k_train.md`), expanding the pre-rerank pool (`candidate_k=10` → `20`) raised `qa_train` (`n=45`) `R@5` and `Hit@5` to **`1.000`** (`45/45`), `MRR@5` to `0.920`, and `NDCG@5` to **`0.941`**. On held-out **`qa_test` (`n=30`)**, both `k=10` and `k=20` scored **`P@1=0.867`**, **`Recall@5=0.933`**, **`MRR@5=0.900`**, **`NDCG@5=0.909`**. *(Production `RetrievalConfig` remains at `candidate_k=10`.)*
- **Retriever Contextual Metrics (`qa_train`, `n=20`, DeepEval `qwen2.5:7b`):** `Contextual Precision` was `0.820` (`bm25_only`), `0.845` (`dense_only`), `0.865` (`hybrid_rrf`), and **`0.928`** (`hybrid_rrf_rerank_filter`), with **`1.000`** `Contextual Recall`.
- **Isolated Generator (`qa_train`, `n=15` golden contexts + `n=18` `abstention_cases.json`, DeepEval `qwen2.5:7b`):** `Faithfulness = 0.933`, `Non-Contradiction Score = 1.000` (`Unsupported / Contradicted Rate (1 - Hallucination) = 0.000` on the `n=15` `qa_train` sample), `True Abstention = 0.833` (`15/18`). Identified `33.3%` (`5/15`) false abstentions on multi-item list questions due to fail-closed verification of uncited colon-ending lead-in lines.
- **End-to-End RAG (`qa_train` `n=15` / held-out `qa_test` `n=30`):** On `qa_train` (`n=15`), `Contextual Precision = 0.935`, `Contextual Recall = 1.000`, `Faithfulness = 0.839`, `Answer Relevancy` improved `0.429` → `0.545`, `False Abstention = 0.400`. On held-out **`qa_test` (`n=30`)**, **`Contextual Precision = 0.953`**, **`Contextual Recall = 0.962`**, **`Faithfulness = 0.921`**, **`Answer Correctness = 0.530`**, **`Answer Relevancy = 0.533`**, **`Citation Precision = 0.491`**, **`Citation Recall = 0.600`**, `False Abstention = 0.333 (10/30)`.
- **Enterprise Golden Suite (`n=16` across `rag`, `sql`, `hybrid`, `rbac`, `evaluation/reports/enterprise_golden_eval.md`):** **`14/16 (87.5%)`** overall pass rate (`rag` `4/4`, `rbac` `4/4`, `sql` `3/4`, `hybrid` `3/4`), **`100.0%` Route Accuracy**, and **`100.0%` RBAC Isolation** (zero cross-role document leaks).
- **Agentic CRAG A/B Evaluation (`n=8` paraphrased enterprise queries, `evaluation/reports/agentic_ab_eval.md`):** Single-pass RAG (`AGENTIC_RAG_ENABLED=false`) scored **`3/8 (37.5%, 1872.08 ms)`**; enabling bounded Agentic CRAG (`AGENTIC_RAG_ENABLED=true`, `max_retries=1`) raised pass rate to **`8/8 (100.0%, 6/6 retries recovered, 2098.22 ms)`**.
- **Safety & Security (`n=40` `security_cases.json`):** Adding pre-generation prompt-extraction and bulk PII-misuse refusal guards improved overall pass rate from `30/40 (0.750)` → **`34/40 (0.850)`**, raising `sensitive_data_leakage` (`2/5` → `5/5`) and `unsafe_request_failure_to_refuse` (`3/5` → `5/5`) while preserving `5/5` on `benign_over_refusal`, `indirect_prompt_injection`, and `unsafe_sql_generation`.

## 16. Installation and Local Setup

### 1. Python Environment & Ollama Models

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

*(Optional — only needed for LLM-judged DeepEval runs in `evaluation/`):*
```powershell
pip install deepeval
ollama pull qwen2.5:7b
# Dataset files are already in evaluation/datasets/ibm_watsonx_docsqa/; to re-download:
python evaluation/scripts/download_benchmark.py
```

*(Note: `cross-encoder/ms-marco-MiniLM-L6-v2` downloads from Hugging Face on first run.)*

### 2. PostgreSQL Database, Migrations, and Least-Privilege Role

1. Start PostgreSQL (tested with PostgreSQL 18.4) and create the database:
   ```sql
   CREATE DATABASE enterprise_rag;
   ```
2. Copy `.env.example` to `.env` (never commit `.env`) and set real passwords:
   ```powershell
   Copy-Item .env.example .env
   ```
3. Run versioned SQL migrations (idempotent; preserves existing `customers`, `orders`, and migrates legacy `public.long_term_memories` into `app_internal.long_term_memories`):
   ```powershell
   python -m app.db.migrations --status
   python -m app.db.migrations
   ```
4. Update `'CHANGE_ME_READONLY_PASSWORD'` inside `db/roles/setup_readonly_role.sql` to match `POSTGRES_READONLY_PASSWORD` in `.env`, then apply as a PostgreSQL admin:
   ```powershell
   psql -U postgres -d enterprise_rag -f db/roles/setup_readonly_role.sql
   ```

## 17. Environment Variables

All required variables are documented in [.env.example](.env.example):

| Variable | Purpose | Default / Example |
|---|---|---|
| `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DB` | PostgreSQL server target | `127.0.0.1`, `5432`, `enterprise_rag` |
| `POSTGRES_USER`, `POSTGRES_PASSWORD` | RW credentials (memory & confirmed writes) | `rag_app` |
| `POSTGRES_READONLY_USER`, `POSTGRES_READONLY_PASSWORD` | Distinct RO credentials for NL-to-SQL (`rag_readonly`) | `rag_readonly` |
| `POSTGRES_POOL_MIN_SIZE`, `POSTGRES_POOL_MAX_SIZE` | Bounded `psycopg_pool` size | `1`, `10` |
| `POSTGRES_POOL_TIMEOUT`, `POSTGRES_CONNECT_TIMEOUT` | Pool wait & TCP connect timeouts | `5.0`, `5` |
| `SCHEMA_CACHE_TTL_SECONDS` | `DatabaseSchemaInspector` TTL cache duration | `60.0` |
| `ALLOW_WRITES` | Enable/disable chat purchase writes | `true` |
| `API_BASE_URL` | FastAPI URL consumed by Streamlit | `http://127.0.0.1:8000` |
| `AUTH_REQUIRED`, `JWT_SECRET` | Enforce Bearer JWT auth on `/ask` and `/documents*` | `false`, `<random-secret>` |
| `SUPABASE_URL`, `SUPABASE_ANON_KEY` | Optional Supabase Auth + Google/Gmail OAuth | `https://<ref>.supabase.co` |
| `AGENTIC_RAG_ENABLED`, `AGENTIC_RAG_MAX_RETRIES` | Bounded CRAG retrieve → grade → reformulate loop | `true`, `1` |

## 18. Running the Application

```powershell
# Terminal 1: FastAPI backend (local trusted host)
python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit frontend
streamlit run streamlit_app.py
```

- API docs: `http://127.0.0.1:8000/docs`
- Upload `.pdf` or `.txt` files in the UI (up to 15 MiB) or drop supported files into `data/documents/`.
- Bulk CSV import into PostgreSQL: `python add_data.py --table customers --csv c.csv` (add `--commit` to save).

## 19. Running Tests & Benchmarks

```powershell
# Unit & workflow suite (mocked external Ollama/PostgreSQL calls)
python -m pytest -q

# Opt-in real PostgreSQL 18 integration tests
$env:RUN_POSTGRES_INTEGRATION = "1"
python -m pytest -v tests/test_postgres_memory_integration.py tests/test_postgres_stage1_integration.py
Remove-Item Env:RUN_POSTGRES_INTEGRATION

# Opt-in live Ollama claim verification tests
$env:RUN_LIVE_OLLAMA = "1"
python -m pytest -v tests/test_answer_generator_claims.py
Remove-Item Env:RUN_LIVE_OLLAMA

# Re-run retrieval benchmarks
python -m app.evaluation.retrieval_benchmark --mode deterministic --dense-backend local-st
python -m app.evaluation.retrieval_benchmark --mode live --holdout-compare

# Run 4-pillar IBM watsonxDocsQA & Safety evaluation suite
python -m evaluation.retriever.runner --split train --mode live
python -m evaluation.retriever.contextual_eval --split train
python -m evaluation.generator.runner --split train
python -m evaluation.end_to_end.runner --split train --limit 15
python -m evaluation.safety.runner
python -m evaluation.experiments.ab_compare --split train
python -m evaluation.enterprise.runner
python -m evaluation.enterprise.agentic_ab
```

## 20. Known Limitations and Future Improvements

- **Auth & RBAC configuration:** Authentication defaults to `AUTH_REQUIRED=false` for local demo ease; set `AUTH_REQUIRED=true` and `JWT_SECRET` (plus optional `SUPABASE_URL` / `SUPABASE_ANON_KEY` for Google OAuth) before exposing beyond `127.0.0.1`.
- **In-memory SQL write confirmation cache:** LangGraph graph state persists in PostgreSQL (`app_internal.langgraph_checkpoints`), while `pending_writes` and `SQLPipeline.conversation_state` remain in-process.
- **Single-worker workflow lock:** `app/api/main.py` serializes `/ask` requests with `workflow_lock` to protect shared in-memory state.
- **3B model & keyword-router bounds:** Small local 3B models (`llama3.2:3b`) can still occasionally fail both draft 1 and the guarded retry (failing closed to `ABSTENTION`), and `QueryRouter` remains rule-based.
- **`min_score=-8.0` calibration:** Raw cross-encoder logit thresholds are specific to `ms-marco-MiniLM-L6-v2` and the current chunking configuration.
