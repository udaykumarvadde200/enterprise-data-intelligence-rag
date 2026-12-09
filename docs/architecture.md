# Architecture and Implementation Details

> Moved here from the top-level README to keep the front page short. Content is unchanged except where noted in the repo history (checkpointer wording corrected to match the code).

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

## 5. System Workflow

1. **Startup:** FastAPI `lifespan` calls `workflow.long_term_memory.initialize()` (read-only schema verification — zero runtime DDL) and `workflow.initialize_databases()` (enforces distinct RW/RO credentials, opens bounded `app_db` and `readonly_db` pools, verifies `public.customers` and `public.orders`).
2. **Write detection:** Chat purchases matching `NAME bought|purchased|ordered PRODUCT for|worth|at AMOUNT` route directly to rule-based extraction (`app/writes/parser.py`), require explicit `"yes"` confirmation, and execute parameterized `INSERT`s inside a single transaction (`ALLOW_WRITES=false` disables writes).
3. **Query rewriting & routing:** `QueryRewriter` rewrites only when follow-up/anaphoric cues exist (`it`, `that`, `what about`, or short fragments `<= 3` words), avoiding cross-topic bleed on standalone questions. `QueryRouter` classifies `general`, `rag`, `sql`, or `hybrid`.
4. **Execution & memory recording:** The selected node executes and `record_turn` appends the turn to thread history, checkpointed per `thread_id` by `PostgresCheckpointSaver` (it falls back to an in-memory `MemorySaver` only if the PostgreSQL pool has not been initialized).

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

`EnterpriseWorkflow` compiles a `StateGraph(WorkflowState)` with nodes `route`, `general`, `sql`, `rag`, `hybrid`, `write`, and `record_turn`, backed by `PostgresCheckpointSaver` (graph state in `app_internal.langgraph_checkpoints`, keyed by `thread_id`; in-memory `MemorySaver` fallback if the pool is unavailable).

## 13. Short-Term and Long-Term Memory

- **Short-term:** Per-thread conversation turns checkpointed by `PostgresCheckpointSaver` (in-memory `MemorySaver` fallback) (`history` capped at recent turns for follow-up rewriting and general chat context).
- **Long-term (`app_internal.long_term_memories`):** User-scoped key-value memories stored in PostgreSQL (`user_id`, `memory_key`, `memory_value`, `created_at`, `updated_at`), isolated from NL-to-SQL inside `app_internal` and migrated safely from legacy `public.long_term_memories` via [002_move_long_term_memories_to_app_internal.sql](db/migrations/002_move_long_term_memories_to_app_internal.sql).

