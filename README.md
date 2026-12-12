# Enterprise Data Intelligence RAG

**Ask questions across company documents and a sales database in one chat. Every answer cites its sources, and the system says "I don't have enough verified information" instead of guessing. It runs fully on your own machine.**

Built with LangGraph, FastAPI, Streamlit, ChromaDB, PostgreSQL and Ollama (`llama3.2:3b` + `nomic-embed-text`).

<!--
DEMO: record a 1-2 minute screen capture (document question with citations,
a database question, an unanswerable question being refused), save it as
docs/demo.gif, then uncomment the next line.
![Demo](docs/demo.gif)
-->

## What it does

| You ask | The system |
|---|---|
| *"Who must approve vendor purchases between INR 5,00,001 and INR 25,00,000?"* | searches the policy documents, answers with `[S1]`-style citations |
| *"Show the top 3 customers by total spending along with their city and number of orders"* | writes a SQL query, validates it, runs it on a read-only database role |
| *"What is the PostgreSQL RPO and how many customers are in the database?"* | does both and merges the answers (document evidence + database results) |
| *"<customer> bought a laptop for 55000"* | asks for an explicit "yes", then does a parameterized `INSERT` |
| a question the documents cannot answer | refuses with: *"The available sources do not provide enough verified information to answer that question."* |

(The first three questions come from the project's own golden test suite.)

## Why local-first

Enterprise documents and customer records are exactly the data teams do not want to send to a third-party API. Running the models locally through Ollama means no data leaves the machine, no per-query cost, and fully reproducible evaluations. The trade-off is a small 3B model, which is the main source of the weaknesses listed under [Known limitations](#known-limitations).

## Results at a glance

| What was measured | Result |
|---|---|
| Retrieval on a public enterprise benchmark (IBM watsonxDocsQA, `n=45`) | `P@1` **0.689** (dense only) -> **0.867** (hybrid + rerank + filter); `R@5` 0.933 -> 0.978 |
| Same, on held-out questions (`n=30`) | `P@1` 0.867, `R@5` 0.933 |
| End-to-end on held-out questions (`n=30`) | faithfulness **0.921**, contextual precision 0.953 - but answer correctness **0.530**, citation precision **0.491** |
| False abstention (refusing an answerable question) | **33%** (10/30) - the main known weakness |
| Enterprise golden suite (`n=16`: docs, SQL, hybrid, RBAC) | 14/16 pass, 100% route accuracy, 0 cross-role document leaks |
| Safety suite (`n=40`) | 34/40 pass (see the SQL-injection note in [docs/evaluation.md](docs/evaluation.md)) |
| Unit tests | 589 tests passing (13 optional integration tests are skipped without Postgres or Ollama) |

Several suites are small; [docs/evaluation.md](docs/evaluation.md) gives full tables and 95% confidence intervals.

## How it works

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

### Request flow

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

- **Retrieval:** dense (ChromaDB) + keyword (BM25) search, fused with Reciprocal Rank Fusion, reranked by a cross-encoder, then filtered by a calibrated score floor so unanswerable questions return no context.
- **Answering:** every sentence must carry a source ID, and each claim is checked against only the source it cites. Anything unverifiable fails closed to an abstention.
- **SQL safety:** generated SQL is parsed (sqlglot), restricted to an allowlist of two tables, and executed through a separate read-only PostgreSQL role with a 10 s timeout and a 500-row cap.
- **Access control:** document-level RBAC and optional JWT auth.

Details: [docs/architecture.md](docs/architecture.md) | design rationale: [docs/design-decisions.md](docs/design-decisions.md) | metrics: [docs/evaluation.md](docs/evaluation.md)

## Quick start

Requires Python, PostgreSQL and [Ollama](https://ollama.com).

**1. Python environment and models**

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

**2. Database**

```bash
# create the database (as a PostgreSQL admin)
psql -U postgres -c "CREATE DATABASE enterprise_rag;"

cp .env.example .env               # Windows PowerShell: Copy-Item .env.example .env
# edit .env and set real passwords (never commit .env)

python -m app.db.migrations        # add --status to preview
# set the read-only role password in db/roles/setup_readonly_role.sql to match
# POSTGRES_READONLY_PASSWORD in .env, then:
psql -U postgres -d enterprise_rag -f db/roles/setup_readonly_role.sql
```

**3. Run**

```bash
# terminal 1: API
python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
# terminal 2: UI
streamlit run streamlit_app.py
```

API docs at `http://127.0.0.1:8000/docs`. Upload `.pdf`/`.txt` files in the UI, or drop supported files into `data/documents/`. Bulk-load CSV rows with `python add_data.py --table customers --csv c.csv` (add `--commit` to save).

## Tests and benchmarks

```bash
python -m pytest -q                                   # mocked unit/workflow suite

# opt-in integration tests (need real PostgreSQL / Ollama)
RUN_POSTGRES_INTEGRATION=1 python -m pytest -v tests/test_postgres_memory_integration.py tests/test_postgres_stage1_integration.py
RUN_LIVE_OLLAMA=1 python -m pytest -v tests/test_answer_generator_claims.py
# (PowerShell: $env:RUN_POSTGRES_INTEGRATION = "1" before the command, Remove-Item Env:RUN_POSTGRES_INTEGRATION after)

# retrieval benchmark
python -m app.evaluation.retrieval_benchmark --mode deterministic --dense-backend local-st
python -m app.evaluation.retrieval_benchmark --mode live --holdout-compare
```

The full 4-pillar IBM watsonxDocsQA and safety evaluation commands are in [docs/evaluation.md](docs/evaluation.md).

## Observability (optional)

LangSmith tracing is **off by default** (`LANGSMITH_TRACING=false`), so no external calls are made during normal local or offline runs. To enable tracing, set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, and `LANGSMITH_PROJECT` in `.env` (see `.env.example`). When enabled, prompts, retrieved text, and answers are sent to LangSmith's cloud. Local PII, latency, and safety metrics are also available at `GET /observability/metrics` and in the Streamlit **Observability Dashboard** view.

## Known limitations

- **False abstentions (33% on held-out questions).** The fail-closed verifier, running on a 3B model, sometimes rejects correct answers. Fixing this and re-measuring is the top priority.
- **Small models.** `llama3.2:3b` generates, verifies and writes SQL; self-verification by the same model family is a weak check.
- **Rule-based router and purchase parser.** Deterministic and testable, but brittle to unusual phrasing.
- **Auth is off by default** (`AUTH_REQUIRED=false`) for local demos. Set `AUTH_REQUIRED=true` and a real `JWT_SECRET` before exposing the API beyond `127.0.0.1`.
- **Single-worker.** `/ask` requests are serialized by a lock because pending write confirmations and SQL conversation state live in process memory.
- **Calibration is model-specific.** `min_score=-8.0` is tuned to `ms-marco-MiniLM-L6-v2` and the current chunking.
- **Small evaluation sets.** See the confidence intervals in [docs/evaluation.md](docs/evaluation.md).

## License

MIT - see [LICENSE](LICENSE).
