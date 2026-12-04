# Enterprise Data Intelligence RAG

Local, source-grounded question answering over enterprise documents and a
PostgreSQL database. Everything runs locally with Ollama; no paid APIs.

## What it does

- **Document questions (RAG):** hybrid retrieval, cited answers (`[S1]`,
  `[S2]`), and claim-by-claim grounding verification. If the evidence does not
  support an answer, the system abstains.
- **Database questions:** natural language -> schema-checked, read-only SQL
  over PostgreSQL, with a clarification step when a customer name is ambiguous.
- **Routing:** a keyword-based router chooses `general`, `rag`, `sql` or
  `hybrid`. Follow-up questions are rewritten using recent conversation.
- **Data entry by chat:** a sentence such as `Uday bought iPhone for 80k` is
  parsed by code (not by the model), shown back for confirmation, and saved
  as an order only after the user replies `yes`. Unknown customers can be
  created in the same step; ambiguous names trigger a "which one?" question.
- **Memory:** per-thread conversation state (LangGraph, held in memory) and
  per-user long-term memory stored in PostgreSQL.

## Architecture (text flow)

```
Question
  -> query rewriting (follow-ups)  -> router (general | rag | sql | hybrid)

RAG:  Chroma dense (k=10) + BM25 (k=10) -> RRF (k=60)
      -> cross-encoder rerank (top 5) -> context filter
         (dedup, max 5 chunks / 6000 chars, rerank-score floor -8.0)
      -> cited answer (Ollama llama3.2:3b)
      -> per-claim grounding verification -> answer or abstention

SQL:  schema-aware generation -> syntax check -> schema check
      -> read-only check -> read-only transaction (10 s timeout, 500 rows)

Write: "NAME bought PRODUCT for AMOUNT" -> rule-based parser -> customer lookup
      -> confirmation message -> "yes" -> fixed, parameterized INSERTs
      (orders, and customers when a new one is confirmed)
```

## Requirements

- Python 3.11, PostgreSQL, and [Ollama](https://ollama.com)
- Ollama models: `llama3.2:3b` (generation, verification) and
  `nomic-embed-text` (embeddings)
- The reranker (`cross-encoder/ms-marco-MiniLM-L6-v2`) is downloaded from
  Hugging Face on first run
- Developed and tested on Windows with PowerShell

## Setup

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

Create a `.env` file (never commit it) with the PostgreSQL settings read by
`app/db/connection.py`: `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DB`, plus
the user and password variables that file reads.

## Run

```
python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
streamlit run streamlit_app.py
```

- API docs: http://127.0.0.1:8000/docs
- Upload documents in the UI or with `POST /documents/upload`. Files are saved
  to `data/documents`, and the index is rebuilt on the next document question.
- Ask questions with `POST /ask` (`question`, `thread_id`, `user_id`).
- Add rows in bulk from a CSV with `python add_data.py` (preview first,
  `--commit` to insert).
- Chat data entry is on by default. Set `ALLOW_WRITES=false` in `.env` to
  turn it off.

## Tests

```
python -m pytest -q
```

Some tests are skipped unless you opt in:
`RUN_LIVE_OLLAMA=1` (needs Ollama) and `RUN_POSTGRES_INTEGRATION=1` (needs
PostgreSQL).

## Retrieval Evaluation

Stage-by-stage retrieval quality is evaluated offline and against live Ollama
using versioned datasets and `RetrievalConfig` defaults (`dense_k=10`,
`sparse_k=10`, `fusion_k=60`, `candidate_k=10`, `rerank_k=5`, `max_chunks=5`,
`max_characters=6000`, `min_score=-8.0`, `multi_query_alternatives=0`,
`dedup_before_rerank=False`).

### Dataset Structure (`data/evaluation/v2/`, version `2.0.0`)

- `corpus.json`: 22 multi-section enterprise documents (44 chunks at
  `chunk_size=800`, `chunk_overlap=150`). Backward-compatible v1 fixtures
  (`synthetic_policy_corpus.json`, `retrieval_cases.json`) remain intact for
  existing tests.
- Disjoint query splits spanning six categories (`exact_keyword`, `semantic`,
  `multi_source`, `multi_hop`, `distractor`, `unanswerable`):
  - `validation_cases.json` (18 queries): parameter selection and ablations.
  - `test_cases.json` (22 queries): preserved diagnostic split (excluded from
    further parameter tuning after initial inspection).
  - `holdout_cases.json` (22 queries): sealed final holdout with zero ID or
    exact/normalized query overlap against validation and diagnostic test.

### Deterministic vs. Live Benchmarking

- `--mode deterministic`: uses cached offline `sentence-transformers/all-MiniLM-L6-v2`
  (or `--dense-backend hash`), `cross-encoder/ms-marco-MiniLM-L6-v2`, and
  controlled `deterministic_paraphrases` (`retrieval_benchmark_deterministic.{json,md}`).
- `--mode live`: uses local Ollama `nomic-embed-text` (`137M`, `F16`) for dense
  retrieval and `llama3.2:3b` (`3.2B`, `Q4_K_M`, `max_alternatives=2`) for
  multi-query expansion (`retrieval_benchmark_live.{json,md}`), kept strictly
  separate from deterministic paraphrase metrics.

### Metrics and Explicit Denominators

Retrieved chunks are deduplicated to unique source `doc_id`s in
first-appearance rank order before scoring so multiple chunks from the same
document do not inflate top-K precision or recall:

- `precision_at_k` / `P@K`: fixed cutoff `k` denominator, averaged over
  `N_answerable` (`|relevant_ids| > 0`).
- `returned_precision_at_k` / `RetP@K`: `min(k, len(unique_retrieved_docs))`
  denominator (or `0.0` if empty), averaged over `N_answerable`.
- `recall_at_k` / `R@K`: `|relevant_ids|` denominator, averaged over
  `N_answerable`.
- `mrr_at_k` and `hit_at_k`: averaged over `N_answerable`.
- `multi_source_coverage_at_k` (`MultiCov@K`): fraction of multi-source
  queries (`|relevant_ids| >= 2`) where all relevant documents appear in top `k`.
- `unanswerable_rejection_rate` (`UnansRej`): fraction of unanswerable queries
  (`|relevant_ids| == 0`) returning `0` chunks after `ContextFilter`.

### Calibrated `min_score=-8.0`, Trade-Offs, and Holdout Evidence

- **Validation selection (18 queries, 54-config factorial grid):**
  Tightening `min_score` from `-10.0` to `-8.0` preserved `R@5=1.000`,
  `MultiCov@5=1.000`, and `UnansRej=1.000` while raising live `RetP@5` from
  `0.557` to `0.756` (mean chunks `3.22 -> 2.44`). Tightening further to
  `-6.0` improved `RetP@5` (`0.893`) but dropped `R@5` to `0.967` and
  `MultiCov@5` to `0.857`.
- **Other defaults preserved:** Increasing `candidate_k` beyond `10` (with
  `dense_k=10, sparse_k=10`) saturated around `15.72` union candidates and added
  cross-encoder latency (`165.78 -> 213.31 ms` live mean) without validation
  recall gains; `rerank_k` (`5, 8, 10`) and `dedup_before_rerank` produced
  identical validation quality under `max_chunks=5`; live `llama3.2:3b`
  multi-query preserved `exact_keyword` precision (`P@1=1.000`, `MRR@5=1.000`)
  but added `508–603 ms` generation overhead, so `multi_query_alternatives=0`
  remains the default.
- **Sealed holdout generalization (`holdout_comparison_live.{json,md}`,
  22 unseen queries, live `nomic-embed-text`, multi-query disabled):**
  Changing only `min_score` from `-10.0` (Baseline) to `-8.0` (Candidate):
  - `UnansRej`: `0.000` (`0/3`) -> `1.000` (`3/3`)
  - `RetP@5`: `0.461` -> `0.604` (mean chunks `3.82 -> 2.82`)
  - `R@1/3/5`: `0.789 / 0.974 / 0.974` -> unchanged (`0` regressions across
    all 22 queries; `12` improved, `2` trimmed extra chunks, `8` unchanged)
  - `MRR@5`: `1.000`, `Hit@5`: `1.000`, `MultiCov@5`: `0.875` (`hold_hop_01`
    did not place its second source in top-5 candidates under either threshold)

### Model and Corpus Dependence

`min_score=-8.0` applies specifically to raw (uncalibrated) logit scores
emitted by `cross-encoder/ms-marco-MiniLM-L6-v2` with the current chunking and
retrieval configuration (`chunk_size=800`, `dense_k=10`, `sparse_k=10`). Changing
the cross-encoder model, chunking settings, or document domain requires
re-running the validation sweep and re-calibrating `min_score`.

### Reproduce Benchmarks

Saved reports live in `data/evaluation/reports/`:

```
python -m app.evaluation.retrieval_benchmark --mode deterministic --dense-backend local-st
python -m app.evaluation.retrieval_benchmark --mode live
python -m app.evaluation.retrieval_benchmark --mode live --holdout-compare
```

## Safety design

- **Grounding:** every sentence of an answer is checked separately against the
  evidence block it cites. Any unsupported claim, missing or invalid citation,
  verifier error, or malformed verifier output leads to abstention.
- **SQL:** a single SELECT only. Write statements anywhere in the query
  (including inside CTEs), `SELECT INTO`, row locks, and functions not
  recognized by the validator are rejected. Queries must match the database
  schema. Execution uses a read-only transaction with a statement timeout and
  a row cap.
- **Chat data entry:** the language model never writes SQL for this. Amounts,
  dates and names are extracted by fixed rules; only two parameterized
  INSERT statements exist (`orders`, `customers`); nothing is saved without
  an explicit `yes`; a failed save rolls back both inserts; any other
  message, or ten minutes, abandons an unsaved request. Updates and deletes
  are not possible through chat.
- **Uploads:** extension allow-list, size limit, sanitized filenames, and no
  overwriting of existing files.

## Verified so far

- End-to-end `POST /ask` for a document question: correct route, correct
  answer, citation kept, only the relevant source returned.
- Live model checks: a correct answer is accepted; an unsupported claim and a
  contradicting claim are rejected.
- Streamlit UI against the live API: a database question routed to `sql`
  and showed the executed SQL and result; an off-topic document question
  abstained with no sources.
- PostgreSQL rejects write attempts on a connection with `read_only` set (the
  same setting the SQL executor applies): `CREATE TEMP TABLE` fails with
  `ReadOnlySqlTransaction`.
- Unit tests for retrieval config/pipelines, SQL validator and executor (the
  executor against mocks), context filter, answer generator, API, memory, and
  evaluation metrics/datasets.
- Stage-by-stage deterministic (`all-MiniLM-L6-v2` offline proxy) and live
  Ollama (`nomic-embed-text`, `llama3.2:3b`) retrieval benchmarks on the
  versioned v2 corpus (`data/evaluation/reports/`), plus a sealed holdout
  comparison verifying `min_score=-8.0` vs `-10.0` with zero regressions.

## Not yet verified

- Document ingestion edge cases and prompt-injection resistance
- Document questions and follow-up questions in the Streamlit UI, and
  behavior after an API restart
- Chat data entry against the project's own database through the UI (it was
  tested end to end against a separate test PostgreSQL server)
- End-to-end retrieval and answering quality on large real-world enterprise
  PDF corpora beyond the curated v2 benchmark corpus

## Known limitations

- Conversation state is in memory and is lost when the API restarts.
- The UI uses one shared user ID, so long-term memory is shared across UI
  sessions. The API has no authentication.
- The rerank-score floor (`-8.0`) applies to raw logits from
  `cross-encoder/ms-marco-MiniLM-L6-v2` on the v2 corpus; re-calibrate on
  validation data if changing the reranker, chunker, or corpus domain.
- The claim splitter works on sentences, so abbreviations such as "Dr." can
  split a sentence; this fails closed (possible abstention, never approval).
- The grounding verifier is a 3B model; its judgments are not guaranteed.
- Multi-query retrieval exists but is off by default.
- The router is keyword-based. A question that contains both document words
  and database words (for example "refund policy for enterprise customers")
  goes to the `hybrid` route, where the database half may report that no
  records matched even though the question is not a database question.
- Chat data entry understands one phrasing family (`NAME bought|purchased|
  ordered PRODUCT for|worth|at AMOUNT`, with amounts like `80k`, `1.5 lakh`,
  `1,20,000`, and optional `today`, `yesterday` or a date). Other wording is
  not recorded.
- Anyone who can reach the API can add orders, because there is no login.
  Use `ALLOW_WRITES=false` for anything beyond a local demo.
- Unsaved data-entry requests are held in memory and are lost on restart.
