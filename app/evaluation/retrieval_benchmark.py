import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
from typing import Any
import urllib.request

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.core.langsmith import DEFAULT_EVAL_PROJECT, configure_langsmith
from app.evaluation.dataset import BenchmarkCase, BenchmarkDataset, load_benchmark_dataset
from app.evaluation.runner import METRIC_DENOMINATORS, evaluate_retrieval_suite
from app.ingestion.text_splitter import TextChunker
from app.rag.bm25_retriever import BM25DocumentRetriever
from app.rag.config import RetrievalConfig
from app.rag.context_filter import ContextFilter
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.multi_query_generator import MultiQueryGenerator
from app.rag.reranker import CrossEncoderReranker
from app.rag.retrieval_pipeline import DocumentReranker, QueryGenerator, RetrievalPipeline
from app.rag.rrf import ReciprocalRankFusion
from app.rag.vector_store import ChromaVectorStore


BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS_PATH = BASE_DIR / "data" / "evaluation" / "v2" / "corpus.json"
DEFAULT_VAL_PATH = BASE_DIR / "data" / "evaluation" / "v2" / "validation_cases.json"
DEFAULT_TEST_PATH = BASE_DIR / "data" / "evaluation" / "v2" / "test_cases.json"
DEFAULT_HOLDOUT_PATH = BASE_DIR / "data" / "evaluation" / "v2" / "holdout_cases.json"
DEFAULT_REPORTS_DIR = BASE_DIR / "data" / "evaluation" / "reports"

DEFAULT_MIN_SCORE_SWEEP: tuple[float | None, ...] = (
    None,
    -12.0,
    -10.0,
    -8.0,
    -6.0,
    -4.0,
    -2.0,
    0.0,
)

DEFAULT_GRID_CANDIDATE_KS: tuple[int, ...] = (10, 15, 20)
DEFAULT_GRID_RERANK_KS: tuple[int, ...] = (5, 8, 10)
DEFAULT_GRID_MIN_SCORES: tuple[float, ...] = (-10.0, -8.0, -6.0)
DEFAULT_GRID_DEDUP_BEFORE_RERANK: tuple[bool, ...] = (False, True)


class DeterministicHashEmbeddings(Embeddings):
    """Zero-dependency token/character-trigram hashing embedder for CI tests."""

    dimensions = 128

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        normalized = " ".join(text.casefold().split())
        tokens = normalized.split()

        features = list(tokens)
        for token in tokens:
            padded = f"<{token}>"
            for index in range(max(0, len(padded) - 2)):
                features.append(padded[index : index + 3])

        for feature in features:
            digest = hashlib.sha256(feature.encode("utf-8")).digest()
            slot = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vector[slot] += sign

        norm = math.sqrt(sum(val * val for val in vector))
        if norm > 0:
            vector = [val / norm for val in vector]
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class LocalSentenceTransformerEmbeddings(Embeddings):
    """Local offline dense embedding wrapper using cached SentenceTransformer weights."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        local_files_only: bool = True,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(
            model_name,
            local_files_only=local_files_only,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vector.tolist() for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        vector = self.model.encode(
            [text],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return vector.tolist()


class DeterministicParaphraseGenerator:
    """Controlled paraphrase lookup separated strictly from live LLM expansion."""

    def __init__(self, cases: list[BenchmarkCase] | tuple[BenchmarkCase, ...]) -> None:
        self._paraphrases: dict[str, tuple[str, ...]] = {
            case.query.strip(): case.deterministic_paraphrases
            for case in cases
        }

    def generate(self, question: str) -> list[str]:
        cleaned = question.strip()
        if not cleaned:
            raise ValueError("Question must not be empty.")
        queries = [cleaned]
        seen = {cleaned.casefold()}
        for alt in self._paraphrases.get(cleaned, ()):
            if alt.casefold() not in seen:
                seen.add(alt.casefold())
                queries.append(alt)
        return queries


class TrackingQueryGenerator:
    """Instrument query expansion latency, alternatives, and LLM fallbacks."""

    def __init__(self, inner: QueryGenerator) -> None:
        self.inner = inner
        self.calls: list[dict[str, Any]] = []

    def generate(self, question: str) -> list[str]:
        started = time.perf_counter()
        queries = self.inner.generate(question)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        alternatives = max(0, len(queries) - 1)
        self.calls.append(
            {
                "question": question,
                "generated_queries": list(queries),
                "alternatives_count": alternatives,
                "latency_ms": elapsed_ms,
            }
        )
        return queries

    def summarize(self) -> dict[str, Any]:
        total = len(self.calls)
        latencies = [c["latency_ms"] for c in self.calls]
        alt_counts = [c["alternatives_count"] for c in self.calls]
        return {
            "total_calls": total,
            "calls_with_alternatives": sum(1 for a in alt_counts if a > 0),
            "fallback_single_query_calls": sum(1 for a in alt_counts if a == 0),
            "total_alternatives_generated": sum(alt_counts),
            "mean_alternatives_per_query": (
                round(sum(alt_counts) / total, 3) if total else 0.0
            ),
            "mean_generation_latency_ms": (
                round(sum(latencies) / total, 2) if total else 0.0
            ),
            "total_generation_latency_ms": round(sum(latencies), 2),
        }


def _ollama_runtime_metadata(
    embedding_model: str,
    multi_query_model: str = "llama3.2:3b",
    base_url: str = "http://localhost:11434",
) -> dict[str, Any] | None:
    """Best-effort lookup of local Ollama server version and model digests."""
    try:
        with urllib.request.urlopen(f"{base_url}/api/version", timeout=2.0) as resp:
            version_payload = json.loads(resp.read().decode("utf-8"))
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=2.0) as resp:
            tags_payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None

    models_by_name: dict[str, dict[str, Any]] = {}
    for model_info in tags_payload.get("models", []):
        name = model_info.get("name")
        if name:
            models_by_name[name] = model_info

    def _find_model(target: str) -> dict[str, Any] | None:
        info = models_by_name.get(target) or models_by_name.get(f"{target}:latest")
        if info is None:
            return None
        details = info.get("details") or {}
        return {
            "name": info.get("name"),
            "digest": info.get("digest"),
            "size_bytes": info.get("size"),
            "modified_at": info.get("modified_at"),
            "family": details.get("family"),
            "parameter_size": details.get("parameter_size"),
            "quantization_level": details.get("quantization_level"),
            "context_length": details.get("context_length"),
            "embedding_length": details.get("embedding_length"),
        }

    return {
        "server_version": version_payload.get("version"),
        "base_url": base_url,
        "models": {
            "embedding": _find_model(embedding_model),
            "multi_query_llm": _find_model(multi_query_model),
        },
    }


def _package_versions() -> dict[str, str]:
    packages = (
        "chromadb",
        "rank-bm25",
        "transformers",
        "torch",
        "sentence-transformers",
        "langchain-core",
        "langchain-chroma",
        "langchain-ollama",
    )
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"
    return versions


def _chunk_dataset_corpus(
    dataset: BenchmarkDataset,
    config: RetrievalConfig,
) -> dict[str, list[Document]]:
    chunker = TextChunker(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )
    documents_by_source: dict[str, list[Document]] = {}
    for doc in dataset.documents:
        base_doc = Document(
            page_content=doc.content,
            metadata={
                "source": doc.doc_id,
                "title": doc.title,
                "domain": doc.domain,
            },
        )
        chunks = chunker.split_documents([base_doc])
        for index, chunk in enumerate(chunks):
            chunk.metadata["source"] = doc.doc_id
            chunk.metadata["chunk_id"] = f"{doc.doc_id}::chunk_{index}"
        documents_by_source[doc.doc_id] = chunks
    return documents_by_source


def _build_embeddings(
    mode: str,
    dense_backend: str,
    config: RetrievalConfig,
) -> tuple[Embeddings | None, str]:
    if mode == "live":
        return None, f"ollama:{config.embedding_model}"
    if dense_backend == "local-st":
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
        return (
            LocalSentenceTransformerEmbeddings(
                model_name=model_name,
                local_files_only=True,
            ),
            f"local-sentence-transformer:{model_name}",
        )
    if dense_backend == "hash":
        return DeterministicHashEmbeddings(), "deterministic-hash-128d"
    raise ValueError(f"Unsupported dense_backend: {dense_backend!r}")


def _evaluate_split_stages(
    cases: tuple[BenchmarkCase, ...],
    vector_store: ChromaVectorStore,
    bm25_retriever: BM25DocumentRetriever,
    hybrid_retriever: HybridRetriever,
    reranker: DocumentReranker,
    multi_query_generator: QueryGenerator,
    config: RetrievalConfig,
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    case_list = list(cases)
    max_k = max(ks)

    class PassThroughFilter(ContextFilter):
        def filter(self, documents: list[Document]) -> list[Document]:
            return list(documents)

    no_filter = PassThroughFilter(
        max_chunks=config.candidate_k,
        max_characters=1_000_000,
        min_score=None,
    )
    prod_filter = ContextFilter(
        max_chunks=config.max_chunks,
        max_characters=config.max_characters,
        min_score=config.min_score,
    )

    pipeline_rerank_only = RetrievalPipeline(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        context_filter=no_filter,
        candidate_k=config.candidate_k,
        rerank_k=config.rerank_k,
        query_generator=MultiQueryGenerator(max_alternatives=0),
        query_fusion=ReciprocalRankFusion(k=config.fusion_k),
        dedup_before_rerank=config.dedup_before_rerank,
    )
    pipeline_rerank_filter = RetrievalPipeline(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        context_filter=prod_filter,
        candidate_k=config.candidate_k,
        rerank_k=config.rerank_k,
        query_generator=MultiQueryGenerator(max_alternatives=0),
        query_fusion=ReciprocalRankFusion(k=config.fusion_k),
        dedup_before_rerank=config.dedup_before_rerank,
    )
    tracked_mq = TrackingQueryGenerator(multi_query_generator)
    pipeline_multiquery = RetrievalPipeline(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        context_filter=prod_filter,
        candidate_k=config.candidate_k,
        rerank_k=config.rerank_k,
        query_generator=tracked_mq,
        query_fusion=ReciprocalRankFusion(k=config.fusion_k),
        dedup_before_rerank=config.dedup_before_rerank,
    )

    stages = {
        "dense_only": lambda q: vector_store.search(q, k=max_k),
        "bm25_only": lambda q: bm25_retriever.search(q, k=max_k),
        "hybrid_rrf": lambda q: hybrid_retriever.search(q, top_k=config.candidate_k),
        "hybrid_rrf_rerank": pipeline_rerank_only.search,
        "hybrid_rrf_rerank_filter": pipeline_rerank_filter.search,
        "full_pipeline_multiquery": pipeline_multiquery.search,
    }

    stage_results = {
        stage_name: evaluate_retrieval_suite(case_list, retriever_fn, ks=ks)
        for stage_name, retriever_fn in stages.items()
    }

    single_kw = stage_results["hybrid_rrf_rerank_filter"]["by_category"].get(
        "exact_keyword", {}
    )
    multi_kw = stage_results["full_pipeline_multiquery"]["by_category"].get(
        "exact_keyword", {}
    )
    exact_keyword_delta = {
        k_str: {
            "single_query_precision": (single_kw.get("precision_at") or {}).get(k_str),
            "multi_query_precision": (multi_kw.get("precision_at") or {}).get(k_str),
            "single_query_mrr": (single_kw.get("mrr_at") or {}).get(k_str),
            "multi_query_mrr": (multi_kw.get("mrr_at") or {}).get(k_str),
        }
        for k_str in [str(k) for k in ks]
    }

    return {
        "stages": stage_results,
        "exact_keyword_multiquery_comparison": exact_keyword_delta,
        "multi_query_stats": tracked_mq.summarize(),
    }


def _evaluate_parameter_grid_mode(
    case_list: list[BenchmarkCase],
    vector_store: Any,
    bm25_retriever: BM25DocumentRetriever,
    hybrid_retriever: HybridRetriever,
    reranker: DocumentReranker,
    config: RetrievalConfig,
    *,
    feeder_mode: str,
    candidate_ks: tuple[int, ...],
    rerank_ks: tuple[int, ...],
    min_scores: tuple[float, ...],
    dedup_values: tuple[bool, ...],
    ks: tuple[int, ...],
) -> list[dict[str, Any]]:
    max_rerank_k = max(rerank_ks)
    rows: list[dict[str, Any]] = []

    for candidate_k in candidate_ks:
        if feeder_mode == "scaled_feeder" and (
            candidate_k > config.dense_k or candidate_k > config.sparse_k
        ):
            dense_k = max(config.dense_k, candidate_k)
            sparse_k = max(config.sparse_k, candidate_k)
            active_hybrid = HybridRetriever(
                documents=None,
                vector_store=vector_store,
                dense_k=dense_k,
                sparse_k=sparse_k,
                fusion_k=config.fusion_k,
                sparse_retriever=bm25_retriever,
            )
        else:
            dense_k = config.dense_k
            sparse_k = config.sparse_k
            active_hybrid = hybrid_retriever

        for dedup_before_rerank in dedup_values:
            reranked_by_query: dict[str, list[Document]] = {}
            candidate_counts: list[int] = []
            post_dedup_counts: list[int] = []
            rerank_k_needed = min(max_rerank_k, candidate_k)
            base_latencies_ms: list[float] = []

            for case in case_list:
                started = time.perf_counter()
                candidates = active_hybrid.search(case.query, top_k=candidate_k)
                candidate_counts.append(len(candidates))
                if dedup_before_rerank:
                    candidates = RetrievalPipeline._deduplicate_by_content(candidates)
                post_dedup_counts.append(len(candidates))
                reranked = (
                    reranker.rerank(
                        case.query,
                        candidates,
                        top_k=max(rerank_k_needed, len(candidates)),
                    )
                    if candidates
                    else []
                )
                base_latencies_ms.append((time.perf_counter() - started) * 1000.0)
                reranked_by_query[case.query] = reranked

            mean_cand = sum(candidate_counts) / len(candidate_counts)
            mean_post_dedup = sum(post_dedup_counts) / len(post_dedup_counts)
            mean_base_ms = sum(base_latencies_ms) / len(base_latencies_ms)

            for rerank_k in rerank_ks:
                for min_score in min_scores:
                    cf = ContextFilter(
                        max_chunks=config.max_chunks,
                        max_characters=config.max_characters,
                        min_score=min_score,
                    )
                    suite = evaluate_retrieval_suite(
                        case_list,
                        lambda q, _rk=rerank_k, _cf=cf: _cf.filter(
                            reranked_by_query[q][:_rk]
                        ),
                        ks=ks,
                    )
                    agg = suite["aggregate"]
                    rows.append(
                        {
                            "feeder_mode": feeder_mode,
                            "dense_k": dense_k,
                            "sparse_k": sparse_k,
                            "candidate_k": candidate_k,
                            "rerank_k": rerank_k,
                            "min_score": float(min_score),
                            "dedup_before_rerank": dedup_before_rerank,
                            "dedup_order": (
                                "dedup_before_rerank"
                                if dedup_before_rerank
                                else "rerank_before_dedup"
                            ),
                            "mean_candidate_count": round(mean_cand, 2),
                            "mean_post_dedup_count": round(mean_post_dedup, 2),
                            "mean_returned_chunks": agg["mean_returned_chunks"],
                            "precision_at_5": agg["precision_at"]["5"],
                            "returned_precision_at_5": agg["returned_precision_at"]["5"],
                            "recall_at_5": agg["recall_at"]["5"],
                            "mrr_at_5": agg["mrr_at"]["5"],
                            "hit_at_5": agg["hit_at"]["5"],
                            "multi_source_coverage_at_5": agg["multi_source_coverage_at"]["5"],
                            "unanswerable_rejection_rate": agg["unanswerable_rejection_rate"],
                            "mean_retrieval_rerank_ms": round(mean_base_ms, 2),
                        }
                    )

    return rows


def _summarize_parameter_grid(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def _rank_key(row: dict[str, Any]) -> tuple[float, ...]:
        return (
            float(row["multi_source_coverage_at_5"] or 0.0),
            float(row["unanswerable_rejection_rate"] or 0.0),
            float(row["recall_at_5"] or 0.0),
            float(row["mrr_at_5"] or 0.0),
            float(row["returned_precision_at_5"] or 0.0),
            -float(row["mean_retrieval_rerank_ms"] or 0.0),
        )

    ranked = sorted(rows, key=_rank_key, reverse=True)

    dedup_false = [r for r in rows if not r["dedup_before_rerank"]]
    dedup_true = [r for r in rows if r["dedup_before_rerank"]]

    def _avg(items: list[dict[str, Any]], key: str) -> float | None:
        vals = [float(item[key]) for item in items if item.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    def _group_marginals(field: str) -> list[dict[str, Any]]:
        values = sorted({item[field] for item in rows})
        grouped: list[dict[str, Any]] = []
        for val in values:
            subset = [item for item in rows if item[field] == val]
            grouped.append(
                {
                    field: val,
                    "configs": len(subset),
                    "mean_recall_at_5": _avg(subset, "recall_at_5"),
                    "mean_multi_source_coverage_at_5": _avg(subset, "multi_source_coverage_at_5"),
                    "mean_unanswerable_rejection_rate": _avg(subset, "unanswerable_rejection_rate"),
                    "mean_returned_precision_at_5": _avg(subset, "returned_precision_at_5"),
                    "mean_mrr_at_5": _avg(subset, "mrr_at_5"),
                    "mean_candidate_count": _avg(subset, "mean_candidate_count"),
                    "mean_returned_chunks": _avg(subset, "mean_returned_chunks"),
                    "mean_retrieval_rerank_ms": _avg(subset, "mean_retrieval_rerank_ms"),
                }
            )
        return grouped

    return {
        "total_configurations": len(rows),
        "top_ranked": ranked[:10],
        "dedup_paired_means": {
            "rerank_before_dedup": {
                "mean_recall_at_5": _avg(dedup_false, "recall_at_5"),
                "mean_multi_source_coverage_at_5": _avg(dedup_false, "multi_source_coverage_at_5"),
                "mean_unanswerable_rejection_rate": _avg(dedup_false, "unanswerable_rejection_rate"),
                "mean_returned_precision_at_5": _avg(dedup_false, "returned_precision_at_5"),
                "mean_retrieval_rerank_ms": _avg(dedup_false, "mean_retrieval_rerank_ms"),
            },
            "dedup_before_rerank": {
                "mean_recall_at_5": _avg(dedup_true, "recall_at_5"),
                "mean_multi_source_coverage_at_5": _avg(dedup_true, "multi_source_coverage_at_5"),
                "mean_unanswerable_rejection_rate": _avg(dedup_true, "unanswerable_rejection_rate"),
                "mean_returned_precision_at_5": _avg(dedup_true, "returned_precision_at_5"),
                "mean_retrieval_rerank_ms": _avg(dedup_true, "mean_retrieval_rerank_ms"),
            },
        },
        "marginals": {
            "candidate_k": _group_marginals("candidate_k"),
            "rerank_k": _group_marginals("rerank_k"),
            "min_score": _group_marginals("min_score"),
        },
    }


def _run_validation_ablations(
    validation_cases: tuple[BenchmarkCase, ...],
    vector_store: Any,
    bm25_retriever: BM25DocumentRetriever,
    hybrid_retriever: HybridRetriever,
    reranker: DocumentReranker,
    config: RetrievalConfig,
    thresholds: tuple[float | None, ...] = DEFAULT_MIN_SCORE_SWEEP,
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    case_list = list(validation_cases)
    prod_filter = ContextFilter(
        max_chunks=config.max_chunks,
        max_characters=config.max_characters,
        min_score=config.min_score,
    )

    rerank_before_dedup = RetrievalPipeline(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        context_filter=prod_filter,
        candidate_k=config.candidate_k,
        rerank_k=config.rerank_k,
        query_generator=MultiQueryGenerator(max_alternatives=0),
        query_fusion=ReciprocalRankFusion(k=config.fusion_k),
        dedup_before_rerank=False,
    )
    dedup_before_rerank = RetrievalPipeline(
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        context_filter=prod_filter,
        candidate_k=config.candidate_k,
        rerank_k=config.rerank_k,
        query_generator=MultiQueryGenerator(max_alternatives=0),
        query_fusion=ReciprocalRankFusion(k=config.fusion_k),
        dedup_before_rerank=True,
    )

    dedup_ablation = {
        "rerank_before_dedup": evaluate_retrieval_suite(
            case_list, rerank_before_dedup.search, ks=ks
        ),
        "dedup_before_rerank": evaluate_retrieval_suite(
            case_list, dedup_before_rerank.search, ks=ks
        ),
    }

    # Cache reranked candidates once per validation query so threshold sweeps
    # isolate ContextFilter.min_score cleanly.
    reranked_by_query: dict[str, list[Document]] = {}
    for case in case_list:
        candidates = hybrid_retriever.search(case.query, top_k=config.candidate_k)
        reranked_by_query[case.query] = (
            reranker.rerank(case.query, candidates, top_k=config.rerank_k)
            if candidates
            else []
        )

    threshold_sweep: list[dict[str, Any]] = []
    for threshold in thresholds:
        cf = ContextFilter(
            max_chunks=config.max_chunks,
            max_characters=config.max_characters,
            min_score=threshold,
        )
        suite = evaluate_retrieval_suite(
            case_list,
            lambda q, _cf=cf: _cf.filter(reranked_by_query[q]),
            ks=ks,
        )
        agg = suite["aggregate"]
        threshold_sweep.append(
            {
                "min_score": threshold,
                "recall_at_5": agg["recall_at"]["5"],
                "mrr_at_5": agg["mrr_at"]["5"],
                "precision_at_5": agg["precision_at"]["5"],
                "returned_precision_at_5": agg["returned_precision_at"]["5"],
                "multi_source_coverage_at_5": agg["multi_source_coverage_at"]["5"],
                "unanswerable_rejection_rate": agg["unanswerable_rejection_rate"],
                "mean_returned_chunks": agg["mean_returned_chunks"],
            }
        )

    parameter_grid = _evaluate_parameter_grid_mode(
        case_list,
        vector_store=vector_store,
        bm25_retriever=bm25_retriever,
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        config=config,
        feeder_mode="config_defaults",
        candidate_ks=DEFAULT_GRID_CANDIDATE_KS,
        rerank_ks=DEFAULT_GRID_RERANK_KS,
        min_scores=DEFAULT_GRID_MIN_SCORES,
        dedup_values=DEFAULT_GRID_DEDUP_BEFORE_RERANK,
        ks=ks,
    )
    scaled_feeder_grid = _evaluate_parameter_grid_mode(
        case_list,
        vector_store=vector_store,
        bm25_retriever=bm25_retriever,
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        config=config,
        feeder_mode="scaled_feeder",
        candidate_ks=DEFAULT_GRID_CANDIDATE_KS,
        rerank_ks=DEFAULT_GRID_RERANK_KS,
        min_scores=DEFAULT_GRID_MIN_SCORES,
        dedup_values=DEFAULT_GRID_DEDUP_BEFORE_RERANK,
        ks=ks,
    )

    return {
        "dedup_order_ablation": dedup_ablation,
        "min_score_threshold_sweep": threshold_sweep,
        "parameter_grid": parameter_grid,
        "parameter_grid_summary": _summarize_parameter_grid(parameter_grid),
        "scaled_feeder_parameter_grid": scaled_feeder_grid,
        "scaled_feeder_summary": _summarize_parameter_grid(scaled_feeder_grid),
    }


def run_retrieval_benchmark(
    corpus_path: str | Path = DEFAULT_CORPUS_PATH,
    validation_path: str | Path = DEFAULT_VAL_PATH,
    test_path: str | Path = DEFAULT_TEST_PATH,
    config: RetrievalConfig | None = None,
    mode: str = "deterministic",
    dense_backend: str = "local-st",
    embeddings: Embeddings | None = None,
    reranker: DocumentReranker | None = None,
    multi_query_generator: QueryGenerator | None = None,
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    """Run controlled stage-by-stage retrieval experiments on validation and test splits."""
    if mode not in {"deterministic", "live"}:
        raise ValueError("mode must be 'deterministic' or 'live'.")

    config = config or RetrievalConfig()
    val_dataset = load_benchmark_dataset(corpus_path, validation_path)
    test_dataset = load_benchmark_dataset(corpus_path, test_path)

    val_queries = {case.query for case in val_dataset.cases}
    test_queries = {case.query for case in test_dataset.cases}
    overlap = val_queries & test_queries
    if overlap:
        raise ValueError(
            f"Validation and test splits must not overlap: {sorted(overlap)}"
        )

    documents_by_source = _chunk_dataset_corpus(val_dataset, config)
    all_chunks = [
        chunk
        for source in sorted(documents_by_source)
        for chunk in documents_by_source[source]
    ]

    if embeddings is not None:
        resolved_embeddings = embeddings
        dense_label = type(embeddings).__name__
    else:
        resolved_embeddings, dense_label = _build_embeddings(
            mode, dense_backend, config
        )

    resolved_reranker = reranker or CrossEncoderReranker(
        model_name=config.reranker_model,
        batch_size=config.rerank_batch_size,
        max_length=config.rerank_max_length,
        local_files_only=(mode == "deterministic"),
    )
    reranker_label = getattr(
        resolved_reranker, "model_name", type(resolved_reranker).__name__
    )

    all_cases = list(val_dataset.cases) + list(test_dataset.cases)
    if multi_query_generator is not None:
        resolved_mq = multi_query_generator
        mq_label = type(multi_query_generator).__name__
    elif mode == "live":
        resolved_mq = MultiQueryGenerator(max_alternatives=2)
        mq_label = "live_ollama:llama3.2:3b(max_alternatives=2)"
    else:
        resolved_mq = DeterministicParaphraseGenerator(all_cases)
        mq_label = "deterministic_paraphrases"

    ollama_runtime = (
        _ollama_runtime_metadata(config.embedding_model, "llama3.2:3b")
        if mode == "live"
        else None
    )

    with TemporaryDirectory(prefix="rag_eval_", ignore_cleanup_errors=True) as temp_dir:
        vector_store = ChromaVectorStore(
            persist_directory=str(Path(temp_dir) / "chroma"),
            collection_name="eval_corpus_v2",
            embedding_model=config.embedding_model,
            embeddings=resolved_embeddings,
        )
        try:
            vector_store.sync_documents(
                documents_by_source,
                ingestion_source="benchmark_v2",
            )
            bm25_retriever = BM25DocumentRetriever(all_chunks)
            hybrid_retriever = HybridRetriever(
                documents=all_chunks,
                vector_store=vector_store,
                dense_k=config.dense_k,
                sparse_k=config.sparse_k,
                fusion_k=config.fusion_k,
                sparse_retriever=bm25_retriever,
            )

            validation_eval = _evaluate_split_stages(
                val_dataset.cases,
                vector_store=vector_store,
                bm25_retriever=bm25_retriever,
                hybrid_retriever=hybrid_retriever,
                reranker=resolved_reranker,
                multi_query_generator=resolved_mq,
                config=config,
                ks=ks,
            )
            validation_ablations = _run_validation_ablations(
                val_dataset.cases,
                vector_store=vector_store,
                bm25_retriever=bm25_retriever,
                hybrid_retriever=hybrid_retriever,
                reranker=resolved_reranker,
                config=config,
                ks=ks,
            )
            test_eval = _evaluate_split_stages(
                test_dataset.cases,
                vector_store=vector_store,
                bm25_retriever=bm25_retriever,
                hybrid_retriever=hybrid_retriever,
                reranker=resolved_reranker,
                multi_query_generator=resolved_mq,
                config=config,
                ks=ks,
            )
        finally:
            store = vector_store.store
            client = getattr(store, "_client", None) if store else None
            system = getattr(client, "_system", None) if client else None
            if system is not None:
                system.stop()
            vector_store.store = None
            vector_store.embeddings = None

    backends_payload: dict[str, Any] = {
        "dense": dense_label,
        "sparse": "BM25Okapi",
        "reranker": reranker_label,
        "multi_query": mq_label,
        "package_versions": _package_versions(),
    }
    if ollama_runtime is not None:
        backends_payload["ollama_runtime"] = ollama_runtime

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution_mode": mode,
        "backends": backends_payload,
        "dataset": {
            "version": val_dataset.version,
            "corpus_hash": val_dataset.corpus_hash,
            "validation_cases_hash": val_dataset.cases_hash,
            "test_cases_hash": test_dataset.cases_hash,
            "document_count": len(val_dataset.documents),
            "chunk_count": len(all_chunks),
            "validation_query_count": len(val_dataset.cases),
            "test_query_count": len(test_dataset.cases),
        },
        "retrieval_config": asdict(config),
        "metric_denominators": dict(METRIC_DENOMINATORS),
        "validation": {
            **validation_eval,
            "ablations": validation_ablations,
        },
        "test": test_eval,
    }


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def render_markdown_report(report: dict[str, Any]) -> str:
    """Format benchmark JSON payload as a reproducible Markdown report."""
    ds = report["dataset"]
    backends = report["backends"]
    cfg = report["retrieval_config"]
    lines = [
        f"# Retrieval Quality Benchmark Report ({report['execution_mode']})",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Execution mode:** `{report['execution_mode']}`",
        f"- **Dataset version:** `{ds['version']}` ({ds['document_count']} docs -> {ds['chunk_count']} chunks at `chunk_size={cfg['chunk_size']}`, `chunk_overlap={cfg['chunk_overlap']}`)",
        f"- **Dataset SHA-256:** corpus `{ds['corpus_hash'][:12]}...`, validation `{ds['validation_cases_hash'][:12]}...`, diagnostic_test `{ds['test_cases_hash'][:12]}...`",
        f"- **Backends:** dense=`{backends['dense']}`, sparse=`{backends['sparse']}`, reranker=`{backends['reranker']}`, multi_query=`{backends['multi_query']}`",
        f"- **Config:** `dense_k={cfg['dense_k']}`, `sparse_k={cfg['sparse_k']}`, `fusion_k={cfg['fusion_k']}`, `candidate_k={cfg['candidate_k']}`, `rerank_k={cfg['rerank_k']}`, `max_chunks={cfg['max_chunks']}`, `max_characters={cfg['max_characters']}`, `min_score={cfg['min_score']}`, `multi_query_alternatives={cfg['multi_query_alternatives']}`",
    ]
    ollama_rt = backends.get("ollama_runtime")
    if ollama_rt:
        emb_meta = ollama_rt["models"].get("embedding") or {}
        mq_meta = ollama_rt["models"].get("multi_query_llm") or {}
        lines.append(
            f"- **Ollama Runtime:** server=`{ollama_rt.get('server_version')}`, "
            f"embed=`{emb_meta.get('name')}` ({emb_meta.get('parameter_size')}, {emb_meta.get('quantization_level')}, digest `{str(emb_meta.get('digest', ''))[:12]}`), "
            f"llm=`{mq_meta.get('name')}` ({mq_meta.get('parameter_size')}, {mq_meta.get('quantization_level')}, digest `{str(mq_meta.get('digest', ''))[:12]}`)"
        )
    lines += [
        "",
        "## Metric Denominators",
        "",
    ]

    for metric_name, formula in report["metric_denominators"].items():
        lines.append(f"- **`{metric_name}`:** {formula}")

    for split_name in ("validation", "test"):
        split = report[split_name]
        lines += [
            "",
            f"## {split_name.title()} Split — Stage Comparison",
            "",
            "| Stage | P@1 | P@3 | P@5 | RetP@5 | R@1 | R@3 | R@5 | MRR@1 | MRR@3 | MRR@5 | Hit@1 | Hit@3 | Hit@5 | MultiCov@5 | UnansRej | Mean ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for stage_name, stage_data in split["stages"].items():
            agg = stage_data["aggregate"]
            lines.append(
                f"| `{stage_name}` "
                f"| {_fmt(agg['precision_at']['1'])} "
                f"| {_fmt(agg['precision_at']['3'])} "
                f"| {_fmt(agg['precision_at']['5'])} "
                f"| {_fmt(agg['returned_precision_at']['5'])} "
                f"| {_fmt(agg['recall_at']['1'])} "
                f"| {_fmt(agg['recall_at']['3'])} "
                f"| {_fmt(agg['recall_at']['5'])} "
                f"| {_fmt(agg['mrr_at']['1'])} "
                f"| {_fmt(agg['mrr_at']['3'])} "
                f"| {_fmt(agg['mrr_at']['5'])} "
                f"| {_fmt(agg['hit_at']['1'])} "
                f"| {_fmt(agg['hit_at']['3'])} "
                f"| {_fmt(agg['hit_at']['5'])} "
                f"| {_fmt(agg['multi_source_coverage_at']['5'])} "
                f"| {_fmt(agg['unanswerable_rejection_rate'])} "
                f"| {agg['latency_ms']['mean']:.2f} |"
            )

        lines += [
            "",
            f"### {split_name.title()} Split — Exact Keyword Multi-Query Precision Delta",
            "",
            "| K | Single-Query P@K | Multi-Query P@K | Single-Query MRR@K | Multi-Query MRR@K |",
            "|---|---:|---:|---:|---:|",
        ]
        for k_str, vals in split["exact_keyword_multiquery_comparison"].items():
            lines.append(
                f"| @{k_str} | {_fmt(vals['single_query_precision'])} "
                f"| {_fmt(vals['multi_query_precision'])} "
                f"| {_fmt(vals['single_query_mrr'])} "
                f"| {_fmt(vals['multi_query_mrr'])} |"
            )

        lines += [
            "",
            f"### {split_name.title()} Split — Category Breakdown (`hybrid_rrf_rerank_filter`)",
            "",
            "| Category | N | R@1 | R@3 | R@5 | MRR@5 | Hit@5 | MultiCov@5 | UnansRej |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for cat, cat_data in split["stages"]["hybrid_rrf_rerank_filter"]["by_category"].items():
            lines.append(
                f"| `{cat}` | {cat_data['counts']['total_queries']} "
                f"| {_fmt(cat_data['recall_at']['1'])} "
                f"| {_fmt(cat_data['recall_at']['3'])} "
                f"| {_fmt(cat_data['recall_at']['5'])} "
                f"| {_fmt(cat_data['mrr_at']['5'])} "
                f"| {_fmt(cat_data['hit_at']['5'])} "
                f"| {_fmt(cat_data['multi_source_coverage_at']['5'])} "
                f"| {_fmt(cat_data['unanswerable_rejection_rate'])} |"
            )

    ablations = report["validation"]["ablations"]
    lines += [
        "",
        "## Validation Ablations",
        "",
        "### Dedup Order (`rerank_before_dedup` vs `dedup_before_rerank`)",
        "",
        "| Order | P@5 | RetP@5 | R@5 | MRR@5 | MultiCov@5 | UnansRej |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, data in ablations["dedup_order_ablation"].items():
        agg = data["aggregate"]
        lines.append(
            f"| `{name}` | {_fmt(agg['precision_at']['5'])} "
            f"| {_fmt(agg['returned_precision_at']['5'])} "
            f"| {_fmt(agg['recall_at']['5'])} "
            f"| {_fmt(agg['mrr_at']['5'])} "
            f"| {_fmt(agg['multi_source_coverage_at']['5'])} "
            f"| {_fmt(agg['unanswerable_rejection_rate'])} |"
        )

    lines += [
        "",
        "### `ContextFilter.min_score` Sweep (Cross-Encoder Raw Logits on Validation)",
        "",
        "| `min_score` | R@5 | MRR@5 | P@5 | RetP@5 | MultiCov@5 | UnansRej | Mean Chunks |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ablations["min_score_threshold_sweep"]:
        thresh = "None" if row["min_score"] is None else f"{row['min_score']:.1f}"
        lines.append(
            f"| `{thresh}` | {_fmt(row['recall_at_5'])} "
            f"| {_fmt(row['mrr_at_5'])} "
            f"| {_fmt(row['precision_at_5'])} "
            f"| {_fmt(row['returned_precision_at_5'])} "
            f"| {_fmt(row['multi_source_coverage_at_5'])} "
            f"| {_fmt(row['unanswerable_rejection_rate'])} "
            f"| {row['mean_returned_chunks']:.2f} |"
        )

    lines += [
        "",
        "### Multi-Query Execution Diagnostics",
        "",
        "| Split | Calls | With Alts | Fallbacks | Mean Alts/Query | Mean Gen ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split_name in ("validation", "test"):
        mq_stats = report[split_name].get("multi_query_stats") or {}
        lines.append(
            f"| `{split_name}` | {mq_stats.get('total_calls', 0)} "
            f"| {mq_stats.get('calls_with_alternatives', 0)} "
            f"| {mq_stats.get('fallback_single_query_calls', 0)} "
            f"| {mq_stats.get('mean_alternatives_per_query', 0.0):.3f} "
            f"| {mq_stats.get('mean_generation_latency_ms', 0.0):.2f} |"
        )

    def _render_grid_summary(title: str, grid_rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
        lines.extend([
            "",
            f"### {title} ({summary['total_configurations']} Validation Configs)",
            "",
            "#### Top Ranked Validation Configurations",
            "",
            "| Rank | `cand_k` | `rerank_k` | `min_score` | Dedup Order | Cand | Chunks | P@5 | RetP@5 | R@5 | MRR@5 | MultiCov@5 | UnansRej | Mean ms |",
            "|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for idx, row in enumerate(summary["top_ranked"], start=1):
            lines.append(
                f"| {idx} | {row['candidate_k']} | {row['rerank_k']} | {row['min_score']:.1f} "
                f"| `{row['dedup_order']}` | {row['mean_candidate_count']:.2f} "
                f"| {row['mean_returned_chunks']:.2f} "
                f"| {_fmt(row['precision_at_5'])} | {_fmt(row['returned_precision_at_5'])} "
                f"| {_fmt(row['recall_at_5'])} | {_fmt(row['mrr_at_5'])} "
                f"| {_fmt(row['multi_source_coverage_at_5'])} "
                f"| {_fmt(row['unanswerable_rejection_rate'])} "
                f"| {row['mean_retrieval_rerank_ms']:.2f} |"
            )

        lines.extend([
            "",
            "#### Paired Dedup Order Means",
            "",
            "| Order | Mean R@5 | Mean MultiCov@5 | Mean UnansRej | Mean RetP@5 | Mean ms |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for order_name, stats in summary["dedup_paired_means"].items():
            lines.append(
                f"| `{order_name}` | {_fmt(stats['mean_recall_at_5'])} "
                f"| {_fmt(stats['mean_multi_source_coverage_at_5'])} "
                f"| {_fmt(stats['mean_unanswerable_rejection_rate'])} "
                f"| {_fmt(stats['mean_returned_precision_at_5'])} "
                f"| {stats['mean_retrieval_rerank_ms']:.2f} |"
            )

        lines.extend([
            "",
            "#### Marginal Factor Averages",
            "",
            "| Factor | Value | Configs | Mean Cand | Mean R@5 | Mean MultiCov@5 | Mean UnansRej | Mean RetP@5 | Mean Chunks | Mean ms |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for factor_name, group in summary["marginals"].items():
            for g in group:
                val = g[factor_name]
                lines.append(
                    f"| `{factor_name}` | `{val}` | {g['configs']} "
                    f"| {g['mean_candidate_count']:.2f} "
                    f"| {_fmt(g['mean_recall_at_5'])} "
                    f"| {_fmt(g['mean_multi_source_coverage_at_5'])} "
                    f"| {_fmt(g['mean_unanswerable_rejection_rate'])} "
                    f"| {_fmt(g['mean_returned_precision_at_5'])} "
                    f"| {g['mean_returned_chunks']:.2f} "
                    f"| {g['mean_retrieval_rerank_ms']:.2f} |"
                )

    if "parameter_grid" in ablations and "parameter_grid_summary" in ablations:
        _render_grid_summary(
            "Validation Parameter Grid (Default Feeder: dense_k=10, sparse_k=10)",
            ablations["parameter_grid"],
            ablations["parameter_grid_summary"],
        )
    if "scaled_feeder_parameter_grid" in ablations and "scaled_feeder_summary" in ablations:
        _render_grid_summary(
            "Validation Parameter Grid (Scaled Feeder: dense_k=sparse_k=candidate_k)",
            ablations["scaled_feeder_parameter_grid"],
            ablations["scaled_feeder_summary"],
        )

    lines.append("")
    return "\n".join(lines)


def write_benchmark_reports(
    report: dict[str, Any],
    output_dir: str | Path = DEFAULT_REPORTS_DIR,
) -> tuple[Path, Path]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = report["execution_mode"]
    json_path = out_dir / f"retrieval_benchmark_{mode}.json"
    md_path = out_dir / f"retrieval_benchmark_{mode}.md"

    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md_path.write_text(
        render_markdown_report(report),
        encoding="utf-8",
    )
    return json_path, md_path


def _normalize_query_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def _token_jaccard(a: str, b: str) -> float:
    tokens_a = set(re.findall(r"[a-z0-9]+", a.casefold()))
    tokens_b = set(re.findall(r"[a-z0-9]+", b.casefold()))
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def _verify_holdout_independence(
    holdout_dataset: BenchmarkDataset,
    validation_dataset: BenchmarkDataset,
    diagnostic_test_dataset: BenchmarkDataset,
) -> dict[str, Any]:
    hold_ids = {c.case_id for c in holdout_dataset.cases}
    val_ids = {c.case_id for c in validation_dataset.cases}
    test_ids = {c.case_id for c in diagnostic_test_dataset.cases}

    hold_norm = {_normalize_query_text(c.query) for c in holdout_dataset.cases}
    val_norm = {_normalize_query_text(c.query) for c in validation_dataset.cases}
    test_norm = {_normalize_query_text(c.query) for c in diagnostic_test_dataset.cases}

    id_overlap_val = sorted(hold_ids & val_ids)
    id_overlap_test = sorted(hold_ids & test_ids)
    norm_overlap_val = sorted(hold_norm & val_norm)
    norm_overlap_test = sorted(hold_norm & test_norm)
    if id_overlap_val or id_overlap_test or norm_overlap_val or norm_overlap_test:
        raise ValueError("Holdout dataset must be strictly disjoint from validation and test sets.")

    max_jaccard_val = 0.0
    closest_val_pair: dict[str, Any] | None = None
    for hc in holdout_dataset.cases:
        for vc in validation_dataset.cases:
            sim = _token_jaccard(hc.query, vc.query)
            if sim > max_jaccard_val:
                max_jaccard_val = sim
                closest_val_pair = {
                    "holdout_id": hc.case_id,
                    "validation_id": vc.case_id,
                    "jaccard": round(sim, 4),
                }

    max_jaccard_test = 0.0
    closest_test_pair: dict[str, Any] | None = None
    for hc in holdout_dataset.cases:
        for tc in diagnostic_test_dataset.cases:
            sim = _token_jaccard(hc.query, tc.query)
            if sim > max_jaccard_test:
                max_jaccard_test = sim
                closest_test_pair = {
                    "holdout_id": hc.case_id,
                    "test_id": tc.case_id,
                    "jaccard": round(sim, 4),
                }

    return {
        "validation_case_id_overlap": 0,
        "validation_normalized_query_overlap": 0,
        "diagnostic_test_case_id_overlap": 0,
        "diagnostic_test_normalized_query_overlap": 0,
        "max_token_jaccard_vs_validation": round(max_jaccard_val, 4),
        "closest_validation_pair": closest_val_pair,
        "max_token_jaccard_vs_diagnostic_test": round(max_jaccard_test, 4),
        "closest_diagnostic_test_pair": closest_test_pair,
    }


def _diff_holdout_per_query(
    baseline_records: list[dict[str, Any]],
    candidate_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    diffs: list[dict[str, Any]] = []
    for base_rec, cand_rec in zip(baseline_records, candidate_records):
        if base_rec["case_id"] != cand_rec["case_id"]:
            raise ValueError("Mismatched query alignment in holdout comparison.")

        bm = base_rec["metrics"]["5"]
        cm = cand_rec["metrics"]["5"]
        b_chunks = base_rec["returned_chunk_count"]
        c_chunks = cand_rec["returned_chunk_count"]
        b_docs = base_rec["retrieved_doc_ids"]
        c_docs = cand_rec["retrieved_doc_ids"]

        b_rej = (
            (1.0 if b_chunks == 0 else 0.0)
            if not base_rec["relevant_ids"]
            else None
        )
        c_rej = (
            (1.0 if c_chunks == 0 else 0.0)
            if not cand_rec["relevant_ids"]
            else None
        )
        prec_5_delta = (
            (cm["precision"] - bm["precision"])
            if bm["precision"] is not None and cm["precision"] is not None
            else None
        )

        recall_delta = (
            (cm["recall"] - bm["recall"])
            if bm["recall"] is not None and cm["recall"] is not None
            else None
        )
        mrr_delta = (
            (cm["mrr"] - bm["mrr"])
            if bm["mrr"] is not None and cm["mrr"] is not None
            else None
        )
        hit_delta = (
            (cm["hit"] - bm["hit"])
            if bm["hit"] is not None and cm["hit"] is not None
            else None
        )
        multicov_delta = (
            (cm["multi_source_coverage"] - bm["multi_source_coverage"])
            if bm["multi_source_coverage"] is not None and cm["multi_source_coverage"] is not None
            else None
        )
        ret_prec_delta = (
            (cm["returned_precision"] - bm["returned_precision"])
            if bm["returned_precision"] is not None and cm["returned_precision"] is not None
            else None
        )
        unans_rej_delta = (
            (c_rej - b_rej)
            if b_rej is not None and c_rej is not None
            else None
        )

        is_regression = any(
            delta is not None and delta < 0
            for delta in (recall_delta, mrr_delta, hit_delta, multicov_delta, unans_rej_delta, prec_5_delta)
        )
        is_metric_improvement = any(
            delta is not None and delta > 0
            for delta in (recall_delta, mrr_delta, hit_delta, multicov_delta, unans_rej_delta, ret_prec_delta)
        )
        docs_or_chunks_changed = (b_chunks != c_chunks) or (b_docs != c_docs)

        if is_regression:
            status = "regression"
        elif is_metric_improvement:
            status = "improved"
        elif docs_or_chunks_changed:
            status = "chunks_trimmed_same_doc_metrics"
        else:
            status = "unchanged"

        diffs.append(
            {
                "case_id": base_rec["case_id"],
                "category": base_rec["category"],
                "query": base_rec["query"],
                "relevant_ids": base_rec["relevant_ids"],
                "status": status,
                "baseline_chunks": b_chunks,
                "candidate_chunks": c_chunks,
                "baseline_docs": b_docs,
                "candidate_docs": c_docs,
                "dropped_docs": [doc for doc in b_docs if doc not in c_docs],
                "baseline_scores": [round(s, 4) for s in base_rec["rerank_scores"]],
                "candidate_scores": [round(s, 4) for s in cand_rec["rerank_scores"]],
                "recall_at_5_delta": recall_delta,
                "mrr_at_5_delta": mrr_delta,
                "hit_at_5_delta": hit_delta,
                "multi_source_coverage_at_5_delta": multicov_delta,
                "returned_precision_at_5_delta": ret_prec_delta,
                "precision_at_5_delta": prec_5_delta,
                "unanswerable_rejection_delta": unans_rej_delta,
            }
        )
    return diffs


def run_holdout_comparison(
    corpus_path: str | Path = DEFAULT_CORPUS_PATH,
    holdout_path: str | Path = DEFAULT_HOLDOUT_PATH,
    validation_path: str | Path = DEFAULT_VAL_PATH,
    test_path: str | Path = DEFAULT_TEST_PATH,
    baseline_config: RetrievalConfig | None = None,
    candidate_config: RetrievalConfig | None = None,
    mode: str = "live",
    dense_backend: str = "local-st",
    embeddings: Embeddings | None = None,
    reranker: DocumentReranker | None = None,
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    """Run one-shot paired baseline-vs-candidate evaluation on the sealed holdout split."""
    if mode not in {"deterministic", "live"}:
        raise ValueError("mode must be 'deterministic' or 'live'.")

    base_cfg = baseline_config or replace(RetrievalConfig(), min_score=-10.0)
    cand_cfg = candidate_config or RetrievalConfig()

    if (
        base_cfg.chunk_size != cand_cfg.chunk_size
        or base_cfg.chunk_overlap != cand_cfg.chunk_overlap
        or base_cfg.dense_k != cand_cfg.dense_k
        or base_cfg.sparse_k != cand_cfg.sparse_k
        or base_cfg.fusion_k != cand_cfg.fusion_k
        or base_cfg.candidate_k != cand_cfg.candidate_k
        or base_cfg.rerank_k != cand_cfg.rerank_k
        or base_cfg.max_chunks != cand_cfg.max_chunks
        or base_cfg.max_characters != cand_cfg.max_characters
        or base_cfg.dedup_before_rerank != cand_cfg.dedup_before_rerank
        or base_cfg.multi_query_alternatives != cand_cfg.multi_query_alternatives
    ):
        raise ValueError(
            "Baseline and candidate configurations must differ only in min_score."
        )

    holdout_dataset = load_benchmark_dataset(corpus_path, holdout_path)
    val_dataset = load_benchmark_dataset(corpus_path, validation_path)
    test_dataset = load_benchmark_dataset(corpus_path, test_path)
    independence = _verify_holdout_independence(
        holdout_dataset, val_dataset, test_dataset
    )

    documents_by_source = _chunk_dataset_corpus(holdout_dataset, base_cfg)
    all_chunks = [
        chunk
        for source in sorted(documents_by_source)
        for chunk in documents_by_source[source]
    ]

    if embeddings is not None:
        resolved_embeddings = embeddings
        dense_label = type(embeddings).__name__
    else:
        resolved_embeddings, dense_label = _build_embeddings(
            mode, dense_backend, base_cfg
        )

    resolved_reranker = reranker or CrossEncoderReranker(
        model_name=base_cfg.reranker_model,
        batch_size=base_cfg.rerank_batch_size,
        max_length=base_cfg.rerank_max_length,
        local_files_only=(mode == "deterministic"),
    )
    reranker_label = getattr(
        resolved_reranker, "model_name", type(resolved_reranker).__name__
    )
    disabled_mq = MultiQueryGenerator(max_alternatives=0)
    ollama_runtime = (
        _ollama_runtime_metadata(base_cfg.embedding_model, "llama3.2:3b")
        if mode == "live"
        else None
    )

    with TemporaryDirectory(
        prefix="rag_holdout_",
        ignore_cleanup_errors=True,
    ) as temp_dir:
        vector_store = ChromaVectorStore(
            persist_directory=str(Path(temp_dir) / "chroma"),
            collection_name="eval_holdout_v2",
            embedding_model=base_cfg.embedding_model,
            embeddings=resolved_embeddings,
        )
        try:
            vector_store.sync_documents(
                documents_by_source,
                ingestion_source="benchmark_holdout_v2",
            )
            bm25_retriever = BM25DocumentRetriever(all_chunks)
            hybrid_retriever = HybridRetriever(
                documents=all_chunks,
                vector_store=vector_store,
                dense_k=base_cfg.dense_k,
                sparse_k=base_cfg.sparse_k,
                fusion_k=base_cfg.fusion_k,
                sparse_retriever=bm25_retriever,
            )

            pipeline_a = RetrievalPipeline(
                hybrid_retriever=hybrid_retriever,
                reranker=resolved_reranker,
                context_filter=ContextFilter(
                    max_chunks=base_cfg.max_chunks,
                    max_characters=base_cfg.max_characters,
                    min_score=base_cfg.min_score,
                ),
                candidate_k=base_cfg.candidate_k,
                rerank_k=base_cfg.rerank_k,
                query_generator=disabled_mq,
                query_fusion=ReciprocalRankFusion(k=base_cfg.fusion_k),
                dedup_before_rerank=base_cfg.dedup_before_rerank,
            )
            pipeline_b = RetrievalPipeline(
                hybrid_retriever=hybrid_retriever,
                reranker=resolved_reranker,
                context_filter=ContextFilter(
                    max_chunks=cand_cfg.max_chunks,
                    max_characters=cand_cfg.max_characters,
                    min_score=cand_cfg.min_score,
                ),
                candidate_k=cand_cfg.candidate_k,
                rerank_k=cand_cfg.rerank_k,
                query_generator=disabled_mq,
                query_fusion=ReciprocalRankFusion(k=cand_cfg.fusion_k),
                dedup_before_rerank=cand_cfg.dedup_before_rerank,
            )

            # Single warmup query so embedding runtime and reranker caches start
            # identically before recording baseline and candidate latencies.
            _ = pipeline_a.search("enterprise security policy warmup")

            baseline_suite = evaluate_retrieval_suite(
                list(holdout_dataset.cases), pipeline_a.search, ks=ks
            )
            candidate_suite = evaluate_retrieval_suite(
                list(holdout_dataset.cases), pipeline_b.search, ks=ks
            )
        finally:
            store = vector_store.store
            client = getattr(store, "_client", None) if store else None
            system = getattr(client, "_system", None) if client else None
            if system is not None:
                system.stop()
            vector_store.store = None
            vector_store.embeddings = None

    per_query_comparison = _diff_holdout_per_query(
        baseline_suite["per_query"],
        candidate_suite["per_query"],
    )

    backends_payload: dict[str, Any] = {
        "dense": dense_label,
        "sparse": "BM25Okapi",
        "reranker": reranker_label,
        "multi_query": "disabled (max_alternatives=0)",
        "package_versions": _package_versions(),
    }
    if ollama_runtime is not None:
        backends_payload["ollama_runtime"] = ollama_runtime

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution_mode": mode,
        "evaluation_type": "sealed_holdout_generalization",
        "backends": backends_payload,
        "dataset": {
            "version": holdout_dataset.version,
            "corpus_hash": holdout_dataset.corpus_hash,
            "holdout_cases_hash": holdout_dataset.cases_hash,
            "validation_cases_hash": val_dataset.cases_hash,
            "diagnostic_test_cases_hash": test_dataset.cases_hash,
            "document_count": len(holdout_dataset.documents),
            "chunk_count": len(all_chunks),
            "holdout_query_count": len(holdout_dataset.cases),
        },
        "independence_verification": independence,
        "metric_denominators": dict(METRIC_DENOMINATORS),
        "configurations": {
            "baseline": asdict(base_cfg),
            "candidate": asdict(cand_cfg),
        },
        "results": {
            "baseline": baseline_suite,
            "candidate": candidate_suite,
        },
        "per_query_comparison": per_query_comparison,
    }


def render_holdout_comparison_markdown(report: dict[str, Any]) -> str:
    """Format baseline-vs-candidate sealed holdout comparison as Markdown."""
    ds = report["dataset"]
    backends = report["backends"]
    ind = report["independence_verification"]
    base_cfg = report["configurations"]["baseline"]
    cand_cfg = report["configurations"]["candidate"]

    lines = [
        f"# Sealed Holdout Generalization Report ({report['execution_mode']})",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Dataset version:** `{ds['version']}` ({ds['document_count']} docs -> {ds['chunk_count']} chunks, {ds['holdout_query_count']} holdout queries)",
        f"- **Hashes:** corpus `{ds['corpus_hash'][:12]}...`, holdout `{ds['holdout_cases_hash'][:12]}...`, validation `{ds['validation_cases_hash'][:12]}...`, diagnostic_test `{ds['diagnostic_test_cases_hash'][:12]}...`",
        f"- **Independence:** val ID overlap={ind['validation_case_id_overlap']}, val norm-query overlap={ind['validation_normalized_query_overlap']}, test ID overlap={ind['diagnostic_test_case_id_overlap']}, test norm-query overlap={ind['diagnostic_test_normalized_query_overlap']}, max token Jaccard vs val=`{ind['max_token_jaccard_vs_validation']:.4f}`",
        f"- **Backends:** dense=`{backends['dense']}`, sparse=`{backends['sparse']}`, reranker=`{backends['reranker']}`, multi_query=`{backends['multi_query']}`",
        f"- **Configuration A (Baseline):** `min_score={base_cfg['min_score']}` | **Configuration B (Candidate):** `min_score={cand_cfg['min_score']}` (all other fields identical: `dense_k={base_cfg['dense_k']}`, `sparse_k={base_cfg['sparse_k']}`, `candidate_k={base_cfg['candidate_k']}`, `rerank_k={base_cfg['rerank_k']}`, `max_chunks={base_cfg['max_chunks']}`, `dedup_before_rerank={base_cfg['dedup_before_rerank']}`)",
    ]
    ollama_rt = backends.get("ollama_runtime")
    if ollama_rt:
        emb_meta = ollama_rt["models"].get("embedding") or {}
        lines.append(
            f"- **Ollama Runtime:** server=`{ollama_rt.get('server_version')}`, embed=`{emb_meta.get('name')}` ({emb_meta.get('parameter_size')}, {emb_meta.get('quantization_level')}, digest `{str(emb_meta.get('digest', ''))[:12]}`)"
        )

    lines += [
        "",
        "## Overall Holdout Comparison",
        "",
        "| Config | `min_score` | P@1 | P@3 | P@5 | RetP@5 | R@1 | R@3 | R@5 | MRR@5 | Hit@5 | MultiCov@5 | UnansRej | Mean Chunks | Mean ms | p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, cfg_key in (("Config A (Baseline)", "baseline"), ("Config B (Candidate)", "candidate")):
        agg = report["results"][cfg_key]["aggregate"]
        ms = report["configurations"][cfg_key]["min_score"]
        lines.append(
            f"| {label} | `{ms}` "
            f"| {_fmt(agg['precision_at']['1'])} "
            f"| {_fmt(agg['precision_at']['3'])} "
            f"| {_fmt(agg['precision_at']['5'])} "
            f"| {_fmt(agg['returned_precision_at']['5'])} "
            f"| {_fmt(agg['recall_at']['1'])} "
            f"| {_fmt(agg['recall_at']['3'])} "
            f"| {_fmt(agg['recall_at']['5'])} "
            f"| {_fmt(agg['mrr_at']['5'])} "
            f"| {_fmt(agg['hit_at']['5'])} "
            f"| {_fmt(agg['multi_source_coverage_at']['5'])} "
            f"| {_fmt(agg['unanswerable_rejection_rate'])} "
            f"| {agg['mean_returned_chunks']:.2f} "
            f"| {agg['latency_ms']['mean']:.2f} "
            f"| {agg['latency_ms']['p95']:.2f} |"
        )

    lines += [
        "",
        "## Category Breakdown (Baseline A vs Candidate B)",
        "",
        "| Category | N | R@5 (A / B) | MRR@5 (A / B) | RetP@5 (A / B) | MultiCov@5 (A / B) | UnansRej (A / B) | Chunks (A / B) |",
        "|---|---:|---|---|---|---|---|---|",
    ]
    base_cats = report["results"]["baseline"]["by_category"]
    cand_cats = report["results"]["candidate"]["by_category"]
    for cat in sorted(base_cats):
        ba = base_cats[cat]
        ca = cand_cats[cat]
        lines.append(
            f"| `{cat}` | {ba['counts']['total_queries']} "
            f"| {_fmt(ba['recall_at']['5'])} / {_fmt(ca['recall_at']['5'])} "
            f"| {_fmt(ba['mrr_at']['5'])} / {_fmt(ca['mrr_at']['5'])} "
            f"| {_fmt(ba['returned_precision_at']['5'])} / {_fmt(ca['returned_precision_at']['5'])} "
            f"| {_fmt(ba['multi_source_coverage_at']['5'])} / {_fmt(ca['multi_source_coverage_at']['5'])} "
            f"| {_fmt(ba['unanswerable_rejection_rate'])} / {_fmt(ca['unanswerable_rejection_rate'])} "
            f"| {ba['mean_returned_chunks']:.2f} / {ca['mean_returned_chunks']:.2f} |"
        )

    lines += [
        "",
        "## Per-Query Differences (`status != unchanged`)",
        "",
        "| Query ID | Category | Status | Chunks A->B | RetP@5 Delta | R@5 Delta | UnansRej Delta | Dropped Docs |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    changed = [row for row in report["per_query_comparison"] if row["status"] != "unchanged"]
    if not changed:
        lines.append("| (none) | — | unchanged | — | — | — | — | — |")
    else:
        for row in changed:
            dropped = ", ".join(row["dropped_docs"]) if row["dropped_docs"] else "(same unique docs)"
            lines.append(
                f"| `{row['case_id']}` | `{row['category']}` | `{row['status']}` "
                f"| {row['baseline_chunks']}->{row['candidate_chunks']} "
                f"| {_fmt(row['returned_precision_at_5_delta'])} "
                f"| {_fmt(row['recall_at_5_delta'])} "
                f"| {_fmt(row['unanswerable_rejection_delta'])} "
                f"| {dropped} |"
            )

    lines.append("")
    return "\n".join(lines)


def write_holdout_reports(
    report: dict[str, Any],
    output_dir: str | Path = DEFAULT_REPORTS_DIR,
) -> tuple[Path, Path]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = report["execution_mode"]
    json_path = out_dir / f"holdout_comparison_{mode}.json"
    md_path = out_dir / f"holdout_comparison_{mode}.md"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md_path.write_text(
        render_holdout_comparison_markdown(report),
        encoding="utf-8",
    )
    return json_path, md_path


def main() -> None:
    configure_langsmith(default_project=DEFAULT_EVAL_PROJECT, load_env=True)
    parser = argparse.ArgumentParser(
        description="Run reproducible stage-by-stage RAG retrieval benchmark."
    )
    parser.add_argument(
        "--mode",
        choices=("deterministic", "live"),
        default="deterministic",
    )
    parser.add_argument(
        "--dense-backend",
        choices=("local-st", "hash"),
        default="local-st",
    )
    parser.add_argument(
        "--holdout-compare",
        action="store_true",
        help="Run paired Baseline (-10.0) vs Candidate (-8.0) holdout comparison once.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_REPORTS_DIR),
    )
    args = parser.parse_args()

    if args.holdout_compare:
        report = run_holdout_comparison(
            mode=args.mode,
            dense_backend=args.dense_backend,
        )
        json_path, md_path = write_holdout_reports(report, output_dir=args.output_dir)
        print(render_holdout_comparison_markdown(report))
        print(f"Saved JSON report: {json_path}")
        print(f"Saved Markdown report: {md_path}")
        return

    report = run_retrieval_benchmark(
        mode=args.mode,
        dense_backend=args.dense_backend,
    )
    json_path, md_path = write_benchmark_reports(report, output_dir=args.output_dir)
    print(render_markdown_report(report))
    print(f"Saved JSON report: {json_path}")
    print(f"Saved Markdown report: {md_path}")


if __name__ == "__main__":
    main()
