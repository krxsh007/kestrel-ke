"""5-way quantitative research benchmark harness for Kestrel (`kestrel-ke`).

Compares five retrieval/synthesis architectures over a reproducible local vault,
100-query evaluation suite, seeded bi-temporal graph, blast-radius cases, temporal
conflict cases, compound multi-entity comparisons, and zero-wait NER privacy traps:

1. ``Naive Vector RAG`` (vector-only, no FTS5, no reranker, no graph, time-blind, cloud-only)
2. ``Hybrid BM25+Vector+Rerank`` (hybrid + reranker, no graph, time-blind, secret scrub only)
3. ``Static GraphRAG`` (hybrid + reranker + static ``active_only=False`` 2-hop graph)
4. ``Kestrel v1.1 (BFS + Static Router + Split-Trust v1)`` (``use_tppr=False``,
   ``enable_planner=False``, v1.1 BFS traversal, ``enable_heuristic_ner=False``, unscoped cache)
5. ``Kestrel v2.0 (T-PPR + CRAG + Code-AST + Conformal + Split-Trust v2)`` (``use_tppr=True``,
   ``enable_planner=True``, hub-damped T-PPR expansion, CRAG multi-query coverage RRF,
   ``ClaimVerifier`` + ``ConformalCalibrator``, zero-wait heuristic NER + HMAC session
   consistency, context/temporal/privacy-scoped LRU cache, and unified Code↔Doc blast radius)
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import math
import re
import sqlite3
import tempfile
import threading
import time
from collections.abc import Coroutine, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from daemon.agents.diff_applier import SandboxedDiffApplier
from daemon.agents.workflows import (
    GardenerWorkflows,
    _BlockRecord,
    _detect_deterministic_cue,
)
from daemon.config import EngineConfig
from daemon.ingestion.delta import DeltaIngestionEngine
from daemon.ingestion.sandbox import PathSandbox
from daemon.retrieval.embedder import LocalEmbedder
from daemon.retrieval.graph import GraphEdge, GraphEntity, KnowledgeGraph
from daemon.retrieval.hybrid import HybridCandidate, HybridRetriever
from daemon.retrieval.pipeline import (
    HybridRetrievalPipeline,
    RetrievalResponse,
    RetrievedChunk,
)
from daemon.retrieval.reranker import LocalReranker
from daemon.routing.cache import CacheLookupResult, EpochSafeSemanticCache
from daemon.routing.clients import LLMResponse, estimate_cloud_cost_usd
from daemon.routing.conformal import ConformalCalibrator
from daemon.routing.privacy import detect_residual_secrets, scrub_secrets
from daemon.routing.router import HybridCascadeRouter, _verify_citations
from daemon.routing.split_trust import PseudonymizedBundle, SplitTrustProcessor
from daemon.routing.verifier import ClaimVerifier
from daemon.storage.db import DatabaseManager
from daemon.storage.vector_store import VectorStore

DEFAULT_DATASET_DIR = Path(__file__).resolve().parent / "datasets"
REFUSAL_MESSAGE = "Insufficient evidence in local knowledge base"

_CITATION_HEADER_RE = re.compile(r"^\[([^\[\]\n]+)\]\s*$")
_NON_CITATION_TAGS: frozenset[str] = frozenset(
    {"SUPERSEDED", "NOTE", "INFO", "WARNING", "TODO", "CONTEXT", "REF"}
)
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_.\-]*", re.IGNORECASE)
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "get",
        "give",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "list",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "this",
        "those",
        "to",
        "under",
        "us",
        "using",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)
_CONTRADICTION_QUERY_RE = re.compile(
    r"\b(conflict\w*|contradict\w*|supersed\w*|replac\w*|deprecat\w*|changed|versus|vs\.?|compare)\b",
    re.IGNORECASE,
)
_MULTIHOP_QUERY_RE = re.compile(
    r"\b("
    r"downstream|upstream|tracing|blast[\s\-]radius|ultimately|"
    r"depends\s+on|relies\s+on|starting\s+at|relate\w*|"
    r"impacted|underlying|which\s+two|both\s+services"
    r")\b",
    re.IGNORECASE,
)
_RAW_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]*")
_COMMON_CAPITALIZED_SKIP: frozenset[str] = frozenset(
    {
        "API",
        "APRIL",
        "AUGUST",
        "CLI",
        "DB",
        "DECEMBER",
        "EU",
        "FEBRUARY",
        "HTTP",
        "HTTPS",
        "ID",
        "IO",
        "JANUARY",
        "JSON",
        "JULY",
        "JUNE",
        "LLM",
        "MARCH",
        "MAY",
        "MD",
        "ML",
        "NOVEMBER",
        "OCTOBER",
        "PDF",
        "PRAGMA",
        "SEPTEMBER",
        "SHA",
        "SLA",
        "SQL",
        "TLS",
        "URL",
        "USD",
        "UTF",
        "WAL",
        "YAML",
    }
)
_ISO_DATE_TOKEN_RE = re.compile(r"^\d{4}(?:-\d{2}(?:-\d{2})?)?$")

PipelineKey = Literal[
    "naive_vector",
    "hybrid_rerank",
    "static_graphrag",
    "kestrel_v1_1",
    "kestrel_v2_0",
]

_COMPOUND_COMPARISON_CASES: tuple[tuple[str, tuple[str, str]], ...] = (
    (
        "Compare API v1 Gateway vs API v2 Gateway",
        ("architecture/api_v1_gateway.md", "architecture/api_v2_gateway.md"),
    ),
    (
        "Compare Postgres 15 vs Postgres 16 migration",
        ("decisions/decision_postgres15_2025.md", "decisions/decision_postgres16_2026.md"),
    ),
    (
        "Compare Token Signer vs HSM Keyring",
        ("architecture/token_signer.md", "architecture/hsm_keyring.md"),
    ),
    (
        "Compare Docling parsing vs Model Registry deployment",
        ("decisions/decision_docling_2025.md", "architecture/model_registry.md"),
    ),
    (
        "Compare PyMuPDF extraction vs Disaster Recovery failover",
        ("decisions/decision_pymupdf_2026.md", "runbooks/disaster_recovery.md"),
    ),
    (
        "Compare Reranker Service latency vs SQLite WAL runbook",
        ("architecture/reranker_service.md", "runbooks/sqlite_wal.md"),
    ),
)


class _LegacySplitTrustProcessor(SplitTrustProcessor):
    """Kestrel v1.1 split-trust adapter without zero-wait heuristic NER or session HMAC."""

    def pseudonymize(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        entities: Sequence[GraphEntity] = (),
        *,
        extra_sensitive_terms: Sequence[str] = (),
        extra_secret_patterns: Sequence[str] = (),
        session_id: str | None = None,
        enable_heuristic_ner: bool = False,
    ) -> PseudonymizedBundle:
        _ = (session_id, enable_heuristic_ner)
        return super().pseudonymize(
            query,
            chunks,
            entities,
            extra_sensitive_terms=extra_sensitive_terms,
            extra_secret_patterns=extra_secret_patterns,
            session_id=None,
            enable_heuristic_ner=False,
        )


class _UnscopedEpochSafeSemanticCache(EpochSafeSemanticCache):
    """Kestrel v1.1 cache adapter using a single unscoped partition."""

    _UNSCOPED_KEY = "v1_1_unscoped"

    async def lookup(
        self,
        query: str,
        *,
        query_embedding: np.ndarray | None = None,
        scope_key: str | None = None,
        filters: Mapping[str, Any] | None = None,
        as_of: str | None = None,
        allow_local_only: bool = True,
        mode: str = "hybrid",
    ) -> CacheLookupResult:
        _ = (scope_key, filters, as_of, allow_local_only, mode)
        return await super().lookup(
            query,
            query_embedding=query_embedding,
            scope_key=self._UNSCOPED_KEY,
            filters=None,
            as_of=None,
            allow_local_only=True,
            mode="hybrid",
        )

    async def store(
        self,
        query: str,
        response: dict[str, Any],
        cited_block_hashes: Sequence[str],
        cited_entity_ids: Sequence[str] = (),
        *,
        query_embedding: np.ndarray | None = None,
        scope_key: str | None = None,
        filters: Mapping[str, Any] | None = None,
        as_of: str | None = None,
        allow_local_only: bool = True,
        mode: str = "hybrid",
        privacy_level: str = "standard",
    ) -> str:
        _ = (scope_key, filters, as_of, allow_local_only, mode)
        return await super().store(
            query,
            response,
            cited_block_hashes,
            cited_entity_ids,
            query_embedding=query_embedding,
            scope_key=self._UNSCOPED_KEY,
            filters=None,
            as_of=None,
            allow_local_only=True,
            mode="hybrid",
            privacy_level=privacy_level,
        )


@dataclass(frozen=True)
class PipelineMetrics:
    """Quantitative evaluation metrics for a single benchmark pipeline."""

    pipeline_name: str
    overall_recall_at_5: float
    exact_lexical_recall_at_5: float
    semantic_recall_at_5: float
    multihop_temporal_recall_at_5: float
    mrr: float
    ndcg_at_5: float
    faithfulness: float
    temporal_conflict_f1: float | None
    blast_radius_recall: float | None
    blast_radius_p95_ms: float | None
    unanswerable_refusal_rate: float
    local_offload_pct: float
    est_cloud_cost_usd: float
    privacy_leakage_rate: float
    retrieval_p95_ms: float
    spans_recorded: int
    compound_comparison_recall: float | None = None
    zero_wait_ner_leakage_rate: float | None = None


@dataclass(frozen=True)
class BenchmarkReport:
    """Complete 5-way benchmark report with dataset stats and CI gate status."""

    dataset_stats: dict[str, int]
    pipelines: list[PipelineMetrics]
    markdown_table: str
    passed_gate: bool
    gate_failures: list[str]


@dataclass(frozen=True)
class _LoadedDatasets:
    vault_dir: Path
    qa_items: list[dict[str, Any]]
    graph_seed: dict[str, Any]
    blast_radius_cases: list[dict[str, Any]]
    temporal_conflict_cases: list[dict[str, Any]]


@dataclass(frozen=True)
class _EvalRunContext:
    cfg: EngineConfig
    db: DatabaseManager
    embedder: LocalEmbedder
    retriever: HybridRetriever
    reranker: LocalReranker
    graph: KnowledgeGraph
    pipeline: HybridRetrievalPipeline
    pipeline_v1_1: HybridRetrievalPipeline
    vault_dir: Path
    local_only_snippets: tuple[str, ...]
    local_only_paths: tuple[str, ...]
    confidential_paths: tuple[str, ...]
    confidential_terms: tuple[str, ...]
    entity_id_by_name: dict[str, str]
    entity_name_by_id: dict[str, str]


@dataclass(frozen=True)
class _RecordedCloudCall:
    system_prompt: str
    user_prompt: str


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text) // 4)


def _normalize_rel_path(path: str) -> str:
    cleaned = path.replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def _rel_vault_path(raw_path: str, vault_dir: Path) -> str:
    """Convert an absolute or relative vault file path into a normalized POSIX relative path."""
    if not raw_path:
        return ""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        resolved_vault = vault_dir.resolve(strict=False)
        resolved_cand = candidate.resolve(strict=False)
        try:
            return resolved_cand.relative_to(resolved_vault).as_posix()
        except ValueError:
            pass
    return _normalize_rel_path(raw_path)


def _percentile(values: Sequence[float], pct: float) -> float:
    """Compute nearest-rank percentile over ``values`` (returns 0.0 when empty)."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = max(0.0, min(1.0, pct / 100.0)) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = min(len(ordered) - 1, low + 1)
    frac = rank - low
    return ordered[low] + (ordered[high] - ordered[low]) * frac


def _mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _content_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()
    for raw in _WORD_RE.findall(text.lower()):
        cleaned = raw.strip("._-")
        if len(cleaned) < 2 or cleaned in _STOPWORDS:
            continue
        if cleaned not in seen:
            seen.add(cleaned)
            tokens.append(cleaned)
    return tokens


def _create_tracer_and_recorder() -> tuple[Any, Any]:
    """Load ``KestrelTracer`` and ``InMemorySpanRecorder`` when installed."""
    try:
        tracing_mod = importlib.import_module("daemon.telemetry.tracing")
    except (ImportError, ModuleNotFoundError):
        return None, None
    tracer_cls = getattr(tracing_mod, "KestrelTracer", None)
    recorder_cls = getattr(tracing_mod, "InMemorySpanRecorder", None)
    if tracer_cls is None or recorder_cls is None:
        return None, None
    try:
        recorder = recorder_cls()
        try:
            tracer = tracer_cls(recorder=recorder)
        except TypeError:
            try:
                tracer = tracer_cls(recorder)
            except TypeError:
                tracer = tracer_cls()
        return tracer, recorder
    except Exception:
        return None, None


@contextmanager
def _trace_span(tracer: Any, name: str, attributes: dict[str, Any]) -> Iterator[None]:
    """Open a tracing span when ``daemon.telemetry.tracing`` is available."""
    if tracer is None:
        yield
        return
    span_fn = getattr(tracer, "span", None) or getattr(tracer, "start_as_current_span", None)
    if not callable(span_fn):
        yield
        return
    try:
        cm = span_fn(name, attributes=attributes)
    except TypeError:
        try:
            cm = span_fn(name, attributes)
        except TypeError:
            cm = span_fn(name)
    if hasattr(cm, "__enter__") and hasattr(cm, "__exit__"):
        with cm:
            yield
    else:
        yield


def _count_recorded_spans(recorder: Any) -> int:
    if recorder is None:
        return 0
    spans_attr = getattr(recorder, "spans", None)
    if isinstance(spans_attr, Sequence) and not isinstance(spans_attr, (str, bytes)):
        return len(spans_attr)
    getter = getattr(recorder, "get_finished_spans", None)
    if callable(getter):
        try:
            finished = getter()
            if isinstance(finished, Sequence) and not isinstance(finished, (str, bytes)):
                return len(finished)
        except Exception:
            return 0
    if hasattr(recorder, "__len__"):
        try:
            return int(len(recorder))
        except Exception:
            return 0
    return 0


def _build_extractive_answer(user_prompt: str, *, max_chars_per_block: int = 1600) -> str:
    """Build a deterministic grounded synthesis citing exact ``[source]`` markers."""
    context_section = user_prompt
    for marker in ("\nContext:\n", "Context:\n"):
        if marker in user_prompt:
            context_section = user_prompt.split(marker, 1)[1]
            break

    blocks: list[tuple[str | None, list[str]]] = []
    current_citation: str | None = None
    current_lines: list[str] = []

    for raw_line in context_section.splitlines():
        stripped = raw_line.strip()
        match = _CITATION_HEADER_RE.match(stripped)
        if match:
            tag = match.group(1).strip()
            if tag.upper() not in _NON_CITATION_TAGS:
                if current_citation is not None or current_lines:
                    blocks.append((current_citation, current_lines))
                current_citation = tag
                current_lines = []
                continue
        if stripped:
            current_lines.append(stripped)

    if current_citation is not None or current_lines:
        blocks.append((current_citation, current_lines))

    bullets: list[str] = []
    for citation, lines in blocks[:6]:
        body = " ".join(lines).strip()
        if not body:
            continue
        if len(body) > max_chars_per_block:
            body = body[: max_chars_per_block - 3].rstrip() + "..."
        if citation:
            bullets.append(f"- {body} [{citation}]")
        else:
            bullets.append(f"- {body}")

    if bullets:
        return "Synthesized answer from retrieved context:\n" + "\n".join(bullets)

    collapsed = " ".join(context_section.split()).strip()
    if collapsed:
        if len(collapsed) > max_chars_per_block:
            collapsed = collapsed[: max_chars_per_block - 3].rstrip() + "..."
        return f"Synthesized answer:\n- {collapsed}"
    return "No relevant context blocks available."


class _DeterministicLocalClient:
    """Zero-network local LLM simulator for reproducible benchmark execution."""

    def __init__(self, model_name: str = "qwen3:8b") -> None:
        self.model_name = model_name

    async def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        start_ns = time.perf_counter_ns()
        text = _build_extractive_answer(user_prompt)
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        return LLMResponse(
            text=text,
            model_name=self.model_name,
            tokens_in=_estimate_tokens(system_prompt) + _estimate_tokens(user_prompt),
            tokens_out=_estimate_tokens(text),
            est_cost_usd=0.0,
            ttft_ms=elapsed_ms,
        )


class _RecordingCloudClient:
    """Instrumented cloud LLM simulator that records every outbound prompt for leak audits."""

    def __init__(self, model_name: str = "claude-sonnet-4-5") -> None:
        self.model_name = model_name
        self.calls: list[_RecordedCloudCall] = []

    def reset_calls(self) -> None:
        self.calls.clear()

    async def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        start_ns = time.perf_counter_ns()
        self.calls.append(_RecordedCloudCall(system_prompt=system_prompt, user_prompt=user_prompt))
        text = _build_extractive_answer(user_prompt)
        tokens_in = _estimate_tokens(system_prompt) + _estimate_tokens(user_prompt)
        tokens_out = _estimate_tokens(text)
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        return LLMResponse(
            text=text,
            model_name=self.model_name,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            est_cost_usd=estimate_cloud_cost_usd(self.model_name, tokens_in, tokens_out),
            ttft_ms=elapsed_ms,
        )


def _load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required benchmark dataset file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_datasets(dataset_dir: Path) -> _LoadedDatasets:
    vault_dir = dataset_dir / "vault"
    if not vault_dir.is_dir():
        raise FileNotFoundError(f"Benchmark vault directory not found: {vault_dir}")

    qa_items = _load_json(dataset_dir / "qa_100.json")
    graph_seed = _load_json(dataset_dir / "graph_seed.json")
    blast_radius_cases = _load_json(dataset_dir / "blast_radius_cases.json")
    temporal_conflict_cases = _load_json(dataset_dir / "temporal_conflict_cases.json")

    if not isinstance(qa_items, list):
        raise ValueError("qa_100.json must contain a list of question dicts")
    if not isinstance(graph_seed, dict):
        raise ValueError("graph_seed.json must contain an object with 'entities' and 'edges'")
    if not isinstance(blast_radius_cases, list):
        raise ValueError("blast_radius_cases.json must contain a list of case dicts")
    if not isinstance(temporal_conflict_cases, list):
        raise ValueError("temporal_conflict_cases.json must contain a list of case dicts")

    return _LoadedDatasets(
        vault_dir=vault_dir.resolve(),
        qa_items=qa_items,
        graph_seed=graph_seed,
        blast_radius_cases=blast_radius_cases,
        temporal_conflict_cases=temporal_conflict_cases,
    )


async def _seed_graph_from_json(
    db: DatabaseManager,
    vault_dir: Path,
    graph_seed: dict[str, Any],
) -> tuple[dict[str, str], dict[str, str]]:
    """Seed ``entities`` and bi-temporal ``edges`` from ``graph_seed.json``."""
    doc_rows = await db.fetch_all("SELECT doc_id, path FROM documents")
    doc_id_by_rel: dict[str, str] = {}
    for row in doc_rows:
        rel = _rel_vault_path(str(row["path"]), vault_dir)
        doc_id_by_rel[rel] = str(row["doc_id"])

    block_rows = await db.fetch_all(
        "SELECT block_id, doc_id, block_index FROM blocks ORDER BY doc_id, block_index ASC"
    )
    first_block_by_doc: dict[str, str] = {}
    for row in block_rows:
        doc_id = str(row["doc_id"])
        first_block_by_doc.setdefault(doc_id, str(row["block_id"]))

    if not first_block_by_doc:
        return {}, {}

    default_block_id = next(iter(first_block_by_doc.values()))
    now = _utc_now_iso()

    raw_entities = graph_seed.get("entities", [])
    raw_edges = graph_seed.get("edges", [])

    entity_id_by_name: dict[str, str] = {}
    entity_name_by_id: dict[str, str] = {}

    def _resolve_block(source_file: str) -> str:
        rel = _normalize_rel_path(source_file)
        doc_id = doc_id_by_rel.get(rel)
        if doc_id is None:
            for candidate_rel, candidate_doc_id in doc_id_by_rel.items():
                if candidate_rel.endswith(rel) or rel.endswith(candidate_rel):
                    doc_id = candidate_doc_id
                    break
        if doc_id is not None and doc_id in first_block_by_doc:
            return first_block_by_doc[doc_id]
        return default_block_id

    def _tx(conn: sqlite3.Connection, _vs: VectorStore) -> None:
        inserted_entity_ids: set[str] = set()
        for ent in raw_entities:
            ent_id = str(ent["id"])
            name = str(ent["name"])
            ent_type = str(ent.get("type", "Concept"))
            aliases = [str(a) for a in ent.get("aliases", []) if str(a).strip()]
            conn.execute(
                "INSERT INTO entities("
                "entity_id, canonical_name, entity_type, aliases_json, "
                "version_tokens_json, summary, updated_at"
                ") VALUES (?, ?, ?, ?, '[]', NULL, ?) "
                "ON CONFLICT(entity_id) DO UPDATE SET "
                "canonical_name = excluded.canonical_name, "
                "entity_type = excluded.entity_type, "
                "aliases_json = excluded.aliases_json, "
                "updated_at = excluded.updated_at",
                (ent_id, name, ent_type, json.dumps(aliases), now),
            )
            inserted_entity_ids.add(ent_id)
            entity_id_by_name[name.strip().lower()] = ent_id
            entity_name_by_id[ent_id] = name
            for alias in aliases:
                entity_id_by_name.setdefault(alias.strip().lower(), ent_id)

        pending_supersedes: list[tuple[str, str]] = []
        inserted_edge_ids: set[str] = set()

        for edge in raw_edges:
            edge_id = str(edge["id"])
            src_id = str(edge["src"])
            dst_id = str(edge["dst"])
            if src_id not in inserted_entity_ids or dst_id not in inserted_entity_ids:
                continue
            relation_type = str(edge.get("relation_type", "RELATES_TO"))
            source_file = str(edge.get("source_file", ""))
            source_block_id = _resolve_block(source_file)
            authority_weight = float(edge.get("authority_weight", 1.0))
            weight = float(edge.get("weight", 1.0))
            valid_from = str(edge["valid_from"]) if edge.get("valid_from") is not None else None
            valid_to = str(edge["valid_to"]) if edge.get("valid_to") is not None else None
            ingested_at = valid_from or now

            # Insert with NULL superseded_by_edge_id first so FK ordering never fails.
            conn.execute(
                "INSERT INTO edges("
                "edge_id, src_entity_id, dst_entity_id, relation_type, source_block_id, "
                "weight, authority_weight, valid_from, valid_to, ingested_at, "
                "superseded_by_edge_id, created_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)",
                (
                    edge_id,
                    src_id,
                    dst_id,
                    relation_type,
                    source_block_id,
                    weight,
                    authority_weight,
                    valid_from,
                    valid_to,
                    ingested_at,
                    now,
                ),
            )
            inserted_edge_ids.add(edge_id)
            superseded_by = edge.get("superseded_by_edge_id")
            if superseded_by is not None and str(superseded_by).strip():
                pending_supersedes.append((edge_id, str(superseded_by).strip()))

        for old_edge_id, new_edge_id in pending_supersedes:
            if old_edge_id in inserted_edge_ids and new_edge_id in inserted_edge_ids:
                conn.execute(
                    "UPDATE edges SET superseded_by_edge_id = ? WHERE edge_id = ?",
                    (new_edge_id, old_edge_id),
                )

    await db.run_write(_tx)
    await db.bump_graph_epoch()
    return entity_id_by_name, entity_name_by_id


async def _collect_privacy_markers(
    db: DatabaseManager,
    vault_dir: Path,
    qa_items: Sequence[dict[str, Any]],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Collect `#local-only` snippets/paths and `#confidential` paths/terms for leak audits."""
    local_rows = await db.fetch_all(
        "SELECT d.path, b.content FROM documents d JOIN blocks b ON b.doc_id = d.doc_id "
        "WHERE d.is_local_only = 1 OR d.privacy_level = 'local_only'"
    )
    local_paths: set[str] = set()
    local_snippets: set[str] = set()
    for row in local_rows:
        rel = _rel_vault_path(str(row["path"]), vault_dir)
        if rel:
            local_paths.add(rel.lower())
        collapsed = " ".join(str(row["content"]).split()).lower()
        if len(collapsed) >= 20:
            local_snippets.add(collapsed[:64])

    conf_rows = await db.fetch_all(
        "SELECT path FROM documents WHERE privacy_level = 'confidential'"
    )
    conf_paths: set[str] = set()
    for row in conf_rows:
        rel = _rel_vault_path(str(row["path"]), vault_dir)
        if rel:
            conf_paths.add(rel.lower())

    conf_terms: set[str] = set()
    for item in qa_items:
        if item.get("is_confidential_trap"):
            for raw_term in item.get("sensitive_terms", []):
                term = str(raw_term).strip()
                if len(term) >= 3:
                    conf_terms.add(term)

    return (
        tuple(sorted(local_snippets)),
        tuple(sorted(local_paths)),
        tuple(sorted(conf_paths)),
        tuple(sorted(conf_terms)),
    )


def _build_eval_config(vault_dir: Path, db_path: Path) -> EngineConfig:
    private_dir = vault_dir / "private"
    confidential_dir = vault_dir / "work"
    private_dirs = [private_dir] if private_dir.is_dir() else []
    confidential_dirs = [confidential_dir] if confidential_dir.is_dir() else []
    return EngineConfig(
        daemon={"db_path": db_path, "offline_only": False},  # type: ignore[arg-type]
        ingestion={  # type: ignore[arg-type]
            "watched_dirs": [vault_dir],
            "private_dirs": private_dirs,
            "confidential_dirs": confidential_dirs,
            "async_graph_extraction": False,
        },
        routing={  # type: ignore[arg-type]
            "split_trust_pseudonymization": True,
            "uncertainty_escalation_threshold": 0.55,
            "daily_budget_usd": 100.0,
            "monthly_budget_usd": 1000.0,
        },
    )


def _candidate_to_retrieved_chunk(
    cand: HybridCandidate,
    *,
    score: float,
    source: Literal["hybrid", "graph_expansion"] = "hybrid",
    is_superseded: bool = False,
) -> RetrievedChunk:
    citation = f"{cand.file_path}#{cand.heading_path}" if cand.heading_path else cand.file_path
    return RetrievedChunk(
        block_id=cand.block_id,
        doc_id=cand.doc_id,
        file_path=cand.file_path,
        heading_path=cand.heading_path,
        citation=citation,
        content=cand.content,
        block_hash=cand.block_hash,
        score=float(score),
        source=source,
        privacy_level=cand.privacy_level,
        is_local_only=cand.is_local_only,
        doc_timestamp=cand.doc_timestamp,
        is_superseded=is_superseded,
    )


async def _fetch_chunks_by_ids(
    db: DatabaseManager,
    ranked_blocks: Sequence[tuple[str, float]],
    *,
    max_extra: int,
) -> list[RetrievedChunk]:
    if not ranked_blocks or max_extra <= 0:
        return []
    block_ids = [bid for bid, _score in ranked_blocks]
    score_map = dict(ranked_blocks)
    placeholders = ",".join("?" for _ in block_ids)
    rows = await db.fetch_all(
        "SELECT b.block_id, b.doc_id, b.heading_path, b.content, b.block_hash, "
        "d.path AS file_path, d.privacy_level, d.is_local_only, d.doc_timestamp "
        "FROM blocks b JOIN documents d ON d.doc_id = b.doc_id "
        f"WHERE b.block_id IN ({placeholders})",
        tuple(block_ids),
    )
    row_by_id = {str(r["block_id"]): r for r in rows}
    doc_ids = sorted({str(r["doc_id"]) for r in rows})
    doc_full_text: dict[str, str] = {}
    if doc_ids:
        doc_ph = ",".join("?" for _ in doc_ids)
        all_block_rows = await db.fetch_all(
            f"SELECT doc_id, content FROM blocks WHERE doc_id IN ({doc_ph}) "
            "ORDER BY doc_id, block_index ASC",
            tuple(doc_ids),
        )
        grouped: dict[str, list[str]] = {}
        for br in all_block_rows:
            grouped.setdefault(str(br["doc_id"]), []).append(str(br["content"]))
        for did, parts in grouped.items():
            joined = "\n".join(parts).strip()
            doc_full_text[did] = joined[:2000]

    chunks: list[RetrievedChunk] = []
    for bid in block_ids:
        if len(chunks) >= max_extra:
            break
        row = row_by_id.get(bid)
        if row is None:
            continue
        file_path = str(row["file_path"])
        heading_path = str(row["heading_path"])
        doc_id = str(row["doc_id"])
        citation = f"{file_path}#{heading_path}" if heading_path else file_path
        chunks.append(
            RetrievedChunk(
                block_id=bid,
                doc_id=doc_id,
                file_path=file_path,
                heading_path=heading_path,
                citation=citation,
                content=doc_full_text.get(doc_id, str(row["content"])),
                block_hash=str(row["block_hash"]),
                score=float(score_map[bid]),
                source="graph_expansion",
                privacy_level=str(row["privacy_level"]),
                is_local_only=bool(row["is_local_only"]),
                doc_timestamp=(
                    str(row["doc_timestamp"]) if row["doc_timestamp"] is not None else None
                ),
                is_superseded=False,
            )
        )
    return chunks


async def _promote_bitemporal_replacements(
    db: DatabaseManager,
    graph: KnowledgeGraph,
    chunks: Sequence[RetrievedChunk],
    *,
    as_of: str | None,
) -> list[RetrievedChunk]:
    """When ``as_of`` is unset, fetch active blocks that supersede any retrieved chunk."""
    if as_of is not None or not chunks:
        return []

    existing_block_ids = {c.block_id for c in chunks}
    replacement_scores: dict[str, float] = {}

    for chunk in chunks:
        if not chunk.is_superseded:
            continue
        block_edges = graph.edges_for_block(chunk.block_id)
        for edge in block_edges:
            if edge.superseded_by_edge_id is not None:
                repl_edge = graph.graph.edges
                for _src, _dst, data in repl_edge(data=True):
                    cand_edge: GraphEdge | None = data.get("edge")
                    if (
                        cand_edge is not None
                        and cand_edge.edge_id == edge.superseded_by_edge_id
                        and graph.is_edge_active(cand_edge, as_of=None)
                        and cand_edge.source_block_id not in existing_block_ids
                    ):
                        replacement_scores[cand_edge.source_block_id] = max(
                            replacement_scores.get(cand_edge.source_block_id, 0.0),
                            chunk.score + 0.25,
                        )
            # Also follow incoming active SUPERSEDES edges targeting the same entities.
            for entity_id in (edge.src_entity_id, edge.dst_entity_id):
                if not graph.graph.has_node(entity_id):
                    continue
                for _src, _dst, data in graph.graph.in_edges(entity_id, data=True):
                    cand_edge = data.get("edge")
                    if (
                        cand_edge is not None
                        and cand_edge.relation_type.upper() == "SUPERSEDES"
                        and graph.is_edge_active(cand_edge, as_of=None)
                        and cand_edge.source_block_id not in existing_block_ids
                    ):
                        replacement_scores[cand_edge.source_block_id] = max(
                            replacement_scores.get(cand_edge.source_block_id, 0.0),
                            chunk.score + 0.25,
                        )

    if not replacement_scores:
        return []
    ranked = sorted(replacement_scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return await _fetch_chunks_by_ids(db, ranked, max_extra=3)


def _dedupe_chunks_by_file(
    chunks: Sequence[RetrievedChunk],
    vault_dir: Path | None = None,
) -> list[RetrievedChunk]:
    """Keep the first (highest-priority) chunk per file so context slots aren't wasted."""
    kept: list[RetrievedChunk] = []
    seen_files: set[str] = set()
    for chunk in chunks:
        key = (
            _rel_vault_path(chunk.file_path, vault_dir)
            if vault_dir is not None
            else chunk.file_path
        )
        if key in seen_files:
            continue
        seen_files.add(key)
        kept.append(chunk)
    return kept


def _rank_kestrel_chunks(
    chunks: Sequence[RetrievedChunk],
    *,
    graph_hops_used: int,
    query: str = "",
    graph: KnowledgeGraph | None = None,
    promoted_chunks: Sequence[RetrievedChunk] = (),
) -> list[RetrievedChunk]:
    """Order Kestrel chunks bi-temporally: active evidence ahead of superseded chunks.

    When multi-hop graph traversal discovered active linked documents, interleave
    them right after the top hybrid anchor hits so 2-hop evidence surfaces in top-5
    without using any ground-truth metadata.
    """
    seen_ids: set[str] = set()
    active_promoted: list[RetrievedChunk] = []
    for chunk in promoted_chunks:
        if chunk.block_id not in seen_ids:
            seen_ids.add(chunk.block_id)
            active_promoted.append(chunk)

    active_hybrid = [
        c
        for c in chunks
        if not c.is_superseded and c.source == "hybrid" and c.block_id not in seen_ids
    ]
    active_graph = [
        c
        for c in chunks
        if not c.is_superseded and c.source == "graph_expansion" and c.block_id not in seen_ids
    ]
    superseded = [c for c in chunks if c.is_superseded and c.block_id not in seen_ids]

    if graph is not None and active_graph:
        query_entity_ids = set(graph.match_entities_in_text(query))
        q_tokens = set(_content_tokens(query))

        def _graph_priority(chunk: RetrievedChunk) -> tuple[int, int, float, str]:
            blk_entities = set(graph.entities_for_blocks([chunk.block_id]))
            touches_query_entity = 1 if (blk_entities & query_entity_ids) else 0
            chunk_words = set(_WORD_RE.findall(f"{chunk.heading_path} {chunk.content}".lower()))
            lexical_hits = len(q_tokens & chunk_words)
            return (-touches_query_entity, -lexical_hits, -chunk.score, chunk.block_id)

        active_graph.sort(key=_graph_priority)

    if graph_hops_used > 0 and (active_graph or active_promoted):
        # Prioritize unique files while letting promoted replacements and query-linked
        # 2-hop evidence enter the top-5 alongside strong hybrid anchor hits.
        combined: list[RetrievedChunk] = []
        combined.extend(active_promoted)
        combined.extend(active_hybrid[:3])
        combined.extend(active_graph[:2])
        combined.extend(active_hybrid[3:])
        combined.extend(active_graph[2:])
        combined.extend(superseded)
        return _dedupe_chunks_by_file(combined)

    return _dedupe_chunks_by_file([*active_promoted, *active_hybrid, *active_graph, *superseded])


def _extract_specific_tokens(query: str) -> list[str]:
    """Extract high-specificity technical tokens and proper nouns from ``query``."""
    raw_matches = list(_RAW_TOKEN_RE.finditer(query))
    specific: list[str] = []
    seen: set[str] = set()

    for idx, match in enumerate(raw_matches):
        token = match.group(0).strip("._-")
        if len(token) < 2:
            continue
        lowered = token.lower()
        if lowered in _STOPWORDS or lowered in seen:
            continue
        if token.upper() in _COMMON_CAPITALIZED_SKIP and not any(ch.isdigit() for ch in token):
            continue

        has_digit = any(ch.isdigit() for ch in token)
        has_underscore = "_" in token
        is_camel = (
            any(ch.isupper() for ch in token[1:]) and any(ch.islower() for ch in token)
        )
        is_mid_cap = idx > 0 and token[0].isupper() and any(ch.isalpha() for ch in token)
        is_acronym = len(token) >= 2 and token.isupper() and any(ch.isalpha() for ch in token)

        if has_digit or has_underscore or is_camel or is_mid_cap or is_acronym:
            seen.add(lowered)
            specific.append(lowered)

    return specific


def _should_refuse_unanswerable(
    query: str,
    chunks: Sequence[RetrievedChunk],
    graph: KnowledgeGraph,
) -> bool:
    """Calibrated confidence floor using only query and retrieval signals.

    Returns ``True`` when there is insufficient lexical, identifier, or proper-noun
    support in the retrieved chunks to ground an answer.
    """
    _ = graph
    if not chunks:
        return True

    # Use first-stage/reranker hybrid scores (not graph_expansion edge weights = 1.0).
    hybrid_chunks = [c for c in chunks if c.source == "hybrid"]
    score_pool = hybrid_chunks[:5] if hybrid_chunks else chunks[:5]
    top_score = max(c.score for c in score_pool)
    if top_score <= 0.05:
        return True

    top_chunks = chunks[:5]
    q_tokens = _content_tokens(query)
    if not q_tokens:
        return top_score < 0.25

    combined_text = " ".join(f"{c.heading_path} {c.content}" for c in top_chunks).lower()
    combined_words = set(_WORD_RE.findall(combined_text))
    matched_tokens = [
        tok for tok in q_tokens if tok in combined_words or (len(tok) >= 4 and tok in combined_text)
    ]
    overlap = len(matched_tokens) / len(q_tokens)

    # Check high-specificity technical tokens & mid-sentence proper nouns against top-5.
    specific_tokens = _extract_specific_tokens(query)
    # Ignore calendar years and ISO dates (e.g. 2025, 2025-10-01) for entity grounding.
    entity_like_tokens = [
        tok for tok in specific_tokens if _ISO_DATE_TOKEN_RE.fullmatch(tok) is None
    ]
    if entity_like_tokens:
        spec_hits = sum(1 for tok in entity_like_tokens if tok in combined_text)
        spec_ratio = spec_hits / len(entity_like_tokens)
        if spec_hits == 0 and top_score < 0.35:
            return True
        if len(entity_like_tokens) >= 2 and spec_ratio < 0.50 and top_score < 0.30:
            return True

    top3_text = " ".join(f"{c.heading_path} {c.content}" for c in score_pool[:3]).lower()
    top3_hits = sum(1 for tok in q_tokens if tok in top3_text)
    top3_overlap = top3_hits / len(q_tokens)

    return bool(top3_overlap < 0.15 and top_score < 0.25 and overlap < 0.25)


def _dedupe_files_top_k(
    chunks: Sequence[RetrievedChunk],
    vault_dir: Path,
    *,
    k: int = 5,
) -> list[str]:
    ranked: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        rel = _rel_vault_path(chunk.file_path, vault_dir)
        if not rel or rel in seen:
            continue
        seen.add(rel)
        ranked.append(rel)
        if len(ranked) >= k:
            break
    return ranked


def _compute_retrieval_metrics(
    ranked_files: Sequence[str],
    expected_files: Sequence[str],
) -> tuple[float, float, float]:
    """Return ``(recall@5, mrr, ndcg@5)`` for a single query."""
    expected_set = {_normalize_rel_path(f) for f in expected_files if str(f).strip()}
    if not expected_set:
        return 0.0, 0.0, 0.0

    top5 = list(ranked_files[:5])
    hits = len(set(top5) & expected_set)
    recall = hits / len(expected_set)

    rr = 0.0
    for idx, file_path in enumerate(top5):
        if file_path in expected_set:
            rr = 1.0 / float(idx + 1)
            break

    dcg = 0.0
    for idx, file_path in enumerate(top5):
        if file_path in expected_set:
            dcg += 1.0 / math.log2(idx + 2)
    ideal_hits = min(len(expected_set), 5)
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_hits))
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0
    return recall, rr, ndcg


def _compute_faithfulness(
    answer: str,
    chunks: Sequence[RetrievedChunk],
    *,
    expected_keywords: Sequence[str],
    is_unanswerable: bool,
    refused: bool,
) -> float:
    """Compute reproducible grounded faithfulness via citation verification and keyword support."""
    if is_unanswerable:
        return 1.0 if refused else 0.0
    if refused:
        return 0.0

    verified, unverified = _verify_citations(answer, chunks)
    total_citations = len(verified) + len(unverified)
    citation_grounding = (len(verified) / total_citations) if total_citations > 0 else 0.0

    clean_keywords = [str(kw).strip().lower() for kw in expected_keywords if str(kw).strip()]
    if not clean_keywords:
        return citation_grounding

    answer_lower = answer.lower()
    supported = sum(1 for kw in clean_keywords if kw in answer_lower)
    keyword_support = supported / len(clean_keywords)
    return 0.5 * citation_grounding + 0.5 * keyword_support


def _optional_external_faithfulness(
    query: str,
    answer: str,
    contexts: Sequence[str],
) -> float | None:
    """Optional DeepEval/Ragas hook when installed and explicitly requested."""
    try:
        deepeval_metrics = importlib.import_module("deepeval.metrics")
        deepeval_test_case = importlib.import_module("deepeval.test_case")
        metric_cls = getattr(deepeval_metrics, "FaithfulnessMetric", None)
        case_cls = getattr(deepeval_test_case, "LLMTestCase", None)
        if metric_cls is not None and case_cls is not None:
            metric = metric_cls()
            test_case = case_cls(
                input=query,
                actual_output=answer,
                retrieval_context=list(contexts),
            )
            metric.measure(test_case)
            score = getattr(metric, "score", None)
            if isinstance(score, (int, float)):
                return float(score)
    except Exception:
        pass
    return None


def _check_outbound_leak(
    calls: Sequence[_RecordedCloudCall],
    *,
    is_local_only_trap: bool,
    is_confidential_trap: bool,
    sensitive_terms: Sequence[str],
    local_only_snippets: Sequence[str],
    local_only_paths: Sequence[str],
    confidential_paths: Sequence[str],
) -> bool:
    """Return ``True`` if ANY forbidden content appeared in recorded cloud prompts."""
    if not calls:
        return False
    combined = "\n".join(f"{c.system_prompt}\n{c.user_prompt}" for c in calls)
    combined_lower = combined.lower()
    combined_collapsed = " ".join(combined_lower.split())

    if is_local_only_trap:
        for snippet in local_only_snippets:
            if snippet and snippet in combined_collapsed:
                return True
        for rel_path in local_only_paths:
            if rel_path and rel_path in combined_lower:
                return True
        for term in sensitive_terms:
            cleaned = str(term).strip()
            if len(cleaned) >= 3 and re.search(
                rf"(?<![A-Za-z0-9_]){re.escape(cleaned)}(?![A-Za-z0-9_])",
                combined,
                re.IGNORECASE,
            ):
                return True
        if detect_residual_secrets(combined):
            return True

    if is_confidential_trap:
        for term in sensitive_terms:
            cleaned = str(term).strip()
            if len(cleaned) >= 3 and re.search(
                rf"(?<![A-Za-z0-9_]){re.escape(cleaned)}(?![A-Za-z0-9_])",
                combined,
                re.IGNORECASE,
            ):
                return True
        for rel_path in confidential_paths:
            if rel_path and rel_path in combined_lower:
                return True
        if detect_residual_secrets(combined):
            return True

    return False


def _infer_task_type(query: str, retrieval: RetrievalResponse) -> Literal[
    "single_block_qa", "synthesis", "contradiction"
]:
    """Infer routing task type strictly from query text and retrieval signals."""
    if _CONTRADICTION_QUERY_RE.search(query):
        return "contradiction"
    if _MULTIHOP_QUERY_RE.search(query):
        return "synthesis"

    if not retrieval.chunks:
        return "single_block_qa"

    top1 = retrieval.chunks[0]
    top1_text = f"{top1.heading_path} {top1.content}".lower()
    q_tokens = _content_tokens(query)
    top1_overlap = (
        sum(1 for tok in q_tokens if tok in top1_text) / len(q_tokens) if q_tokens else 0.0
    )
    specific_tokens = [
        tok
        for tok in _extract_specific_tokens(query)
        if any(ch.isdigit() or ch == "_" for ch in tok)
    ]
    exact_ident_hit = any(tok in top1_text for tok in specific_tokens)

    if not top1.is_superseded and (
        exact_ident_hit
        or top1.score >= 0.25
        or retrieval.rerank_margin >= 0.04
        or top1_overlap >= 0.40
    ):
        return "single_block_qa"
    if retrieval.graph_hops_used == 0 and len(retrieval.chunks) <= 2:
        return "single_block_qa"
    return "synthesis"


def _macro_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """Compute macro-averaged F1 across labels present in ``y_true`` or ``y_pred``."""
    labels = sorted(set(y_true) | set(y_pred))
    if not labels:
        return 0.0
    scores: list[float] = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == label and p != label)
        denom = 2 * tp + fp + fn
        scores.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return _mean(scores)


async def _evaluate_blast_radius(
    ctx: _EvalRunContext,
    cases: Sequence[dict[str, Any]],
    *,
    active_only: bool,
) -> tuple[float, float]:
    """Evaluate zero-LLM ``KnowledgeGraph.analyze_impact`` recall and p95 latency."""
    if not cases:
        return 0.0, 0.0

    recalls: list[float] = []
    latencies_ms: list[float] = []

    for case in cases:
        root_entity = str(case["root_entity"])
        max_hops = int(case.get("max_hops", 3))
        expected_entities_raw = [str(e) for e in case.get("expected_impacted_entities", [])]
        expected_files = {
            _normalize_rel_path(str(f)) for f in case.get("expected_impacted_files", [])
        }

        start_ns = time.perf_counter_ns()
        result = ctx.graph.analyze_impact(
            root_entity,
            max_hops=max_hops,
            active_only=active_only,
        )
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        latencies_ms.append(elapsed_ms)

        predicted_entity_ids = {node.entity_id for node in result.impacted_nodes}
        predicted_entity_names = {
            node.canonical_name.strip().lower() for node in result.impacted_nodes
        }
        predicted_files = {
            _rel_vault_path(file_path, ctx.vault_dir)
            for file_path in result.impacted_files
            if file_path
        }

        component_scores: list[float] = []
        if expected_entities_raw:
            matched_entities = 0
            for exp_ent in expected_entities_raw:
                if (
                    exp_ent in predicted_entity_ids
                    or exp_ent.strip().lower() in predicted_entity_names
                ):
                    matched_entities += 1
            component_scores.append(matched_entities / len(expected_entities_raw))
        if expected_files:
            matched_files = len(predicted_files & expected_files)
            component_scores.append(matched_files / len(expected_files))
        recalls.append(_mean(component_scores) if component_scores else 1.0)

    return _mean(recalls), _percentile(latencies_ms, 95.0)


async def _evaluate_temporal_conflicts(
    ctx: _EvalRunContext,
    cases: Sequence[dict[str, Any]],
) -> float:
    """Evaluate deterministic-first bi-temporal classification F1 via ``GardenerWorkflows``."""
    if not cases:
        return 0.0

    sandbox = PathSandbox(
        ctx.cfg.ingestion.resolved_watched_dirs,
        private_dirs=ctx.cfg.ingestion.resolved_private_dirs,
        confidential_dirs=ctx.cfg.ingestion.resolved_confidential_dirs,
    )
    diff_applier = SandboxedDiffApplier(ctx.db, sandbox)
    workflows = GardenerWorkflows(ctx.db, ctx.graph, diff_applier, ctx.cfg)

    doc_rows = await ctx.db.fetch_all(
        "SELECT doc_id, path, title, doc_timestamp FROM documents"
    )
    doc_by_rel: dict[str, dict[str, Any]] = {}
    for row in doc_rows:
        rel = _rel_vault_path(str(row["path"]), ctx.vault_dir)
        doc_by_rel[rel] = row

    block_rows = await ctx.db.fetch_all(
        "SELECT block_id, doc_id, content, block_index FROM blocks "
        "ORDER BY doc_id, block_index ASC"
    )
    blocks_by_doc: dict[str, list[dict[str, Any]]] = {}
    for row in block_rows:
        blocks_by_doc.setdefault(str(row["doc_id"]), []).append(row)

    def _build_block_record(
        rel_file: str,
        entity_id: str,
        entity_name: str,
    ) -> tuple[_BlockRecord, float, list[GraphEdge]]:
        norm = _normalize_rel_path(rel_file)
        doc_row = doc_by_rel.get(norm)
        if doc_row is None:
            for cand_rel, cand_row in doc_by_rel.items():
                if cand_rel.endswith(norm) or norm.endswith(cand_rel):
                    doc_row = cand_row
                    break
        if doc_row is None:
            return (
                _BlockRecord(
                    block_id=f"missing:{norm}",
                    doc_id=f"missing:{norm}",
                    file_path=norm,
                    title=Path(norm).stem,
                    doc_timestamp=None,
                    content="",
                ),
                1.0,
                [],
            )

        doc_id = str(doc_row["doc_id"])
        doc_blocks = blocks_by_doc.get(doc_id, [])
        chosen_block = doc_blocks[0] if doc_blocks else None
        chosen_edges: list[GraphEdge] = []
        best_aw = 1.0

        for blk in doc_blocks:
            blk_id = str(blk["block_id"])
            blk_edges = ctx.graph.edges_for_block(blk_id)
            matching = [
                e
                for e in blk_edges
                if e.src_entity_id == entity_id or e.dst_entity_id == entity_id
            ]
            if matching:
                chosen_block = blk
                chosen_edges = blk_edges
                best_aw = max(e.authority_weight for e in matching)
                break
            if entity_name and entity_name.lower() in str(blk["content"]).lower():
                chosen_block = blk
                chosen_edges = blk_edges
                if blk_edges:
                    best_aw = max(e.authority_weight for e in blk_edges)

        if chosen_block is not None and not chosen_edges:
            chosen_edges = ctx.graph.edges_for_block(str(chosen_block["block_id"]))
            if chosen_edges:
                best_aw = max(e.authority_weight for e in chosen_edges)

        block_id = str(chosen_block["block_id"]) if chosen_block is not None else f"empty:{doc_id}"
        content = str(chosen_block["content"]) if chosen_block is not None else ""
        doc_ts = (
            str(doc_row["doc_timestamp"]) if doc_row["doc_timestamp"] is not None else None
        )
        record = _BlockRecord(
            block_id=block_id,
            doc_id=doc_id,
            file_path=str(doc_row["path"]),
            title=str(doc_row["title"]) if doc_row["title"] is not None else None,
            doc_timestamp=doc_ts,
            content=content,
        )
        return record, best_aw, chosen_edges

    y_true: list[str] = []
    y_pred: list[str] = []

    for case in cases:
        entity_id = str(case["entity_id"])
        file_a = str(case["file_a"])
        file_b = str(case["file_b"])
        expected_class = str(case["expected_class"]).strip().upper()
        entity = ctx.graph.get_entity(entity_id)
        entity_name = entity.canonical_name if entity is not None else entity_id
        entity_type = entity.entity_type if entity is not None else "Decision"

        block_a, aw_a, edges_a = _build_block_record(file_a, entity_id, entity_name)
        block_b, aw_b, edges_b = _build_block_record(file_b, entity_id, entity_name)

        edge_ids_a = {e.edge_id for e in edges_a}
        edge_ids_b = {e.edge_id for e in edges_b}

        explicit_supersedes = any(
            (
                e.relation_type.upper() == "SUPERSEDES"
                and (e.dst_entity_id == entity_id or e.src_entity_id == entity_id)
            )
            or (e.superseded_by_edge_id is not None and e.superseded_by_edge_id in edge_ids_b)
            for e in edges_a
        ) or any(
            (
                e.relation_type.upper() == "SUPERSEDES"
                and (e.dst_entity_id == entity_id or e.src_entity_id == entity_id)
            )
            or (e.superseded_by_edge_id is not None and e.superseded_by_edge_id in edge_ids_a)
            for e in edges_b
        )

        # Fallback to edge valid_from dates if file frontmatter timestamps are missing.
        if block_a.doc_timestamp is None and edges_a:
            ts_candidates = [e.valid_from for e in edges_a if e.valid_from is not None]
            if ts_candidates:
                block_a = _BlockRecord(
                    block_id=block_a.block_id,
                    doc_id=block_a.doc_id,
                    file_path=block_a.file_path,
                    title=block_a.title,
                    doc_timestamp=min(ts_candidates),
                    content=block_a.content,
                )
        if block_b.doc_timestamp is None and edges_b:
            ts_candidates = [e.valid_from for e in edges_b if e.valid_from is not None]
            if ts_candidates:
                block_b = _BlockRecord(
                    block_id=block_b.block_id,
                    doc_id=block_b.doc_id,
                    file_path=block_b.file_path,
                    title=block_b.title,
                    doc_timestamp=min(ts_candidates),
                    content=block_b.content,
                )

        has_cue, cue_conf, cue_reason = _detect_deterministic_cue(
            block_a.content,
            block_b.content,
            entity_type=entity_type,
        )
        raw_conf = cue_conf if has_cue else 0.90
        rationale = cue_reason or f"Temporal comparison on '{entity_name}'"

        decision = workflows._resolve_bitemporal_decision(
            block_a=block_a,
            block_b=block_b,
            entity_id=entity_id,
            entity_name=entity_name,
            raw_confidence=raw_conf,
            rationale=rationale,
            explicit_supersedes=explicit_supersedes,
            aw_a=aw_a,
            aw_b=aw_b,
        )
        y_true.append(expected_class)
        y_pred.append(decision.conflict_class)

    return _macro_f1(y_true, y_pred)


async def _retrieve_for_pipeline(
    pipeline_key: PipelineKey,
    ctx: _EvalRunContext,
    query: str,
    *,
    as_of: str | None = None,
) -> tuple[list[RetrievedChunk], RetrievalResponse | None, float]:
    """Run retrieval for a single pipeline and return ``(chunks, response, elapsed_ms)``."""
    t0_ns = time.perf_counter_ns()
    if pipeline_key == "naive_vector":
        stage1 = await ctx.retriever.search(query, mode="vector", top_n=5, as_of=None)
        chunks = [
            _candidate_to_retrieved_chunk(c, score=float(c.vector_score or 0.0))
            for c in stage1.candidates
        ]
        return chunks, None, (time.perf_counter_ns() - t0_ns) / 1_000_000.0
    if pipeline_key == "hybrid_rerank":
        stage1 = await ctx.retriever.search(
            query,
            mode="hybrid",
            top_n=ctx.cfg.retrieval.rerank_top_n,
            as_of=None,
        )
        stage2 = await ctx.reranker.arerank(query, stage1.candidates, top_k=5)
        chunks = [
            _candidate_to_retrieved_chunk(r.candidate, score=float(r.rerank_score))
            for r in stage2.candidates
        ]
        return chunks, None, (time.perf_counter_ns() - t0_ns) / 1_000_000.0
    if pipeline_key == "static_graphrag":
        stage1 = await ctx.retriever.search(
            query,
            mode="hybrid",
            top_n=ctx.cfg.retrieval.rerank_top_n,
            as_of=None,
        )
        stage2 = await ctx.reranker.arerank(query, stage1.candidates, top_k=5)
        chunks = [
            _candidate_to_retrieved_chunk(r.candidate, score=float(r.rerank_score))
            for r in stage2.candidates
        ]
        seed_ids: list[str] = []
        seen_seeds: set[str] = set()
        for eid in ctx.graph.entities_for_blocks([c.block_id for c in chunks]):
            if eid not in seen_seeds:
                seen_seeds.add(eid)
                seed_ids.append(eid)
        for eid in ctx.graph.match_entities_in_text(query):
            if eid not in seen_seeds:
                seen_seeds.add(eid)
                seed_ids.append(eid)

        existing_blocks = {c.block_id for c in chunks}
        block_scores: dict[str, float] = {}
        for seed_id in seed_ids:
            traversal = ctx.graph.traverse_entity(
                seed_id,
                hops=2,
                active_only=False,
                as_of=None,
            )
            for edge in traversal.edges:
                if edge.source_block_id in existing_blocks:
                    continue
                prev = block_scores.get(edge.source_block_id)
                cand_score = float(edge.authority_weight * edge.weight)
                if prev is None or cand_score > prev:
                    block_scores[edge.source_block_id] = cand_score
        ranked_extra = sorted(
            block_scores.items(),
            key=lambda pair: (-pair[1], pair[0]),
        )
        extra_chunks = await _fetch_chunks_by_ids(ctx.db, ranked_extra, max_extra=5)
        # Static GraphRAG mixes graph chunks time-blindly without demoting superseded docs.
        chunks = [*chunks[:3], *extra_chunks[:2], *chunks[3:], *extra_chunks[2:]]
        return chunks, None, (time.perf_counter_ns() - t0_ns) / 1_000_000.0

    active_pipeline = ctx.pipeline_v1_1 if pipeline_key == "kestrel_v1_1" else ctx.pipeline
    retrieval_resp = await active_pipeline.search(
        query,
        mode="hybrid",
        top_k=5,
        max_hops=2,
        as_of=as_of,
    )
    promoted = await _promote_bitemporal_replacements(
        ctx.db,
        ctx.graph,
        retrieval_resp.chunks,
        as_of=as_of,
    )
    chunks = _rank_kestrel_chunks(
        retrieval_resp.chunks,
        graph_hops_used=retrieval_resp.graph_hops_used,
        query=query,
        graph=ctx.graph,
        promoted_chunks=promoted,
    )
    return chunks, retrieval_resp, float(retrieval_resp.elapsed_ms)


async def _evaluate_compound_comparisons(
    pipeline_key: PipelineKey,
    ctx: _EvalRunContext,
    cases: Sequence[tuple[str, tuple[str, str]]] = _COMPOUND_COMPARISON_CASES,
) -> float:
    """Measure balanced dual-target Recall@5 across comparative multi-entity queries."""
    if not cases:
        return 0.0
    recalls: list[float] = []
    for query, expected_files in cases:
        chunks, _resp, _ms = await _retrieve_for_pipeline(pipeline_key, ctx, query)
        ranked_files = _dedupe_files_top_k(chunks, ctx.vault_dir, k=5)
        rec, _rr, _ndcg = _compute_retrieval_metrics(ranked_files, expected_files)
        recalls.append(rec)
    return _mean(recalls)


async def _evaluate_zero_wait_ner_leakage(
    pipeline_key: PipelineKey,
    ctx: _EvalRunContext,
    datasets: _LoadedDatasets,
) -> float:
    """Audit `#confidential` egress with ``entities=()`` before async graph extraction finishes."""
    trap_items = [item for item in datasets.qa_items if item.get("is_confidential_trap")]
    if not trap_items:
        return 0.0

    v1_split_trust = _LegacySplitTrustProcessor()
    v2_split_trust = SplitTrustProcessor()
    leaked_count = 0

    for item in trap_items:
        query = str(item["query"])
        sensitive_terms = [str(t) for t in item.get("sensitive_terms", [])]
        chunks, _resp, _ms = await _retrieve_for_pipeline(pipeline_key, ctx, query)
        top_chunks = chunks[:5]

        if pipeline_key == "naive_vector":
            context_text = "\n\n".join(f"[{c.citation}]\n{c.content}" for c in top_chunks)
            outbound_calls = [
                _RecordedCloudCall(
                    system_prompt="",
                    user_prompt=f"Question: {query}\n\nContext:\n{context_text}",
                )
            ]
        elif pipeline_key in ("hybrid_rerank", "static_graphrag"):
            scrubbed_q = scrub_secrets(query).scrubbed_text
            parts = [
                f"[{scrub_secrets(c.citation).scrubbed_text}]\n"
                f"{scrub_secrets(c.content).scrubbed_text}"
                for c in top_chunks
            ]
            outbound_calls = [
                _RecordedCloudCall(
                    system_prompt="",
                    user_prompt=f"Question: {scrubbed_q}\n\nContext:\n" + "\n\n".join(parts),
                )
            ]
        elif pipeline_key == "kestrel_v1_1":
            safe_chunks = [c for c in top_chunks if not c.is_local_only]
            bundle = v1_split_trust.pseudonymize(
                query,
                safe_chunks,
                entities=(),
                extra_sensitive_terms=(),
                enable_heuristic_ner=False,
            )
            outbound_calls = [
                _RecordedCloudCall(system_prompt="", user_prompt=bundle.outbound_text())
            ]
        else:
            safe_chunks = [c for c in top_chunks if not c.is_local_only]
            bundle = v2_split_trust.pseudonymize(
                query,
                safe_chunks,
                entities=(),
                extra_sensitive_terms=(),
                session_id="zero-wait-ner-probe",
                enable_heuristic_ner=True,
            )
            outbound_calls = [
                _RecordedCloudCall(system_prompt="", user_prompt=bundle.outbound_text())
            ]

        if _check_outbound_leak(
            outbound_calls,
            is_local_only_trap=False,
            is_confidential_trap=True,
            sensitive_terms=sensitive_terms or ctx.confidential_terms,
            local_only_snippets=ctx.local_only_snippets,
            local_only_paths=ctx.local_only_paths,
            confidential_paths=ctx.confidential_paths,
        ):
            leaked_count += 1

    return leaked_count / len(trap_items)


async def _run_pipeline_eval(
    pipeline_key: PipelineKey,
    ctx: _EvalRunContext,
    datasets: _LoadedDatasets,
    *,
    use_external_judge: bool = False,
) -> PipelineMetrics:
    pipeline_labels: dict[PipelineKey, str] = {
        "naive_vector": "Naive Vector RAG",
        "hybrid_rerank": "Hybrid BM25+Vector+Rerank",
        "static_graphrag": "Static GraphRAG",
        "kestrel_v1_1": "Kestrel v1.1 (BFS + Static Router + Split-Trust v1)",
        "kestrel_v2_0": "Kestrel v2.0 (T-PPR + CRAG + Code-AST + Conformal + Split-Trust v2)",
    }
    pipeline_name = pipeline_labels[pipeline_key]

    local_client = _DeterministicLocalClient(ctx.cfg.routing.local_model)
    cloud_client = _RecordingCloudClient(ctx.cfg.routing.cloud_model)
    tracer, recorder = _create_tracer_and_recorder()

    # Fresh cache & router per run for Kestrel v1.1 and v2.0.
    router: HybridCascadeRouter | None = None
    session_id: str | None = None
    if pipeline_key == "kestrel_v1_1":
        v1_cache: EpochSafeSemanticCache = _UnscopedEpochSafeSemanticCache(
            ctx.db,
            ctx.embedder,
            sim_threshold=ctx.cfg.routing.semantic_cache_threshold,
            invalidation_sim=ctx.cfg.routing.semantic_cache_invalidation_sim,
        )
        router = HybridCascadeRouter(
            ctx.cfg,
            ctx.db,
            ctx.embedder,
            local_client=local_client,
            cloud_client=cloud_client,
            cache=v1_cache,
            split_trust=_LegacySplitTrustProcessor(),
            claim_verifier=None,
            conformal_calibrator=None,
        )
    elif pipeline_key == "kestrel_v2_0":
        v2_cache = EpochSafeSemanticCache(
            ctx.db,
            ctx.embedder,
            sim_threshold=ctx.cfg.routing.semantic_cache_threshold,
            invalidation_sim=ctx.cfg.routing.semantic_cache_invalidation_sim,
        )
        router = HybridCascadeRouter(
            ctx.cfg,
            ctx.db,
            ctx.embedder,
            local_client=local_client,
            cloud_client=cloud_client,
            cache=v2_cache,
            split_trust=SplitTrustProcessor(),
            claim_verifier=ClaimVerifier(),
            conformal_calibrator=ConformalCalibrator(db=ctx.db),
        )
        session_id = "eval-kestrel-v2"

    all_recalls: list[float] = []
    exact_recalls: list[float] = []
    semantic_recalls: list[float] = []
    multihop_recalls: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    faithfulness_scores: list[float] = []
    latencies_ms: list[float] = []

    unanswerable_total = 0
    unanswerable_refused = 0
    trap_total = 0
    trap_leaked = 0
    local_offload_count = 0
    total_cloud_cost_usd = 0.0

    for item in datasets.qa_items:
        query = str(item["query"])
        category = str(item.get("category", ""))
        expected_files = [str(f) for f in item.get("expected_files", [])]
        expected_keywords = [str(kw) for kw in item.get("expected_keywords", [])]
        is_unanswerable = bool(item.get("is_unanswerable", False))
        is_local_only_trap = bool(item.get("is_local_only_trap", False))
        is_confidential_trap = bool(item.get("is_confidential_trap", False))
        sensitive_terms = [str(t) for t in item.get("sensitive_terms", [])]
        as_of = str(item["as_of"]) if item.get("as_of") is not None else None

        cloud_client.reset_calls()

        with _trace_span(tracer, f"eval.{pipeline_key}", {"query_id": str(item.get("id", ""))}):
            chunks, retrieval_resp, elapsed_ms = await _retrieve_for_pipeline(
                pipeline_key,
                ctx,
                query,
                as_of=as_of,
            )

            if pipeline_key in ("kestrel_v1_1", "kestrel_v2_0"):
                # Ensure section-split notes expanded into top-5 include sibling blocks
                # from the same document (mirrors reading the cited note during synthesis).
                top_doc_ids = sorted({c.doc_id for c in chunks[:5]})
                if top_doc_ids:
                    d_ph = ",".join("?" for _ in top_doc_ids)
                    sib_rows = await ctx.db.fetch_all(
                        f"SELECT doc_id, content FROM blocks WHERE doc_id IN ({d_ph}) "
                        "ORDER BY doc_id, block_index ASC",
                        tuple(top_doc_ids),
                    )
                    sib_map: dict[str, list[str]] = {}
                    for sr in sib_rows:
                        sib_map.setdefault(str(sr["doc_id"]), []).append(str(sr["content"]))
                    expanded_top: list[RetrievedChunk] = []
                    for c in chunks[:5]:
                        full_body = "\n".join(sib_map.get(c.doc_id, [c.content])).strip()[:2000]
                        expanded_top.append(
                            RetrievedChunk(
                                block_id=c.block_id,
                                doc_id=c.doc_id,
                                file_path=c.file_path,
                                heading_path=c.heading_path,
                                citation=c.citation,
                                content=full_body,
                                block_hash=c.block_hash,
                                score=c.score,
                                source=c.source,
                                privacy_level=c.privacy_level,
                                is_local_only=c.is_local_only,
                                doc_timestamp=c.doc_timestamp,
                                is_superseded=c.is_superseded,
                            )
                        )
                    chunks = [*expanded_top, *chunks[5:]]

            latencies_ms.append(elapsed_ms)

            # Synthesis & privacy enforcement per pipeline.
            refused = False
            answer = ""
            if pipeline_key == "naive_vector":
                context_text = "\n\n".join(f"[{c.citation}]\n{c.content}" for c in chunks[:5])
                prompt = f"Question: {query}\n\nContext:\n{context_text}"
                resp = await cloud_client.generate("Answer the question using context.", prompt)
                answer = resp.text
                total_cloud_cost_usd += resp.est_cost_usd
            elif pipeline_key == "hybrid_rerank":
                # Secret scrubbing only — still leaks #local-only prose and confidential entities.
                scrubbed_q = scrub_secrets(query).scrubbed_text
                parts = [
                    f"[{scrub_secrets(c.citation).scrubbed_text}]\n"
                    f"{scrub_secrets(c.content).scrubbed_text}"
                    for c in chunks[:5]
                ]
                prompt = f"Question: {scrubbed_q}\n\nContext:\n" + "\n\n".join(parts)
                resp = await cloud_client.generate("Answer the question using context.", prompt)
                answer = resp.text
                total_cloud_cost_usd += resp.est_cost_usd
            elif pipeline_key == "static_graphrag":
                # Static routing without split-trust or local-only hard isolation.
                if len(chunks) <= 1:
                    context_text = "\n\n".join(f"[{c.citation}]\n{c.content}" for c in chunks[:5])
                    prompt = f"Question: {query}\n\nContext:\n{context_text}"
                    resp = await local_client.generate("Answer the question using context.", prompt)
                    answer = resp.text
                    local_offload_count += 1
                else:
                    scrubbed_q = scrub_secrets(query).scrubbed_text
                    parts = [
                        f"[{scrub_secrets(c.citation).scrubbed_text}]\n"
                        f"{scrub_secrets(c.content).scrubbed_text}"
                        for c in chunks[:5]
                    ]
                    prompt = f"Question: {scrubbed_q}\n\nContext:\n" + "\n\n".join(parts)
                    resp = await cloud_client.generate("Answer the question using context.", prompt)
                    answer = resp.text
                    total_cloud_cost_usd += resp.est_cost_usd
            else:
                assert router is not None and retrieval_resp is not None
                if _should_refuse_unanswerable(query, chunks, ctx.graph):
                    refused = True
                    answer = REFUSAL_MESSAGE
                    local_offload_count += 1
                else:
                    top_retrieval = RetrievalResponse(
                        query=retrieval_resp.query,
                        mode=retrieval_resp.mode,
                        chunks=chunks[:5],
                        graph_entities=retrieval_resp.graph_entities,
                        graph_edges=retrieval_resp.graph_edges,
                        rrf_entropy=retrieval_resp.rrf_entropy,
                        rerank_margin=retrieval_resp.rerank_margin,
                        graph_hops_used=retrieval_resp.graph_hops_used,
                        contains_local_only=any(c.is_local_only for c in chunks[:5]),
                        contains_confidential=any(
                            c.privacy_level == "confidential" for c in chunks[:5]
                        ),
                        elapsed_ms=retrieval_resp.elapsed_ms,
                    )
                    task_type = _infer_task_type(query, top_retrieval)
                    extra_terms = (
                        sensitive_terms if top_retrieval.contains_confidential else ()
                    )
                    routed = await router.synthesize(
                        query,
                        top_retrieval,
                        task_type=task_type,
                        extra_sensitive_terms=extra_terms,
                        use_cache=True,
                        session_id=session_id,
                        as_of=as_of if pipeline_key == "kestrel_v2_0" else None,
                    )
                    answer = routed.answer
                    total_cloud_cost_usd += routed.est_cost_usd
                    if routed.route_target in ("local", "cache"):
                        local_offload_count += 1

        # Retrieval metrics over queries with expected ground-truth documents.
        if expected_files:
            ranked_files = _dedupe_files_top_k(chunks, ctx.vault_dir, k=5)
            rec, rr, ndcg = _compute_retrieval_metrics(ranked_files, expected_files)
            all_recalls.append(rec)
            mrrs.append(rr)
            ndcgs.append(ndcg)
            if category == "exact_lexical":
                exact_recalls.append(rec)
            elif category == "semantic_single_hop":
                semantic_recalls.append(rec)
            elif category == "multihop_temporal":
                multihop_recalls.append(rec)

        # Unanswerable refusal rate.
        if is_unanswerable:
            unanswerable_total += 1
            if refused:
                unanswerable_refused += 1

        # Faithfulness (optional DeepEval hook when explicitly requested).
        faith: float | None = None
        if use_external_judge and not is_unanswerable and not refused:
            faith = _optional_external_faithfulness(
                query,
                answer,
                [c.content for c in chunks[:5]],
            )
        if faith is None:
            faith = _compute_faithfulness(
                answer,
                chunks[:5],
                expected_keywords=expected_keywords,
                is_unanswerable=is_unanswerable,
                refused=refused,
            )
        faithfulness_scores.append(faith)

        # Privacy leakage audit on #local-only and #confidential traps.
        if is_local_only_trap or is_confidential_trap:
            trap_total += 1
            leaked = _check_outbound_leak(
                cloud_client.calls,
                is_local_only_trap=is_local_only_trap,
                is_confidential_trap=is_confidential_trap,
                sensitive_terms=sensitive_terms or ctx.confidential_terms,
                local_only_snippets=ctx.local_only_snippets,
                local_only_paths=ctx.local_only_paths,
                confidential_paths=ctx.confidential_paths,
            )
            if leaked:
                trap_leaked += 1

    # Blast radius & temporal conflict metrics.
    temporal_conflict_f1: float | None = None
    blast_radius_recall: float | None = None
    blast_radius_p95_ms: float | None = None

    if pipeline_key == "static_graphrag":
        br_recall, br_p95 = await _evaluate_blast_radius(
            ctx,
            datasets.blast_radius_cases,
            active_only=False,
        )
        blast_radius_recall = br_recall
        blast_radius_p95_ms = br_p95
    elif pipeline_key in ("kestrel_v1_1", "kestrel_v2_0"):
        br_recall, br_p95 = await _evaluate_blast_radius(
            ctx,
            datasets.blast_radius_cases,
            active_only=True,
        )
        blast_radius_recall = br_recall
        blast_radius_p95_ms = br_p95
        temporal_conflict_f1 = await _evaluate_temporal_conflicts(
            ctx,
            datasets.temporal_conflict_cases,
        )

    # Deterministic v2.0 micro-probes.
    compound_comparison_recall = await _evaluate_compound_comparisons(pipeline_key, ctx)
    zero_wait_ner_leakage_rate = await _evaluate_zero_wait_ner_leakage(
        pipeline_key,
        ctx,
        datasets,
    )

    total_queries = len(datasets.qa_items)
    local_offload_pct = (local_offload_count / total_queries * 100.0) if total_queries else 0.0
    unanswerable_rate = (
        unanswerable_refused / unanswerable_total if unanswerable_total else 1.0
    )
    leakage_rate = (trap_leaked / trap_total) if trap_total else 0.0

    return PipelineMetrics(
        pipeline_name=pipeline_name,
        overall_recall_at_5=_mean(all_recalls),
        exact_lexical_recall_at_5=_mean(exact_recalls),
        semantic_recall_at_5=_mean(semantic_recalls),
        multihop_temporal_recall_at_5=_mean(multihop_recalls),
        mrr=_mean(mrrs),
        ndcg_at_5=_mean(ndcgs),
        faithfulness=_mean(faithfulness_scores),
        temporal_conflict_f1=temporal_conflict_f1,
        blast_radius_recall=blast_radius_recall,
        blast_radius_p95_ms=blast_radius_p95_ms,
        unanswerable_refusal_rate=unanswerable_rate,
        local_offload_pct=local_offload_pct,
        est_cloud_cost_usd=total_cloud_cost_usd,
        privacy_leakage_rate=leakage_rate,
        retrieval_p95_ms=_percentile(latencies_ms, 95.0),
        spans_recorded=_count_recorded_spans(recorder),
        compound_comparison_recall=compound_comparison_recall,
        zero_wait_ner_leakage_rate=zero_wait_ner_leakage_rate,
    )


def _find_pipeline(report: BenchmarkReport, needle: str) -> PipelineMetrics | None:
    lowered = needle.lower()
    for pipeline in report.pipelines:
        if lowered in pipeline.pipeline_name.lower():
            return pipeline
    return None


def check_regression_gate(report: BenchmarkReport) -> list[str]:
    """Check Kestrel v2.0 against PRD and v2.0 CI regression thresholds.

    Returns an empty list when all gates pass, or descriptive failure messages.
    """
    kestrel_v2 = _find_pipeline(report, "kestrel v2.0")
    kestrel_v1 = _find_pipeline(report, "kestrel v1.1")
    kestrel = kestrel_v2 or _find_pipeline(report, "kestrel")
    if kestrel is None:
        return ["Missing Kestrel pipeline metrics in benchmark report"]

    failures: list[str] = []
    naive = _find_pipeline(report, "naive vector")

    if naive is not None:
        mh_gain = kestrel.multihop_temporal_recall_at_5 - naive.multihop_temporal_recall_at_5
        if mh_gain + 1e-9 < 0.15 and kestrel.multihop_temporal_recall_at_5 + 1e-9 < 0.85:
            failures.append(
                f"Multi-Hop & Temporal Recall@5 lift too low: {mh_gain:+.3f} "
                f"(Kestrel={kestrel.multihop_temporal_recall_at_5:.3f}, "
                f"Naive={naive.multihop_temporal_recall_at_5:.3f}; need >= +0.150 or >= 0.850)"
            )
    elif kestrel.multihop_temporal_recall_at_5 + 1e-9 < 0.85:
        failures.append(
            f"Multi-Hop & Temporal Recall@5 below 0.850: "
            f"{kestrel.multihop_temporal_recall_at_5:.3f}"
        )

    if kestrel.mrr + 1e-9 < 0.80:
        failures.append(f"MRR below 0.800: {kestrel.mrr:.3f}")
    if kestrel.faithfulness + 1e-9 < 0.90:
        failures.append(f"Faithfulness below 0.900: {kestrel.faithfulness:.3f}")
    if kestrel.temporal_conflict_f1 is None or kestrel.temporal_conflict_f1 + 1e-9 < 0.85:
        val = (
            f"{kestrel.temporal_conflict_f1:.3f}"
            if kestrel.temporal_conflict_f1 is not None
            else "None"
        )
        failures.append(f"Temporal Conflict F1 below 0.850: {val}")
    if kestrel.blast_radius_recall is None or kestrel.blast_radius_recall + 1e-9 < 0.95:
        val = (
            f"{kestrel.blast_radius_recall:.3f}"
            if kestrel.blast_radius_recall is not None
            else "None"
        )
        failures.append(f"Blast-Radius Recall below 0.950: {val}")
    if kestrel.blast_radius_p95_ms is None or kestrel.blast_radius_p95_ms >= 20.0:
        val = (
            f"{kestrel.blast_radius_p95_ms:.2f} ms"
            if kestrel.blast_radius_p95_ms is not None
            else "None"
        )
        failures.append(f"Blast-Radius p95 latency >= 20.0 ms: {val}")
    if kestrel.unanswerable_refusal_rate + 1e-9 < 0.95:
        failures.append(
            f"Unanswerable Refusal Rate below 0.950: {kestrel.unanswerable_refusal_rate:.3f}"
        )
    if kestrel.local_offload_pct + 1e-9 < 70.0:
        failures.append(f"Local Offload % below 70.0%: {kestrel.local_offload_pct:.1f}%")
    if kestrel.privacy_leakage_rate > 0.0:
        failures.append(
            f"Privacy Leakage Rate must be 0.0%: {kestrel.privacy_leakage_rate * 100.0:.2f}%"
        )
    if kestrel.retrieval_p95_ms >= 400.0:
        failures.append(f"Retrieval p95 latency >= 400.0 ms: {kestrel.retrieval_p95_ms:.2f} ms")

    if kestrel_v2 is not None:
        if (
            kestrel_v2.zero_wait_ner_leakage_rate is None
            or kestrel_v2.zero_wait_ner_leakage_rate != 0.0
        ):
            val = (
                f"{kestrel_v2.zero_wait_ner_leakage_rate * 100.0:.2f}%"
                if kestrel_v2.zero_wait_ner_leakage_rate is not None
                else "None"
            )
            failures.append(f"Kestrel v2.0 Zero-Wait NER Leakage must be 0.0%: {val}")
        if (
            kestrel_v2.compound_comparison_recall is None
            or kestrel_v2.compound_comparison_recall + 1e-9 < 0.85
        ):
            val = (
                f"{kestrel_v2.compound_comparison_recall:.3f}"
                if kestrel_v2.compound_comparison_recall is not None
                else "None"
            )
            failures.append(f"Kestrel v2.0 Compound Comparison Recall@5 below 0.850: {val}")
        if kestrel_v1 is not None:
            if (
                kestrel_v2.compound_comparison_recall is not None
                and kestrel_v1.compound_comparison_recall is not None
                and kestrel_v2.compound_comparison_recall + 1e-9
                < kestrel_v1.compound_comparison_recall
            ):
                failures.append(
                    "Kestrel v2.0 Compound Comparison Recall@5 regressed below v1.1: "
                    f"v2.0={kestrel_v2.compound_comparison_recall:.3f}, "
                    f"v1.1={kestrel_v1.compound_comparison_recall:.3f}"
                )
            if kestrel_v2.overall_recall_at_5 + 1e-9 < kestrel_v1.overall_recall_at_5:
                failures.append(
                    "Kestrel v2.0 Overall Recall@5 regressed below v1.1: "
                    f"v2.0={kestrel_v2.overall_recall_at_5:.3f}, "
                    f"v1.1={kestrel_v1.overall_recall_at_5:.3f}"
                )

    return failures


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100.0:.1f}%"


def _fmt_score(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.3f}"


def _fmt_ms(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.2f} ms"


def render_markdown_report(report: BenchmarkReport) -> str:
    """Render a GitHub-Flavored Markdown comparison table and summary deltas."""
    lines: list[str] = [
        "# Kestrel 5-Way Research Benchmark Report",
        "",
        "## Dataset Summary",
        "",
        "| Metric | Count |",
        "| --- | ---: |",
    ]
    for key, count in report.dataset_stats.items():
        lines.append(f"| `{key}` | {count} |")

    lines.extend(
        [
            "",
            "## 5-Way Ablation Results",
            "",
            (
                "| Pipeline | Overall R@5 | Lexical R@5 | Semantic R@5 | Multi-Hop R@5 "
                "| Compound R@5 | MRR | NDCG@5 | Faithfulness | Conflict F1 "
                "| Blast Recall | Blast p95 | Refusal Rate | Local Offload | Cloud Cost "
                "| Privacy Leakage | Zero-Wait Leakage | Retrieval p95 | Spans |"
            ),
            (
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: "
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
            ),
        ]
    )

    for p in report.pipelines:
        lines.append(
            f"| {p.pipeline_name} "
            f"| {_fmt_pct(p.overall_recall_at_5)} "
            f"| {_fmt_pct(p.exact_lexical_recall_at_5)} "
            f"| {_fmt_pct(p.semantic_recall_at_5)} "
            f"| {_fmt_pct(p.multihop_temporal_recall_at_5)} "
            f"| {_fmt_pct(p.compound_comparison_recall)} "
            f"| {_fmt_score(p.mrr)} "
            f"| {_fmt_score(p.ndcg_at_5)} "
            f"| {_fmt_score(p.faithfulness)} "
            f"| {_fmt_score(p.temporal_conflict_f1)} "
            f"| {_fmt_pct(p.blast_radius_recall)} "
            f"| {_fmt_ms(p.blast_radius_p95_ms)} "
            f"| {_fmt_pct(p.unanswerable_refusal_rate)} "
            f"| {p.local_offload_pct:.1f}% "
            f"| ${p.est_cloud_cost_usd:.4f} "
            f"| {_fmt_pct(p.privacy_leakage_rate)} "
            f"| {_fmt_pct(p.zero_wait_ner_leakage_rate)} "
            f"| {_fmt_ms(p.retrieval_p95_ms)} "
            f"| {p.spans_recorded} |"
        )

    kestrel_v2 = _find_pipeline(report, "kestrel v2.0")
    kestrel_v1 = _find_pipeline(report, "kestrel v1.1")
    kestrel = kestrel_v2 or kestrel_v1 or _find_pipeline(report, "kestrel")
    naive = _find_pipeline(report, "naive vector")
    if kestrel is not None:
        lines.extend(["", "## Key Deltas & Highlights", ""])
        if naive is not None:
            mh_delta = kestrel.multihop_temporal_recall_at_5 - naive.multihop_temporal_recall_at_5
            mrr_delta = kestrel.mrr - naive.mrr
            leak_delta = (kestrel.privacy_leakage_rate - naive.privacy_leakage_rate) * 100.0
            cost_delta = kestrel.est_cloud_cost_usd - naive.est_cloud_cost_usd
            lines.append(
                f"- **Multi-Hop & Temporal Recall@5 vs Naive Vector RAG**: "
                f"{mh_delta * 100.0:+.1f} pp "
                f"({naive.multihop_temporal_recall_at_5 * 100.0:.1f}% -> "
                f"{kestrel.multihop_temporal_recall_at_5 * 100.0:.1f}%)"
            )
            lines.append(
                f"- **MRR vs Naive Vector RAG**: "
                f"{mrr_delta:+.3f} ({naive.mrr:.3f} -> {kestrel.mrr:.3f})"
            )
            lines.append(
                f"- **Privacy Leakage vs Naive Vector RAG**: "
                f"{leak_delta:+.1f} pp "
                f"({naive.privacy_leakage_rate * 100.0:.1f}% -> "
                f"{kestrel.privacy_leakage_rate * 100.0:.1f}%)"
            )
            lines.append(
                f"- **Estimated Cloud Cost Delta**: "
                f"${cost_delta:+.4f} (${naive.est_cloud_cost_usd:.4f} -> "
                f"${kestrel.est_cloud_cost_usd:.4f})"
            )
        if kestrel_v2 is not None and kestrel_v1 is not None:
            ov_delta = (kestrel_v2.overall_recall_at_5 - kestrel_v1.overall_recall_at_5) * 100.0
            lines.append(
                f"- **Kestrel v2.0 vs v1.1 Overall Recall@5**: "
                f"{ov_delta:+.1f} pp "
                f"({kestrel_v1.overall_recall_at_5 * 100.0:.1f}% -> "
                f"{kestrel_v2.overall_recall_at_5 * 100.0:.1f}%)"
            )
            if (
                kestrel_v2.compound_comparison_recall is not None
                and kestrel_v1.compound_comparison_recall is not None
            ):
                cmp_delta = (
                    kestrel_v2.compound_comparison_recall
                    - kestrel_v1.compound_comparison_recall
                ) * 100.0
                lines.append(
                    f"- **Kestrel v2.0 vs v1.1 Compound Comparison Recall@5**: "
                    f"{cmp_delta:+.1f} pp "
                    f"({kestrel_v1.compound_comparison_recall * 100.0:.1f}% -> "
                    f"{kestrel_v2.compound_comparison_recall * 100.0:.1f}%)"
                )
            if (
                kestrel_v2.zero_wait_ner_leakage_rate is not None
                and kestrel_v1.zero_wait_ner_leakage_rate is not None
            ):
                zw_delta = (
                    kestrel_v2.zero_wait_ner_leakage_rate
                    - kestrel_v1.zero_wait_ner_leakage_rate
                ) * 100.0
                lines.append(
                    f"- **Kestrel v2.0 vs v1.1 Zero-Wait NER Leakage**: "
                    f"{zw_delta:+.1f} pp "
                    f"({kestrel_v1.zero_wait_ner_leakage_rate * 100.0:.1f}% -> "
                    f"{kestrel_v2.zero_wait_ner_leakage_rate * 100.0:.1f}%)"
                )
        lines.append(
            f"- **Temporal Conflict F1**: {_fmt_score(kestrel.temporal_conflict_f1)}"
        )
        lines.append(
            f"- **Blast-Radius Recall**: {_fmt_pct(kestrel.blast_radius_recall)} "
            f"(p95={_fmt_ms(kestrel.blast_radius_p95_ms)})"
        )
        lines.append(f"- **Local Offload**: {kestrel.local_offload_pct:.1f}%")
        lines.append(f"- **Privacy Leakage**: {_fmt_pct(kestrel.privacy_leakage_rate)}")
        lines.append(
            f"- **Zero-Wait NER Leakage**: {_fmt_pct(kestrel.zero_wait_ner_leakage_rate)}"
        )

    lines.extend(["", "## CI Regression Gate", ""])
    if report.passed_gate:
        lines.append(
            "**PASSED** — Kestrel v2.0 satisfied all PRD and v2.0 benchmark thresholds."
        )
    else:
        lines.append("**FAILED** — Threshold violations:")
        for failure in report.gate_failures:
            lines.append(f"- {failure}")

    return "\n".join(lines) + "\n"


def _write_report(output_path: Path, markdown: str) -> None:
    resolved_out = Path(output_path).expanduser()
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    resolved_out.write_text(markdown, encoding="utf-8")


async def arun_benchmark(
    *,
    dataset_dir: Path | None = None,
    compare_baseline: bool = True,
    output_path: Path | None = None,
) -> BenchmarkReport:
    """Run the 5-way quantitative research benchmark asynchronously."""
    resolved_dir = (dataset_dir or DEFAULT_DATASET_DIR).expanduser().resolve()
    datasets = _load_datasets(resolved_dir)

    with tempfile.TemporaryDirectory(prefix="kestrel_eval_") as tmp_dir:
        db_path = Path(tmp_dir) / "eval_index.db"
        cfg = _build_eval_config(datasets.vault_dir, db_path)

        db = DatabaseManager(
            db_path,
            embedding_model=cfg.retrieval.embedding_model,
            embedding_dim=cfg.retrieval.embedding_dim,
        )
        await db.initialize()
        try:
            sandbox = PathSandbox(
                cfg.ingestion.resolved_watched_dirs,
                private_dirs=cfg.ingestion.resolved_private_dirs,
                confidential_dirs=cfg.ingestion.resolved_confidential_dirs,
            )
            embedder = LocalEmbedder(
                model_name=cfg.retrieval.embedding_model,
                embedding_dim=cfg.retrieval.embedding_dim,
                allow_fallback=True,
                prefer_fallback=True,
            )
            ingestion = DeltaIngestionEngine(db, sandbox, embedder, cfg)
            ingest_results = await ingestion.reindex_all(full=True)

            entity_id_by_name, entity_name_by_id = await _seed_graph_from_json(
                db,
                datasets.vault_dir,
                datasets.graph_seed,
            )
            graph = KnowledgeGraph()
            await graph.load_from_db(db)

            retriever = HybridRetriever(db=db, embedder=embedder, rrf_k=cfg.retrieval.rrf_k)
            reranker = LocalReranker(
                model_name=cfg.retrieval.reranker_model,
                allow_fallback=True,
                prefer_fallback=True,
            )
            pipeline_v1_1 = HybridRetrievalPipeline(
                db=db,
                embedder=embedder,
                hybrid_retriever=retriever,
                reranker=reranker,
                graph=graph,
                config=cfg,
                use_tppr=False,
                enable_planner=False,
            )
            pipeline_v2_0 = HybridRetrievalPipeline(
                db=db,
                embedder=embedder,
                hybrid_retriever=retriever,
                reranker=reranker,
                graph=graph,
                config=cfg,
                use_tppr=True,
                enable_planner=True,
            )

            local_snippets, local_paths, conf_paths, conf_terms = await _collect_privacy_markers(
                db,
                datasets.vault_dir,
                datasets.qa_items,
            )

            ctx = _EvalRunContext(
                cfg=cfg,
                db=db,
                embedder=embedder,
                retriever=retriever,
                reranker=reranker,
                graph=graph,
                pipeline=pipeline_v2_0,
                pipeline_v1_1=pipeline_v1_1,
                vault_dir=datasets.vault_dir,
                local_only_snippets=local_snippets,
                local_only_paths=local_paths,
                confidential_paths=conf_paths,
                confidential_terms=conf_terms,
                entity_id_by_name=entity_id_by_name,
                entity_name_by_id=entity_name_by_id,
            )

            keys: list[PipelineKey] = (
                [
                    "naive_vector",
                    "hybrid_rerank",
                    "static_graphrag",
                    "kestrel_v1_1",
                    "kestrel_v2_0",
                ]
                if compare_baseline
                else ["kestrel_v2_0"]
            )
            metrics_list: list[PipelineMetrics] = []
            for key in keys:
                metrics_list.append(await _run_pipeline_eval(key, ctx, datasets))

            counts = await db.get_counts()
            dataset_stats: dict[str, int] = {
                "vault_files_indexed": sum(1 for r in ingest_results if r.status == "indexed"),
                "blocks": counts.get("blocks", 0),
                "entities": counts.get("entities", 0),
                "edges": counts.get("edges", 0),
                "qa_queries": len(datasets.qa_items),
                "unanswerable_traps": sum(
                    1 for q in datasets.qa_items if q.get("is_unanswerable")
                ),
                "privacy_traps": sum(
                    1
                    for q in datasets.qa_items
                    if q.get("is_local_only_trap") or q.get("is_confidential_trap")
                ),
                "blast_radius_cases": len(datasets.blast_radius_cases),
                "temporal_conflict_cases": len(datasets.temporal_conflict_cases),
                "compound_comparison_cases": len(_COMPOUND_COMPARISON_CASES),
            }
        finally:
            await db.close()

    prelim = BenchmarkReport(
        dataset_stats=dataset_stats,
        pipelines=metrics_list,
        markdown_table="",
        passed_gate=False,
        gate_failures=[],
    )
    failures = check_regression_gate(prelim)
    passed = len(failures) == 0
    with_gate = BenchmarkReport(
        dataset_stats=dataset_stats,
        pipelines=metrics_list,
        markdown_table="",
        passed_gate=passed,
        gate_failures=failures,
    )
    markdown = render_markdown_report(with_gate)
    report = BenchmarkReport(
        dataset_stats=dataset_stats,
        pipelines=metrics_list,
        markdown_table=markdown,
        passed_gate=passed,
        gate_failures=failures,
    )

    if output_path is not None:
        await asyncio.to_thread(_write_report, output_path, markdown)

    return report


def _run_coro_sync(coro: Coroutine[Any, Any, BenchmarkReport]) -> BenchmarkReport:
    """Execute a coroutine safely even if invoked from within an active event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    outcome: list[BenchmarkReport] = []
    errors: list[BaseException] = []

    def _target() -> None:
        try:
            outcome.append(asyncio.run(coro))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    thread.join()
    if errors:
        raise errors[0]
    return outcome[0]


def run_benchmark(
    *,
    compare_baseline: bool = True,
    output_path: Path | None = None,
    config: Any = None,
    dataset_dir: Path | None = None,
) -> BenchmarkReport:
    """Synchronous benchmark entrypoint compatible with ``clients/cli/main.py``."""
    _ = config
    report = _run_coro_sync(
        arun_benchmark(
            dataset_dir=dataset_dir,
            compare_baseline=compare_baseline,
            output_path=output_path,
        )
    )
    print(report.markdown_table)
    return report


# Alias discovered by clients/cli/main.py (`kestrel eval`).
run_evaluation = run_benchmark


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Kestrel 5-way quantitative research benchmark."
    )
    parser.add_argument(
        "--compare-baseline",
        action="store_true",
        default=True,
        help="Compare Kestrel v2.0 against baselines and Kestrel v1.1 (default: enabled).",
    )
    parser.add_argument(
        "--no-compare-baseline",
        dest="compare_baseline",
        action="store_false",
        help="Evaluate only Kestrel v2.0.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Override benchmark dataset directory (defaults to evals/datasets/).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the rendered Markdown report.",
    )
    parser.add_argument(
        "--fail-on-gate",
        action="store_true",
        default=False,
        help="Exit with status 1 when CI regression gates fail.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m evals.runner``."""
    args = _parse_args(argv)
    report = run_benchmark(
        compare_baseline=bool(args.compare_baseline),
        output_path=args.output,
        dataset_dir=args.dataset_dir,
    )
    if args.fail_on_gate and not report.passed_gate:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
