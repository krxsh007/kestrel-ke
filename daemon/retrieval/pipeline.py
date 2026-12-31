"""Unified Phase 2 Hybrid GraphRAG retrieval pipeline."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from daemon.retrieval.graph import GraphEdge, GraphEntity, KnowledgeGraph

if TYPE_CHECKING:
    from daemon.config import EngineConfig
    from daemon.retrieval.embedder import BaseEmbedder
    from daemon.retrieval.hybrid import HybridRetriever
    from daemon.retrieval.reranker import LocalReranker
    from daemon.storage.db import DatabaseManager

RetrievalMode = Literal["hybrid", "graph", "lexical"]
ChunkSource = Literal["hybrid", "graph_expansion"]

_SUPERSEDED_PREFIX = "[SUPERSEDED] "


@dataclass(frozen=True)
class RetrievedChunk:
    """A single retrieved chunk with citation, privacy, and staleness metadata."""

    block_id: str
    doc_id: str
    file_path: str
    heading_path: str
    citation: str
    content: str
    block_hash: str
    score: float
    source: ChunkSource
    privacy_level: str
    is_local_only: bool
    doc_timestamp: str | None
    is_superseded: bool = False


@dataclass(frozen=True)
class RetrievalResponse:
    """Full response emitted by :class:`HybridRetrievalPipeline`."""

    query: str
    mode: str
    chunks: list[RetrievedChunk]
    graph_entities: list[GraphEntity]
    graph_edges: list[GraphEdge]
    rrf_entropy: float
    rerank_margin: float
    graph_hops_used: int
    contains_local_only: bool
    contains_confidential: bool
    elapsed_ms: float


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Sequence):
        return [str(item) for item in value]
    return [str(value)]


def _matches_filters(
    *,
    privacy_level: str,
    is_local_only: bool,
    source_type: str,
    path: str,
    doc_timestamp: str | None,
    filters: dict[str, Any] | None,
    as_of: str | None,
) -> bool:
    """Apply the same document-level filters and ``as_of`` cutoff as HybridRetriever."""
    if as_of is not None and doc_timestamp is not None and doc_timestamp > as_of:
        return False

    if not filters:
        return True

    privacy_values: list[str] = []
    privacy_values.extend(_as_str_list(filters.get("privacy_level")))
    privacy_values.extend(_as_str_list(filters.get("privacy_levels")))
    if privacy_values and privacy_level not in privacy_values:
        return False

    if bool(filters.get("exclude_local_only", False)) and is_local_only:
        return False

    source_values: list[str] = []
    source_values.extend(_as_str_list(filters.get("source_type")))
    source_values.extend(_as_str_list(filters.get("source_types")))
    if source_values and source_type not in source_values:
        return False

    path_prefix = filters.get("path_prefix")
    return path_prefix is None or str(path).startswith(str(path_prefix))


def _with_superseded_prefix(content: str, is_superseded: bool) -> str:
    if is_superseded and not content.startswith(_SUPERSEDED_PREFIX):
        return f"{_SUPERSEDED_PREFIX}{content}"
    return content


class HybridRetrievalPipeline:
    """Orchestrates BM25+vector RRF, local reranking, and bi-temporal graph expansion."""

    def __init__(
        self,
        db: DatabaseManager,
        embedder: BaseEmbedder,
        hybrid_retriever: HybridRetriever,
        reranker: LocalReranker,
        graph: KnowledgeGraph,
        config: EngineConfig,
        *,
        query_active_event: asyncio.Event | None = None,
    ) -> None:
        self._db = db
        self._embedder = embedder
        self._hybrid_retriever = hybrid_retriever
        self._reranker = reranker
        self._graph = graph
        self._config = config
        self._query_active_event = query_active_event

    def _is_block_superseded(self, block_id: str, *, as_of: str | None) -> bool:
        """Return True when every edge sourced from ``block_id`` is superseded."""
        block_edges = self._graph.edges_for_block(block_id)
        if not block_edges:
            return False

        for edge in block_edges:
            if as_of is None:
                if edge.is_superseded:
                    continue
            elif not self._graph.is_edge_active(edge, as_of=as_of):
                continue

            if edge.relation_type.upper() != "SUPERSEDES" and (
                self._graph.has_active_supersedes_edge(
                    edge.src_entity_id,
                    after_ingested_at=edge.ingested_at,
                    exclude_block_id=edge.source_block_id,
                    as_of=as_of,
                )
            ):
                continue

            return False

        return True

    async def _fetch_expansion_blocks(
        self,
        candidate_blocks: Sequence[tuple[str, float]],
        *,
        max_extra: int,
        filters: dict[str, Any] | None,
        as_of: str | None,
    ) -> list[RetrievedChunk]:
        if not candidate_blocks or max_extra <= 0:
            return []

        block_ids = [block_id for block_id, _score in candidate_blocks]
        score_by_block = dict(candidate_blocks)
        placeholders = ",".join("?" for _ in block_ids)
        rows = await self._db.fetch_all(
            "SELECT b.block_id, b.doc_id, b.heading_path, b.content, b.block_hash, "
            "d.path AS file_path, d.privacy_level, d.is_local_only, d.doc_timestamp, "
            "d.source_type "
            "FROM blocks b JOIN documents d ON d.doc_id = b.doc_id "
            f"WHERE b.block_id IN ({placeholders})",
            tuple(block_ids),
        )
        rows_by_id = {str(row["block_id"]): row for row in rows}

        expanded: list[RetrievedChunk] = []
        for block_id in block_ids:
            if len(expanded) >= max_extra:
                break
            row = rows_by_id.get(block_id)
            if row is None:
                continue

            doc_timestamp = (
                str(row["doc_timestamp"]) if row["doc_timestamp"] is not None else None
            )
            privacy_level = str(row["privacy_level"])
            is_local_only = bool(row["is_local_only"])
            file_path = str(row["file_path"])
            heading_path = str(row["heading_path"])
            source_type = str(row["source_type"])

            if not _matches_filters(
                privacy_level=privacy_level,
                is_local_only=is_local_only,
                source_type=source_type,
                path=file_path,
                doc_timestamp=doc_timestamp,
                filters=filters,
                as_of=as_of,
            ):
                continue

            is_superseded = self._is_block_superseded(block_id, as_of=as_of)
            raw_content = str(row["content"])
            expanded.append(
                RetrievedChunk(
                    block_id=block_id,
                    doc_id=str(row["doc_id"]),
                    file_path=file_path,
                    heading_path=heading_path,
                    citation=f"{file_path}#{heading_path}",
                    content=_with_superseded_prefix(raw_content, is_superseded),
                    block_hash=str(row["block_hash"]),
                    score=float(score_by_block[block_id]),
                    source="graph_expansion",
                    privacy_level=privacy_level,
                    is_local_only=is_local_only,
                    doc_timestamp=doc_timestamp,
                    is_superseded=is_superseded,
                )
            )
        return expanded

    async def search(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid",
        top_k: int | None = None,
        max_hops: int | None = None,
        filters: dict[str, Any] | None = None,
        as_of: str | None = None,
    ) -> RetrievalResponse:
        """Run the unified retrieval pipeline and return chunks plus graph context."""
        start_ns = time.perf_counter_ns()
        if self._query_active_event is not None:
            self._query_active_event.set()

        try:
            k = top_k or self._config.retrieval.default_top_k
            hops = (
                max_hops
                if max_hops is not None
                else self._config.retrieval.default_graph_hops
            )

            # Stage 1: First-stage BM25 + vector RRF retrieval.
            stage1_mode: Literal["hybrid", "lexical"] = (
                "lexical" if mode == "lexical" else "hybrid"
            )
            stage1 = await self._hybrid_retriever.search(
                query,
                mode=stage1_mode,
                top_n=self._config.retrieval.rerank_top_n,
                filters=filters,
                as_of=as_of,
            )

            # Stage 2: Local cross-encoder reranking.
            rerank_margin = 0.0
            chunks: list[RetrievedChunk] = []
            if stage1.candidates:
                stage2 = await self._reranker.arerank(
                    query,
                    stage1.candidates,
                    top_k=k,
                )
                rerank_margin = stage2.top1_top2_margin
                for reranked in stage2.candidates:
                    cand = reranked.candidate
                    is_superseded = self._is_block_superseded(
                        cand.block_id,
                        as_of=as_of,
                    )
                    chunks.append(
                        RetrievedChunk(
                            block_id=cand.block_id,
                            doc_id=cand.doc_id,
                            file_path=cand.file_path,
                            heading_path=cand.heading_path,
                            citation=f"{cand.file_path}#{cand.heading_path}",
                            content=_with_superseded_prefix(
                                cand.content,
                                is_superseded,
                            ),
                            block_hash=cand.block_hash,
                            score=float(reranked.rerank_score),
                            source="hybrid",
                            privacy_level=cand.privacy_level,
                            is_local_only=cand.is_local_only,
                            doc_timestamp=cand.doc_timestamp,
                            is_superseded=is_superseded,
                        )
                    )

            # Stage 3: Bi-temporal graph expansion.
            graph_entities: list[GraphEntity] = []
            graph_edges: list[GraphEdge] = []
            graph_hops_used = 0

            if mode in ("hybrid", "graph") and hops > 0:
                seed_ids: list[str] = []
                seen_seeds: set[str] = set()
                for eid in self._graph.entities_for_blocks([c.block_id for c in chunks]):
                    if eid not in seen_seeds:
                        seen_seeds.add(eid)
                        seed_ids.append(eid)
                for eid in self._graph.match_entities_in_text(query):
                    if eid not in seen_seeds:
                        seen_seeds.add(eid)
                        seed_ids.append(eid)

                merged_entities: dict[str, GraphEntity] = {}
                merged_edges: dict[str, GraphEdge] = {}
                existing_block_ids = {c.block_id for c in chunks}
                block_stats: dict[str, tuple[bool, float, float]] = {}

                for seed_id in seed_ids:
                    traversal = self._graph.traverse_entity(
                        seed_id,
                        hops=hops,
                        active_only=True,
                        as_of=as_of,
                    )
                    graph_hops_used = max(graph_hops_used, traversal.hops_used)
                    for entity in traversal.entities:
                        merged_entities.setdefault(entity.entity_id, entity)
                    for edge in traversal.edges:
                        merged_edges.setdefault(edge.edge_id, edge)
                        if edge.source_block_id in existing_block_ids:
                            continue
                        is_active = self._graph.is_edge_active(edge, as_of=as_of)
                        prev = block_stats.get(edge.source_block_id)
                        candidate_stat = (is_active, edge.authority_weight, edge.weight)
                        if prev is None or (
                            int(candidate_stat[0]),
                            candidate_stat[1],
                            candidate_stat[2],
                        ) > (int(prev[0]), prev[1], prev[2]):
                            block_stats[edge.source_block_id] = candidate_stat

                graph_entities = list(merged_entities.values())
                graph_edges = sorted(
                    merged_edges.values(),
                    key=lambda e: (
                        not self._graph.is_edge_active(e, as_of=as_of),
                        -e.authority_weight,
                        -e.weight,
                        e.edge_id,
                    ),
                )

                prioritized_blocks = sorted(
                    block_stats.items(),
                    key=lambda item: (
                        not item[1][0],
                        -item[1][1],
                        -item[1][2],
                        item[0],
                    ),
                )
                ranked_candidates = [
                    (block_id, float(auth * weight))
                    for block_id, (_active, auth, weight) in prioritized_blocks
                ]
                extra_chunks = await self._fetch_expansion_blocks(
                    ranked_candidates,
                    max_extra=max(3, k),
                    filters=filters,
                    as_of=as_of,
                )
                chunks.extend(extra_chunks)

            contains_local_only = any(c.is_local_only for c in chunks)
            contains_confidential = any(c.privacy_level == "confidential" for c in chunks)
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

            return RetrievalResponse(
                query=query,
                mode=mode,
                chunks=chunks,
                graph_entities=graph_entities,
                graph_edges=graph_edges,
                rrf_entropy=stage1.rrf_entropy,
                rerank_margin=rerank_margin,
                graph_hops_used=graph_hops_used,
                contains_local_only=contains_local_only,
                contains_confidential=contains_confidential,
                elapsed_ms=elapsed_ms,
            )
        finally:
            if self._query_active_event is not None:
                self._query_active_event.clear()
