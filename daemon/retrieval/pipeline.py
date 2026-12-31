"""Unified Phase 2 Hybrid GraphRAG retrieval pipeline."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from daemon.retrieval.graph import GraphEdge, GraphEntity, KnowledgeGraph
from daemon.retrieval.planner import (
    QueryPlanner,
    compute_retrieval_coverage,
    fuse_subquery_chunks,
)

if TYPE_CHECKING:
    from daemon.config import EngineConfig
    from daemon.retrieval.communities import CommunityEngine
    from daemon.retrieval.embedder import BaseEmbedder
    from daemon.retrieval.hybrid import HybridRetriever
    from daemon.retrieval.reranker import LocalReranker
    from daemon.storage.db import DatabaseManager

RetrievalMode = Literal["hybrid", "graph", "lexical", "global"]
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
        community_engine: CommunityEngine | None = None,
        use_tppr: bool = True,
        planner: QueryPlanner | None = None,
        enable_planner: bool = True,
        crag_min_coverage: float = 0.30,
    ) -> None:
        self._db = db
        self._embedder = embedder
        self._hybrid_retriever = hybrid_retriever
        self._reranker = reranker
        self._graph = graph
        self._config = config
        self._query_active_event = query_active_event
        self._community_engine = community_engine
        self._use_tppr = use_tppr
        self._planner = planner
        self._enable_planner = enable_planner
        self._crag_min_coverage = crag_min_coverage

    def _get_planner(self) -> QueryPlanner:
        if self._planner is None:
            self._planner = QueryPlanner()
        return self._planner

    def _get_community_engine(self) -> CommunityEngine:
        if self._community_engine is None:
            from daemon.retrieval.communities import CommunityEngine

            self._community_engine = CommunityEngine(self._db, self._graph)
        return self._community_engine

    def _build_seed_weights(
        self, query: str, chunks: Sequence[RetrievedChunk]
    ) -> dict[str, float]:
        seed_weights: dict[str, float] = {}
        for eid in self._graph.match_entities_in_text(query):
            seed_weights[eid] = max(seed_weights.get(eid, 0.0), 1.0)

        if chunks:
            scores = [float(c.score) for c in chunks]
            min_s = min(scores)
            max_s = max(scores)
            for chunk in chunks:
                raw_s = float(chunk.score)
                if max_s > 0.0 and min_s >= 0.0:
                    norm = raw_s / max_s
                elif max_s > min_s:
                    norm = (raw_s - min_s) / (max_s - min_s)
                else:
                    norm = 0.5
                weight = max(0.1, min(1.0, norm))
                for eid in self._graph.entities_for_blocks([chunk.block_id]):
                    seed_weights[eid] = max(seed_weights.get(eid, 0.0), weight)

        return seed_weights

    def _expand_with_tppr(
        self,
        seed_weights: dict[str, float],
        *,
        hops: int,
        existing_block_ids: set[str],
        as_of: str | None,
    ) -> tuple[list[GraphEntity], list[GraphEdge], list[tuple[str, float]], int] | None:
        tppr_fn = getattr(self._graph, "traverse_tppr", None)
        if not callable(tppr_fn) or not seed_weights:
            return None

        tppr = tppr_fn(
            seed_weights,
            max_hops=hops,
            active_only=True,
            as_of=as_of,
        )

        ranked_entities_raw: Sequence[Any] = getattr(tppr, "ranked_entities", ()) or ()
        raw_entities: Sequence[GraphEntity] = getattr(tppr, "entities", ()) or ()
        raw_edges: Sequence[GraphEdge] = getattr(tppr, "edges", ()) or ()
        raw_prov_blocks: Sequence[str] = getattr(tppr, "provenance_block_ids", ()) or ()
        raw_ranked_blocks: Sequence[Any] = getattr(tppr, "ranked_blocks", ()) or ()
        raw_block_scores: Any = getattr(tppr, "block_scores", None)

        if (
            not ranked_entities_raw
            and not raw_entities
            and not raw_edges
            and not raw_prov_blocks
            and not raw_ranked_blocks
            and not raw_block_scores
        ):
            return None

        merged_entities: dict[str, GraphEntity] = {}
        entity_scores: dict[str, float] = {}
        for item in ranked_entities_raw:
            ent, score = item
            merged_entities.setdefault(ent.entity_id, ent)
            entity_scores[ent.entity_id] = max(
                entity_scores.get(ent.entity_id, 0.0), float(score)
            )
        for ent in raw_entities:
            merged_entities.setdefault(ent.entity_id, ent)

        merged_edges: dict[str, GraphEdge] = {}
        for edge in raw_edges:
            merged_edges.setdefault(edge.edge_id, edge)

        graph_edges = sorted(
            merged_edges.values(),
            key=lambda e: (
                not self._graph.is_edge_active(e, as_of=as_of),
                -max(
                    entity_scores.get(e.src_entity_id, 0.0),
                    entity_scores.get(e.dst_entity_id, 0.0),
                ),
                -e.authority_weight,
                -e.weight,
                e.edge_id,
            ),
        )

        ranked_candidates: list[tuple[str, float]] = []
        if raw_ranked_blocks:
            for bid, score in raw_ranked_blocks:
                bid_str = str(bid)
                if bid_str not in existing_block_ids:
                    ranked_candidates.append((bid_str, float(score)))
        elif isinstance(raw_block_scores, Mapping):
            ranked_candidates = sorted(
                (
                    (str(bid), float(score))
                    for bid, score in raw_block_scores.items()
                    if str(bid) not in existing_block_ids
                ),
                key=lambda item: (-item[1], item[0]),
            )
        else:
            block_stats: dict[str, tuple[bool, float, float]] = {}
            for edge in graph_edges:
                if edge.source_block_id in existing_block_ids:
                    continue
                is_active = self._graph.is_edge_active(edge, as_of=as_of)
                ppr_score = max(
                    entity_scores.get(edge.src_entity_id, 0.0),
                    entity_scores.get(edge.dst_entity_id, 0.0),
                )
                edge_strength = float(edge.authority_weight * edge.weight)
                combined = ppr_score * edge_strength if ppr_score > 0.0 else edge_strength
                prev = block_stats.get(edge.source_block_id)
                cand_stat = (is_active, combined, edge_strength)
                if prev is None or (
                    int(cand_stat[0]),
                    cand_stat[1],
                    cand_stat[2],
                ) > (int(prev[0]), prev[1], prev[2]):
                    block_stats[edge.source_block_id] = cand_stat

            if block_stats:
                ranked_candidates = [
                    (bid, stat[1])
                    for bid, stat in sorted(
                        block_stats.items(),
                        key=lambda item: (
                            not item[1][0],
                            -item[1][1],
                            -item[1][2],
                            item[0],
                        ),
                    )
                ]
            elif raw_prov_blocks:
                total = float(len(raw_prov_blocks))
                for idx, bid in enumerate(raw_prov_blocks):
                    if bid not in existing_block_ids:
                        ranked_candidates.append((bid, max(0.01, (total - idx) / total)))

        hops_used_raw = getattr(tppr, "hops_used", None)
        hops_used = (
            int(hops_used_raw)
            if hops_used_raw is not None
            else (hops if graph_edges else 0)
        )
        return (list(merged_entities.values()), graph_edges, ranked_candidates, hops_used)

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

    async def _search_single(
        self,
        query: str,
        *,
        mode: RetrievalMode,
        k: int,
        hops: int,
        filters: dict[str, Any] | None,
        as_of: str | None,
    ) -> tuple[
        list[RetrievedChunk],
        list[GraphEntity],
        list[GraphEdge],
        float,
        float,
        int,
    ]:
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
            existing_block_ids = {c.block_id for c in chunks}
            ranked_candidates: list[tuple[str, float]] = []
            tppr_result: (
                tuple[list[GraphEntity], list[GraphEdge], list[tuple[str, float]], int] | None
            ) = None

            if self._use_tppr and hasattr(self._graph, "traverse_tppr"):
                seed_weights = self._build_seed_weights(query, chunks)
                tppr_result = self._expand_with_tppr(
                    seed_weights,
                    hops=hops,
                    existing_block_ids=existing_block_ids,
                    as_of=as_of,
                )

            if tppr_result is not None:
                graph_entities, graph_edges, ranked_candidates, graph_hops_used = tppr_result
            else:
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

        return (
            chunks,
            graph_entities,
            graph_edges,
            stage1.rrf_entropy,
            rerank_margin,
            graph_hops_used,
        )

    def _merge_graph_context(
        self,
        entity_lists: Sequence[Sequence[GraphEntity]],
        edge_lists: Sequence[Sequence[GraphEdge]],
        *,
        as_of: str | None,
    ) -> tuple[list[GraphEntity], list[GraphEdge]]:
        merged_entities: dict[str, GraphEntity] = {}
        for entities in entity_lists:
            for entity in entities:
                merged_entities.setdefault(entity.entity_id, entity)

        merged_edges: dict[str, GraphEdge] = {}
        for edges in edge_lists:
            for edge in edges:
                merged_edges.setdefault(edge.edge_id, edge)

        sorted_edges = sorted(
            merged_edges.values(),
            key=lambda e: (
                not self._graph.is_edge_active(e, as_of=as_of),
                -e.authority_weight,
                -e.weight,
                e.edge_id,
            ),
        )
        return list(merged_entities.values()), sorted_edges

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

            # Global community synthesis mode.
            if mode == "global":
                comm_engine = self._get_community_engine()
                global_chunks = await comm_engine.global_search(
                    query,
                    top_k=k,
                    filters=filters,
                    as_of=as_of,
                )
                global_result_chunks = list(global_chunks)
                seen_block_ids = {c.block_id for c in global_result_chunks}

                stage1_global = await self._hybrid_retriever.search(
                    query,
                    mode="hybrid",
                    top_n=self._config.retrieval.rerank_top_n,
                    filters=filters,
                    as_of=as_of,
                )
                global_rerank_margin = 0.0
                if stage1_global.candidates:
                    stage2_global = await self._reranker.arerank(
                        query,
                        stage1_global.candidates,
                        top_k=2,
                    )
                    global_rerank_margin = stage2_global.top1_top2_margin
                    for reranked in stage2_global.candidates:
                        cand = reranked.candidate
                        if cand.block_id in seen_block_ids:
                            continue
                        seen_block_ids.add(cand.block_id)
                        is_superseded = self._is_block_superseded(
                            cand.block_id,
                            as_of=as_of,
                        )
                        global_result_chunks.append(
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

                global_entities: list[GraphEntity] = []
                for eid in self._graph.entities_for_blocks(
                    [c.block_id for c in global_result_chunks]
                ):
                    ent = self._graph.get_entity(eid)
                    if ent is not None:
                        global_entities.append(ent)

                contains_local_only = any(c.is_local_only for c in global_result_chunks)
                contains_confidential = any(
                    c.privacy_level == "confidential" for c in global_result_chunks
                )
                elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
                return RetrievalResponse(
                    query=query,
                    mode="global",
                    chunks=global_result_chunks,
                    graph_entities=global_entities,
                    graph_edges=[],
                    rrf_entropy=stage1_global.rrf_entropy,
                    rerank_margin=global_rerank_margin,
                    graph_hops_used=0,
                    contains_local_only=contains_local_only,
                    contains_confidential=contains_confidential,
                    elapsed_ms=elapsed_ms,
                )

            if mode == "hybrid":
                matched_names: list[str] = []
                for eid in self._graph.match_entities_in_text(query):
                    ent = self._graph.get_entity(eid)
                    if ent is not None:
                        matched_names.append(ent.canonical_name)

                sub_queries: tuple[str, ...] = (query,)
                if self._enable_planner:
                    plan = self._get_planner().plan(
                        query,
                        matched_entity_names=matched_names,
                    )
                    sub_queries = plan.sub_queries

                if len(sub_queries) > 1:
                    sub_results = await asyncio.gather(
                        *(
                            self._search_single(
                                sub_q,
                                mode=mode,
                                k=k,
                                hops=hops,
                                filters=filters,
                                as_of=as_of,
                            )
                            for sub_q in sub_queries
                        )
                    )
                    chunks = fuse_subquery_chunks(
                        [res[0] for res in sub_results],
                        top_k=k + max(3, k),
                    )
                    graph_entities, graph_edges = self._merge_graph_context(
                        [res[1] for res in sub_results],
                        [res[2] for res in sub_results],
                        as_of=as_of,
                    )
                    count = float(len(sub_results))
                    rrf_entropy = sum(res[3] for res in sub_results) / count
                    rerank_margin = sum(res[4] for res in sub_results) / count
                    graph_hops_used = max(res[5] for res in sub_results)
                else:
                    (
                        chunks,
                        graph_entities,
                        graph_edges,
                        rrf_entropy,
                        rerank_margin,
                        graph_hops_used,
                    ) = await self._search_single(
                        query,
                        mode=mode,
                        k=k,
                        hops=hops,
                        filters=filters,
                        as_of=as_of,
                    )

                # Corrective RAG (CRAG) Retry when coverage is below threshold.
                coverage = compute_retrieval_coverage(query, chunks)
                if coverage < self._crag_min_coverage and hops < 3:
                    retry_hops = min(3, hops + 1)
                    broadened_res, lexical_res = await asyncio.gather(
                        self._search_single(
                            query,
                            mode="hybrid",
                            k=k,
                            hops=retry_hops,
                            filters=filters,
                            as_of=as_of,
                        ),
                        self._search_single(
                            query,
                            mode="lexical",
                            k=k,
                            hops=0,
                            filters=filters,
                            as_of=as_of,
                        ),
                    )
                    existing_ids = {c.block_id for c in chunks}
                    added_any = False
                    best_coverage = coverage
                    for candidate in [*broadened_res[0], *lexical_res[0]]:
                        if candidate.block_id in existing_ids:
                            continue
                        trial_coverage = compute_retrieval_coverage(
                            query,
                            [*chunks, candidate],
                        )
                        if trial_coverage > best_coverage:
                            chunks.append(candidate)
                            existing_ids.add(candidate.block_id)
                            best_coverage = trial_coverage
                            added_any = True

                    if added_any:
                        graph_entities, graph_edges = self._merge_graph_context(
                            [graph_entities, broadened_res[1]],
                            [graph_edges, broadened_res[2]],
                            as_of=as_of,
                        )
                        graph_hops_used = max(graph_hops_used, broadened_res[5])
            else:
                (
                    chunks,
                    graph_entities,
                    graph_edges,
                    rrf_entropy,
                    rerank_margin,
                    graph_hops_used,
                ) = await self._search_single(
                    query,
                    mode=mode,
                    k=k,
                    hops=hops,
                    filters=filters,
                    as_of=as_of,
                )

            contains_local_only = any(c.is_local_only for c in chunks)
            contains_confidential = any(c.privacy_level == "confidential" for c in chunks)
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

            return RetrievalResponse(
                query=query,
                mode=mode,
                chunks=chunks,
                graph_entities=graph_entities,
                graph_edges=graph_edges,
                rrf_entropy=rrf_entropy,
                rerank_margin=rerank_margin,
                graph_hops_used=graph_hops_used,
                contains_local_only=contains_local_only,
                contains_confidential=contains_confidential,
                elapsed_ms=elapsed_ms,
            )
        finally:
            if self._query_active_event is not None:
                self._query_active_event.clear()
