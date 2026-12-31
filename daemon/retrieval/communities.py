"""Hierarchical graph community detection and global map-reduce summarization."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import networkx as nx

from daemon.retrieval.graph import GraphEdge, KnowledgeGraph
from daemon.retrieval.pipeline import RetrievedChunk, _matches_filters

if TYPE_CHECKING:
    from daemon.storage.db import DatabaseManager

CommunitySummarizerFn = Callable[[str, Sequence[str], Sequence[str]], Awaitable[str]]

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_WHITESPACE_RE = re.compile(r"\s+")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "main",
        "of",
        "on",
        "or",
        "overview",
        "summarize",
        "summary",
        "that",
        "the",
        "themes",
        "this",
        "to",
        "what",
        "which",
        "with",
        "across",
        "all",
        "about",
        "our",
    }
)
_PRIORITY_RELATIONS: frozenset[str] = frozenset({"DEPENDS_ON", "SUPERSEDES", "CONTRADICTS"})
_MAX_PROVENANCE_BLOCKS = 8
_SNIPPET_CHAR_LIMIT = 240
_EXCERPT_CHAR_LIMIT = 400


@dataclass(frozen=True)
class CommunitySummary:
    """A provenance-backed summary of an active knowledge graph community."""

    community_id: str
    level: int
    title: str
    summary: str
    member_entity_ids: tuple[str, ...]
    member_entity_names: tuple[str, ...]
    provenance_block_ids: tuple[str, ...]
    graph_epoch: int


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _normalize_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text.strip().lower())


def _tokenize(text: str) -> set[str]:
    return {
        tok
        for tok in _TOKEN_RE.findall(text.lower())
        if len(tok) > 1 and tok not in _STOPWORDS
    }


def _truncate(text: str, limit: int) -> str:
    cleaned = _WHITESPACE_RE.sub(" ", text.strip())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3].rstrip() + "..."


def _parse_str_tuple(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    parsed: Any = raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return ()
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return ()
    if not isinstance(parsed, Sequence) or isinstance(parsed, (str, bytes)):
        return ()
    return tuple(str(item) for item in parsed if str(item).strip())


def _build_community_title(member_names: Sequence[str], idx: int) -> str:
    top_names = [name.strip() for name in member_names[:3] if name.strip()]
    if not top_names:
        return f"Community {idx + 1} Cluster"
    return f"{' / '.join(top_names)} Cluster"


def _build_deterministic_summary(
    *,
    member_names: Sequence[str],
    edges: Sequence[GraphEdge],
    block_rows: dict[str, dict[str, Any]],
    provenance_block_ids: Sequence[str],
) -> str:
    parts: list[str] = []

    shown_members = list(member_names[:8])
    if shown_members:
        suffix = f" (+{len(member_names) - 8} more)" if len(member_names) > 8 else ""
        parts.append(f"Members: {', '.join(shown_members)}{suffix}.")

    priority_edges = [e for e in edges if e.relation_type.upper() in _PRIORITY_RELATIONS]
    chosen_edges = priority_edges if priority_edges else list(edges)
    rel_snippets: list[str] = []
    seen_rels: set[tuple[str, str, str]] = set()
    for edge in chosen_edges:
        key = (edge.src_name, edge.relation_type.upper(), edge.dst_name)
        if key in seen_rels:
            continue
        seen_rels.add(key)
        rel_snippets.append(f"{edge.src_name} {edge.relation_type.upper()} {edge.dst_name}")
        if len(rel_snippets) >= 6:
            break
    if rel_snippets:
        parts.append(f"Key relationships: {'; '.join(rel_snippets)}.")

    source_labels: list[str] = []
    seen_sources: set[str] = set()
    for bid in provenance_block_ids:
        row = block_rows.get(bid)
        if row is None:
            continue
        file_path = str(row["file_path"])
        heading = str(row["heading_path"])
        label = f"{Path(file_path).name}#{heading}" if heading else Path(file_path).name
        if label not in seen_sources:
            seen_sources.add(label)
            source_labels.append(label)
        if len(source_labels) >= 5:
            break
    if source_labels:
        parts.append(f"Sources: {', '.join(source_labels)}.")

    return " ".join(parts) if parts else "Active graph community with no detailed excerpts."


class CommunityEngine:
    """Detects active graph communities, persists summaries, and serves global search."""

    def __init__(
        self,
        db: DatabaseManager,
        graph: KnowledgeGraph,
        *,
        summarizer_fn: CommunitySummarizerFn | None = None,
    ) -> None:
        self._db = db
        self._graph = graph
        self._summarizer_fn = summarizer_fn
        self._cached_epoch: int | None = None
        self._cached_communities: list[CommunitySummary] = []

    async def _has_communities_table(self) -> bool:
        row = await self._db.fetch_one(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'graph_communities'"
        )
        return row is not None

    async def _fetch_blocks_by_ids(
        self, block_ids: Sequence[str]
    ) -> dict[str, dict[str, Any]]:
        unique_ids = list(dict.fromkeys(bid for bid in block_ids if bid))
        if not unique_ids:
            return {}
        placeholders = ",".join("?" for _ in unique_ids)
        rows = await self._db.fetch_all(
            "SELECT b.block_id, b.doc_id, b.heading_path, b.content, b.block_hash, "
            "d.path AS file_path, d.privacy_level, d.is_local_only, d.doc_timestamp, "
            "d.source_type "
            "FROM blocks b JOIN documents d ON d.doc_id = b.doc_id "
            f"WHERE b.block_id IN ({placeholders})",
            tuple(unique_ids),
        )
        return {str(row["block_id"]): row for row in rows}

    def _entity_name(self, entity_id: str) -> str:
        entity = self._graph.get_entity(entity_id)
        return entity.canonical_name if entity is not None else entity_id

    def _build_projection(self) -> tuple[nx.Graph, list[GraphEdge]]:
        g_u: nx.Graph = nx.Graph()
        active_edges: list[GraphEdge] = []

        for _src, _dst, data in self._graph.graph.edges(data=True):
            edge: GraphEdge | None = data.get("edge")
            if edge is None or not self._graph.is_edge_active(edge):
                continue
            active_edges.append(edge)
            weight = max(0.0, float(edge.authority_weight) * float(edge.weight))
            if weight <= 0.0:
                continue
            u, v = edge.src_entity_id, edge.dst_entity_id
            if u == v:
                continue
            if g_u.has_edge(u, v):
                g_u[u][v]["weight"] = float(g_u[u][v]["weight"]) + weight
            else:
                g_u.add_edge(u, v, weight=weight)

        return g_u, active_edges

    def _partition_communities(
        self, g_u: nx.Graph, active_edges: Sequence[GraphEdge]
    ) -> list[set[str]]:
        communities: list[set[str]] = []

        if g_u.number_of_edges() > 0:
            raw_communities = nx.algorithms.community.greedy_modularity_communities(
                g_u, weight="weight"
            )
            communities = [set(comm) for comm in raw_communities if comm]
            if not communities:
                communities = [set(comp) for comp in nx.connected_components(g_u) if comp]

            covered: set[str] = set().union(*communities) if communities else set()
            # Include isolated nodes only when they carry active self-loop provenance.
            self_loop_nodes = {
                e.src_entity_id
                for e in active_edges
                if e.src_entity_id == e.dst_entity_id and e.src_entity_id not in covered
            }
            for node_id in sorted(self_loop_nodes):
                communities.append({node_id})
        elif self._graph.graph.number_of_nodes() > 0:
            communities = [{str(node_id)} for node_id in sorted(self._graph.graph.nodes())]

        def _sort_key(members: set[str]) -> tuple[float, int, tuple[str, ...]]:
            internal_weight = 0.0
            if len(members) >= 2:
                sub = g_u.subgraph(members)
                internal_weight = sum(
                    float(data.get("weight", 1.0)) for _u, _v, data in sub.edges(data=True)
                )
            return (-internal_weight, -len(members), tuple(sorted(members)))

        communities.sort(key=_sort_key)
        return communities

    async def _persist_communities(self, communities: Sequence[CommunitySummary]) -> None:
        now = _utc_now_iso()
        rows_to_insert = [
            (
                comm.community_id,
                comm.level,
                comm.title,
                comm.summary,
                json.dumps(list(comm.member_entity_ids)),
                json.dumps(list(comm.provenance_block_ids)),
                comm.graph_epoch,
                now,
            )
            for comm in communities
        ]

        def _op(conn: Any, _vs: Any) -> None:
            exists = conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name = 'graph_communities'"
            ).fetchone()
            if exists is None:
                return
            conn.execute("DELETE FROM graph_communities")
            conn.executemany(
                "INSERT INTO graph_communities ("
                "community_id, level, title, summary, member_entity_ids_json, "
                "provenance_block_ids_json, graph_epoch, updated_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                rows_to_insert,
            )

        await self._db.run_write(_op)

    async def build_and_persist_communities(self) -> list[CommunitySummary]:
        """Partition active graph edges into communities and persist summaries."""
        current_epoch = await self._db.get_graph_epoch()
        g_u, active_edges = self._build_projection()
        raw_communities = self._partition_communities(g_u, active_edges)

        if not raw_communities:
            self._cached_epoch = current_epoch
            self._cached_communities = []
            await self._persist_communities([])
            return []

        community_plans: list[
            tuple[str, tuple[str, ...], tuple[str, ...], list[GraphEdge], tuple[str, ...]]
        ] = []
        all_block_ids: list[str] = []

        for idx, member_set in enumerate(raw_communities):
            subgraph = g_u.subgraph(member_set) if g_u.number_of_nodes() > 0 else nx.Graph()
            ranked_members = sorted(
                member_set,
                key=lambda eid: (
                    -float(subgraph.degree(eid, weight="weight"))
                    if subgraph.has_node(eid)
                    else 0.0,
                    -float(g_u.degree(eid, weight="weight")) if g_u.has_node(eid) else 0.0,
                    self._entity_name(eid).lower(),
                    eid,
                ),
            )
            member_ids = tuple(ranked_members)
            member_names = tuple(self._entity_name(eid) for eid in member_ids)

            internal_edges = [
                edge
                for edge in active_edges
                if edge.src_entity_id in member_set and edge.dst_entity_id in member_set
            ]
            chosen_edges = (
                internal_edges
                if internal_edges
                else [
                    edge
                    for edge in active_edges
                    if edge.src_entity_id in member_set or edge.dst_entity_id in member_set
                ]
            )
            chosen_edges.sort(
                key=lambda e: (-e.authority_weight, -e.weight, e.edge_id)
            )

            prov_ids: list[str] = []
            seen_blocks: set[str] = set()
            for edge in chosen_edges:
                if edge.source_block_id and edge.source_block_id not in seen_blocks:
                    seen_blocks.add(edge.source_block_id)
                    prov_ids.append(edge.source_block_id)
                if len(prov_ids) >= _MAX_PROVENANCE_BLOCKS:
                    break

            all_block_ids.extend(prov_ids)
            community_plans.append(
                (f"comm_{idx:03d}", member_ids, member_names, chosen_edges, tuple(prov_ids))
            )

        block_rows = await self._fetch_blocks_by_ids(all_block_ids)

        summaries: list[CommunitySummary] = []
        for idx, (comm_id, member_ids, member_names, chosen_edges, prov_id_tuple) in enumerate(
            community_plans
        ):
            title = _build_community_title(member_names, idx)
            summary_text = ""
            if self._summarizer_fn is not None:
                snippets: list[str] = []
                for bid in prov_id_tuple:
                    row = block_rows.get(bid)
                    if row is None:
                        continue
                    file_path = str(row["file_path"])
                    heading = str(row["heading_path"])
                    snippet = _truncate(str(row["content"]), _SNIPPET_CHAR_LIMIT)
                    snippets.append(f"[{Path(file_path).name}#{heading}] {snippet}")
                candidate_summary = await self._summarizer_fn(
                    title, list(member_names), snippets
                )
                summary_text = candidate_summary.strip()

            if not summary_text:
                summary_text = _build_deterministic_summary(
                    member_names=member_names,
                    edges=chosen_edges,
                    block_rows=block_rows,
                    provenance_block_ids=prov_id_tuple,
                )

            summaries.append(
                CommunitySummary(
                    community_id=comm_id,
                    level=0,
                    title=title,
                    summary=summary_text,
                    member_entity_ids=member_ids,
                    member_entity_names=member_names,
                    provenance_block_ids=prov_id_tuple,
                    graph_epoch=current_epoch,
                )
            )

        await self._persist_communities(summaries)
        self._cached_epoch = current_epoch
        self._cached_communities = list(summaries)
        return summaries

    async def ensure_communities(self) -> list[CommunitySummary]:
        """Return cached or persisted communities for the current graph epoch."""
        current_epoch = await self._db.get_graph_epoch()
        if self._cached_epoch == current_epoch and self._cached_communities:
            return list(self._cached_communities)

        if await self._has_communities_table():
            rows = await self._db.fetch_all(
                "SELECT community_id, level, title, summary, member_entity_ids_json, "
                "provenance_block_ids_json, graph_epoch "
                "FROM graph_communities WHERE graph_epoch = ? "
                "ORDER BY level ASC, community_id ASC",
                (current_epoch,),
            )
            if rows:
                loaded: list[CommunitySummary] = []
                for row in rows:
                    member_ids = _parse_str_tuple(row["member_entity_ids_json"])
                    member_names = tuple(self._entity_name(eid) for eid in member_ids)
                    prov_ids = _parse_str_tuple(row["provenance_block_ids_json"])
                    loaded.append(
                        CommunitySummary(
                            community_id=str(row["community_id"]),
                            level=int(row["level"]),
                            title=str(row["title"]),
                            summary=str(row["summary"]),
                            member_entity_ids=member_ids,
                            member_entity_names=member_names,
                            provenance_block_ids=prov_ids,
                            graph_epoch=int(row["graph_epoch"]),
                        )
                    )
                self._cached_epoch = current_epoch
                self._cached_communities = list(loaded)
                return loaded

        return await self.build_and_persist_communities()

    def _score_community(
        self, comm: CommunitySummary, query_norm: str, query_tokens: set[str]
    ) -> float:
        text_tokens = _tokenize(
            f"{comm.title} {comm.summary} {' '.join(comm.member_entity_names)}"
        )
        overlap_score = 0.0
        if query_tokens and text_tokens:
            overlap = len(query_tokens & text_tokens)
            overlap_score = overlap / len(query_tokens)

        entity_match_score = 0.0
        if query_norm:
            matched_entities = 0
            for name in comm.member_entity_names:
                norm_name = _normalize_text(name)
                if norm_name and norm_name in query_norm:
                    matched_entities += 1
            if matched_entities > 0:
                entity_match_score = min(1.0, matched_entities / 2.0)

        size_prior = min(0.25, 0.05 * len(comm.member_entity_ids))
        provenance_prior = min(0.15, 0.03 * len(comm.provenance_block_ids))
        return round(
            0.5 * overlap_score + 0.35 * entity_match_score + size_prior + provenance_prior,
            6,
        )

    async def global_search(
        self,
        query: str,
        *,
        top_k: int = 6,
        filters: dict[str, Any] | None = None,
        as_of: str | None = None,
    ) -> list[RetrievedChunk]:
        """Rank communities for a global query and return provenance-backed chunks."""
        if top_k <= 0:
            return []

        communities = await self.ensure_communities()
        if not communities:
            return []

        query_norm = _normalize_text(query)
        query_tokens = _tokenize(query)

        scored = [
            (comm, self._score_community(comm, query_norm, query_tokens))
            for comm in communities
        ]
        scored.sort(
            key=lambda item: (
                -item[1],
                -len(item[0].member_entity_ids),
                -len(item[0].provenance_block_ids),
                item[0].community_id,
            )
        )

        all_block_ids = [
            bid for comm, _score in scored for bid in comm.provenance_block_ids
        ]
        block_rows = await self._fetch_blocks_by_ids(all_block_ids)

        results: list[RetrievedChunk] = []
        used_blocks: set[str] = set()

        def _make_chunk(
            comm: CommunitySummary, score: float, bid: str, row: dict[str, Any]
        ) -> RetrievedChunk:
            file_path = str(row["file_path"])
            orig_heading = str(row["heading_path"])
            block_content = _truncate(str(row["content"]), _EXCERPT_CHAR_LIMIT)
            doc_timestamp = (
                str(row["doc_timestamp"]) if row["doc_timestamp"] is not None else None
            )
            return RetrievedChunk(
                block_id=bid,
                doc_id=str(row["doc_id"]),
                file_path=file_path,
                heading_path=f"Community: {comm.title} ({orig_heading})",
                citation=f"{file_path}#{orig_heading}",
                content=f"[{comm.title}] {comm.summary}\nSource excerpt: {block_content}",
                block_hash=str(row["block_hash"]),
                score=float(score),
                source="graph_expansion",
                privacy_level=str(row["privacy_level"]),
                is_local_only=bool(row["is_local_only"]),
                doc_timestamp=doc_timestamp,
                is_superseded=False,
            )

        def _row_allowed(row: dict[str, Any]) -> bool:
            doc_timestamp = (
                str(row["doc_timestamp"]) if row["doc_timestamp"] is not None else None
            )
            return _matches_filters(
                privacy_level=str(row["privacy_level"]),
                is_local_only=bool(row["is_local_only"]),
                source_type=str(row["source_type"]),
                path=str(row["file_path"]),
                doc_timestamp=doc_timestamp,
                filters=filters,
                as_of=as_of,
            )

        # Pass 1: emit one representative provenance chunk per top community.
        for comm, score in scored:
            if len(results) >= top_k:
                break
            for bid in comm.provenance_block_ids:
                if bid in used_blocks:
                    continue
                row = block_rows.get(bid)
                if row is None or not _row_allowed(row):
                    continue
                used_blocks.add(bid)
                results.append(_make_chunk(comm, score, bid, row))
                break

        # Pass 2: if capacity remains, add secondary provenance blocks for top communities.
        if len(results) < top_k:
            for comm, score in scored:
                if len(results) >= top_k:
                    break
                for bid in comm.provenance_block_ids:
                    if len(results) >= top_k:
                        break
                    if bid in used_blocks:
                        continue
                    row = block_rows.get(bid)
                    if row is None or not _row_allowed(row):
                        continue
                    used_blocks.add(bid)
                    results.append(_make_chunk(comm, score * 0.9, bid, row))

        return results
