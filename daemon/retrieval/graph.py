"""Bi-temporal NetworkX knowledge graph and zero-LLM blast-radius solver."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import networkx as nx

if TYPE_CHECKING:
    from daemon.storage.db import DatabaseManager

_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9_]+")

RELATION_CONDUCTANCE: dict[str, float] = {
    "DEPENDS_ON": 1.0,
    "IMPLEMENTS": 0.95,
    "SUPERSEDES": 0.90,
    "CALLS": 0.85,
    "CONTRADICTS": 0.85,
    "DECIDED_BY": 0.80,
    "PART_OF": 0.70,
    "DEFINED_IN": 0.65,
    "REFERENCES": 0.50,
}
_DEFAULT_RELATION_CONDUCTANCE = 0.50
_TPPR_INCOMING_FACTOR = 0.85
_TPPR_CONVERGENCE_EPS = 1e-6
_IMPACT_RELATION_TYPES: frozenset[str] = frozenset({"DEPENDS_ON", "IMPLEMENTS", "CALLS"})


@dataclass(frozen=True)
class GraphEntity:
    """An entity node stored in the knowledge graph."""

    entity_id: str
    canonical_name: str
    entity_type: str
    aliases: tuple[str, ...]
    version_tokens: tuple[str, ...]
    summary: str | None


@dataclass(frozen=True)
class GraphEdge:
    """A bi-temporal directed relation edge backed by a source block."""

    edge_id: str
    src_entity_id: str
    src_name: str
    dst_entity_id: str
    dst_name: str
    relation_type: str
    source_block_id: str
    file_path: str | None
    heading_path: str | None
    weight: float
    authority_weight: float
    valid_from: str | None
    valid_to: str | None
    ingested_at: str
    superseded_by_edge_id: str | None
    is_superseded: bool


@dataclass(frozen=True)
class TraversalResult:
    """Result of a bi-temporal BFS traversal around a root entity."""

    root_entity: GraphEntity | None
    entities: list[GraphEntity]
    edges: list[GraphEdge]
    provenance_block_ids: list[str]
    hops_used: int


@dataclass(frozen=True)
class ImpactedNode:
    """A downstream/dependent entity impacted by a change to a root entity."""

    entity_id: str
    canonical_name: str
    entity_type: str
    hop_distance: int
    via_edge_id: str
    source_block_id: str
    file_path: str | None
    heading_path: str | None
    citation: str | None
    relation_type: str = "DEPENDS_ON"
    symbol_kind: str | None = None
    line_start: int | None = None
    line_end: int | None = None


@dataclass(frozen=True)
class BlastRadiusResult:
    """Deterministic zero-LLM blast-radius analysis over impact edges."""

    root_query: str
    root_entity_ids: list[str]
    root_names: list[str]
    impacted_nodes: list[ImpactedNode]
    impacted_files: list[str]
    chains: list[list[str]]
    elapsed_ms: float
    llm_calls: int = 0


@dataclass(frozen=True)
class TPPRResult:
    """Result of a bi-temporal Personalized PageRank traversal."""

    ranked_entities: list[tuple[GraphEntity, float]]
    ranked_blocks: list[tuple[str, float]]
    edges: list[GraphEdge]
    hops_used: int
    elapsed_ms: float


def _normalize_name(value: str) -> str:
    """Normalize an entity name or alias for case-insensitive lookup."""
    return _WHITESPACE_RE.sub(" ", value.strip().lower())


def _parse_str_tuple(raw: Any) -> tuple[str, ...]:
    """Parse a JSON array string (or sequence) into a tuple of non-empty strings."""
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
    result: list[str] = []
    for item in parsed:
        text = str(item).strip()
        if text:
            result.append(text)
    return tuple(result)


def _format_citation(file_path: str | None, heading_path: str | None) -> str | None:
    """Format a ``file_path#heading_path`` citation when metadata is present."""
    if file_path and heading_path:
        return f"{file_path}#{heading_path}"
    if file_path:
        return file_path
    return None


def _tokenize_text(value: str) -> tuple[str, ...]:
    """Tokenize text into lowercase alphanumeric/underscore word tokens."""
    return tuple(_TOKEN_RE.findall(value.lower()))


def _parse_iso_datetime(value: str | None) -> datetime | None:
    """Parse an ISO-8601 date or timestamp string into a UTC-aware datetime."""
    if not value:
        return None
    raw = value.strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _recency_decay(valid_from: str | None, *, reference_dt: datetime) -> float:
    """Compute a smooth exponential recency decay factor in ``[0.35, 1.0]``."""
    parsed = _parse_iso_datetime(valid_from)
    if parsed is None:
        return 1.0
    age_days = max(0.0, (reference_dt - parsed).total_seconds() / 86_400.0)
    return max(0.35, math.exp(-age_days / 730.0))


class _TrieNode:
    """A single node in the internal word-token prefix trie."""

    __slots__ = ("children", "canonical_ids", "alias_ids")

    def __init__(self) -> None:
        self.children: dict[str, _TrieNode] = {}
        self.canonical_ids: set[str] = set()
        self.alias_ids: set[str] = set()


class _TokenTrie:
    """O(|Q|) word-token prefix trie with longest-match and incremental removal."""

    def __init__(self) -> None:
        self._root = _TrieNode()
        self._entity_terms: dict[str, set[tuple[str, ...]]] = {}

    def insert(self, term: str, entity_id: str, *, is_canonical: bool = True) -> None:
        """Insert a term mapping to ``entity_id`` into the trie."""
        tokens = _tokenize_text(term)
        if not tokens:
            return
        node = self._root
        for token in tokens:
            nxt = node.children.get(token)
            if nxt is None:
                nxt = _TrieNode()
                node.children[token] = nxt
            node = nxt
        if is_canonical:
            node.canonical_ids.add(entity_id)
            node.alias_ids.discard(entity_id)
        elif entity_id not in node.canonical_ids:
            node.alias_ids.add(entity_id)
        self._entity_terms.setdefault(entity_id, set()).add(tokens)

    def remove_entity(self, entity_id: str) -> None:
        """Remove all terms associated with ``entity_id`` and prune empty branches."""
        terms = self._entity_terms.pop(entity_id, None)
        if not terms:
            return
        for tokens in terms:
            path: list[tuple[_TrieNode, str, _TrieNode]] = []
            node = self._root
            missing = False
            for token in tokens:
                child = node.children.get(token)
                if child is None:
                    missing = True
                    break
                path.append((node, token, child))
                node = child
            if missing:
                continue
            node.canonical_ids.discard(entity_id)
            node.alias_ids.discard(entity_id)
            for parent, token, child in reversed(path):
                if child.children or child.canonical_ids or child.alias_ids:
                    break
                del parent.children[token]

    def best_entity_for_term(self, term: str) -> str | None:
        """Return the highest-priority entity ID matching exact ``term`` tokens."""
        tokens = _tokenize_text(term)
        if not tokens:
            return None
        node = self._root
        for token in tokens:
            child = node.children.get(token)
            if child is None:
                return None
            node = child
        if node.canonical_ids:
            return min(node.canonical_ids)
        if node.alias_ids:
            return min(node.alias_ids)
        return None

    def match_text(self, text: str) -> list[str]:
        """Return entity IDs matching ``text`` via greedy longest-match in O(|Q|)."""
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return []
        matched: list[str] = []
        seen: set[str] = set()
        n = len(tokens)
        i = 0
        root = self._root
        while i < n:
            node = root
            best_end = -1
            best_ids: set[str] | None = None
            j = i
            while j < n:
                nxt = node.children.get(tokens[j])
                if nxt is None:
                    break
                node = nxt
                if node.canonical_ids:
                    best_end = j
                    best_ids = node.canonical_ids
                elif node.alias_ids:
                    best_end = j
                    best_ids = node.alias_ids
                j += 1
            if best_ids is not None and best_end >= i:
                for eid in sorted(best_ids):
                    if eid not in seen:
                        seen.add(eid)
                        matched.append(eid)
                i = best_end + 1
            else:
                i += 1
        return matched


class KnowledgeGraph:
    """In-memory bi-temporal NetworkX MultiDiGraph synchronized from SQLite."""

    def __init__(self) -> None:
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self._entities: dict[str, GraphEntity] = {}
        self._edges: dict[str, GraphEdge] = {}
        self._name_to_entity_id: dict[str, str] = {}
        self._block_to_entities: dict[str, set[str]] = {}
        self._block_to_edges: dict[str, list[GraphEdge]] = {}
        self._block_to_symbol: dict[str, tuple[str, str, int, int]] = {}
        self._trie = _TokenTrie()

    async def load_from_db(self, db: DatabaseManager) -> None:
        """Load entities and bi-temporal edges from SQLite into memory."""
        entity_rows = await db.fetch_all(
            "SELECT entity_id, canonical_name, entity_type, aliases_json, "
            "version_tokens_json, summary FROM entities"
        )
        edge_rows = await db.fetch_all(
            "SELECT "
            "e.edge_id, e.src_entity_id, e.dst_entity_id, e.relation_type, "
            "e.source_block_id, e.weight, e.authority_weight, e.valid_from, "
            "e.valid_to, e.ingested_at, e.superseded_by_edge_id, "
            "b.heading_path AS heading_path, d.path AS file_path "
            "FROM edges e "
            "LEFT JOIN blocks b ON e.source_block_id = b.block_id "
            "LEFT JOIN documents d ON b.doc_id = d.doc_id"
        )

        graph = nx.MultiDiGraph()
        entities: dict[str, GraphEntity] = {}
        edges: dict[str, GraphEdge] = {}
        name_to_entity_id: dict[str, str] = {}
        block_to_entities: dict[str, set[str]] = {}
        block_to_edges: dict[str, list[GraphEdge]] = {}
        trie = _TokenTrie()

        for row in entity_rows:
            entity = GraphEntity(
                entity_id=str(row["entity_id"]),
                canonical_name=str(row["canonical_name"]),
                entity_type=str(row["entity_type"]),
                aliases=_parse_str_tuple(row["aliases_json"]),
                version_tokens=_parse_str_tuple(row["version_tokens_json"]),
                summary=str(row["summary"]) if row["summary"] is not None else None,
            )
            entities[entity.entity_id] = entity
            graph.add_node(entity.entity_id, entity=entity)

        # Canonical names take precedence over aliases during lookup resolution.
        for entity in entities.values():
            norm_canonical = _normalize_name(entity.canonical_name)
            if norm_canonical:
                name_to_entity_id[norm_canonical] = entity.entity_id
                trie.insert(norm_canonical, entity.entity_id, is_canonical=True)
        for entity in entities.values():
            for alias in entity.aliases:
                norm_alias = _normalize_name(alias)
                if norm_alias:
                    name_to_entity_id.setdefault(norm_alias, entity.entity_id)
                    trie.insert(norm_alias, entity.entity_id, is_canonical=False)

        for row in edge_rows:
            src_id = str(row["src_entity_id"])
            dst_id = str(row["dst_entity_id"])
            src_entity = entities.get(src_id)
            dst_entity = entities.get(dst_id)
            superseded_raw = row["superseded_by_edge_id"]
            superseded_by = str(superseded_raw) if superseded_raw is not None else None
            valid_from = str(row["valid_from"]) if row["valid_from"] is not None else None
            valid_to = str(row["valid_to"]) if row["valid_to"] is not None else None
            file_path = str(row["file_path"]) if row["file_path"] is not None else None
            heading_path = str(row["heading_path"]) if row["heading_path"] is not None else None

            edge = GraphEdge(
                edge_id=str(row["edge_id"]),
                src_entity_id=src_id,
                src_name=src_entity.canonical_name if src_entity is not None else src_id,
                dst_entity_id=dst_id,
                dst_name=dst_entity.canonical_name if dst_entity is not None else dst_id,
                relation_type=str(row["relation_type"]),
                source_block_id=str(row["source_block_id"]),
                file_path=file_path,
                heading_path=heading_path,
                weight=float(row["weight"]),
                authority_weight=float(row["authority_weight"]),
                valid_from=valid_from,
                valid_to=valid_to,
                ingested_at=str(row["ingested_at"]),
                superseded_by_edge_id=superseded_by,
                is_superseded=superseded_by is not None,
            )
            edges[edge.edge_id] = edge
            graph.add_edge(
                edge.src_entity_id,
                edge.dst_entity_id,
                key=edge.edge_id,
                edge=edge,
                relation_type=edge.relation_type,
                source_block_id=edge.source_block_id,
                weight=edge.weight,
                authority_weight=edge.authority_weight,
            )
            linked = block_to_entities.setdefault(edge.source_block_id, set())
            linked.add(edge.src_entity_id)
            linked.add(edge.dst_entity_id)
            block_to_edges.setdefault(edge.source_block_id, []).append(edge)

        block_to_symbol: dict[str, tuple[str, str, int, int]] = {}
        try:
            symbol_rows = await db.fetch_all(
                "SELECT block_id, qualified_name, symbol_kind, line_start, line_end "
                "FROM code_symbols"
            )
        except sqlite3.OperationalError:
            symbol_rows = []
        for row in symbol_rows:
            block_to_symbol[str(row["block_id"])] = (
                str(row["qualified_name"]),
                str(row["symbol_kind"]),
                int(row["line_start"]),
                int(row["line_end"]),
            )

        # Swap all in-memory structures together so concurrent reads stay consistent.
        self.graph = graph
        self._entities = entities
        self._edges = edges
        self._name_to_entity_id = name_to_entity_id
        self._block_to_entities = block_to_entities
        self._block_to_edges = block_to_edges
        self._block_to_symbol = block_to_symbol
        self._trie = trie

    def _unregister_entity_names(self, entity: GraphEntity) -> None:
        """Drop ``entity`` from the trie and update exact-name fallback mappings."""
        self._trie.remove_entity(entity.entity_id)
        for raw_name in (entity.canonical_name, *entity.aliases):
            norm = _normalize_name(raw_name)
            if not norm or self._name_to_entity_id.get(norm) != entity.entity_id:
                continue
            replacement = self._trie.best_entity_for_term(norm)
            if replacement is not None:
                self._name_to_entity_id[norm] = replacement
            else:
                del self._name_to_entity_id[norm]

    def _rebuild_block_entities(self, block_id: str) -> None:
        """Recompute ``_block_to_entities[block_id]`` from remaining block edges."""
        remaining = self._block_to_edges.get(block_id)
        if not remaining:
            self._block_to_edges.pop(block_id, None)
            self._block_to_entities.pop(block_id, None)
            return
        linked: set[str] = set()
        for edge in remaining:
            linked.add(edge.src_entity_id)
            linked.add(edge.dst_entity_id)
        self._block_to_entities[block_id] = linked

    def _remove_edge_from_indices(self, edge: GraphEdge) -> None:
        """Remove a single edge from ``_edges``, ``graph``, and block lookup maps."""
        self._edges.pop(edge.edge_id, None)
        if self.graph.has_edge(edge.src_entity_id, edge.dst_entity_id, key=edge.edge_id):
            self.graph.remove_edge(edge.src_entity_id, edge.dst_entity_id, key=edge.edge_id)
        block_edges = self._block_to_edges.get(edge.source_block_id)
        if block_edges is not None:
            filtered = [e for e in block_edges if e.edge_id != edge.edge_id]
            if filtered:
                self._block_to_edges[edge.source_block_id] = filtered
            else:
                del self._block_to_edges[edge.source_block_id]
            self._rebuild_block_entities(edge.source_block_id)

    def apply_block_delta(
        self,
        *,
        upserted_entities: Sequence[GraphEntity] = (),
        upserted_edges: Sequence[GraphEdge] = (),
        removed_block_ids: Sequence[str] = (),
        removed_entity_ids: Sequence[str] = (),
        closed_edges: Sequence[tuple[str, str, str | None]] = (),
    ) -> float:
        """Apply incremental in-place mutations without reloading from SQLite."""
        start_ns = time.perf_counter_ns()

        # 1. Remove edges sourced from invalidated/deleted blocks.
        for block_id in removed_block_ids:
            self._block_to_symbol.pop(block_id, None)
            old_edges = self._block_to_edges.pop(block_id, None)
            self._block_to_entities.pop(block_id, None)
            if not old_edges:
                continue
            for old_edge in old_edges:
                self._edges.pop(old_edge.edge_id, None)
                if self.graph.has_edge(
                    old_edge.src_entity_id,
                    old_edge.dst_entity_id,
                    key=old_edge.edge_id,
                ):
                    self.graph.remove_edge(
                        old_edge.src_entity_id,
                        old_edge.dst_entity_id,
                        key=old_edge.edge_id,
                    )

        # 2. Close superseded/expired edges in place.
        for edge_id, valid_to, superseded_by_edge_id in closed_edges:
            existing = self._edges.get(edge_id)
            if existing is None:
                continue
            updated = replace(
                existing,
                valid_to=valid_to,
                superseded_by_edge_id=superseded_by_edge_id,
                is_superseded=True,
            )
            self._edges[edge_id] = updated
            if self.graph.has_edge(
                existing.src_entity_id,
                existing.dst_entity_id,
                key=edge_id,
            ):
                self.graph[existing.src_entity_id][existing.dst_entity_id][edge_id]["edge"] = (
                    updated
                )
            block_edges = self._block_to_edges.get(existing.source_block_id)
            if block_edges is not None:
                for idx, candidate in enumerate(block_edges):
                    if candidate.edge_id == edge_id:
                        block_edges[idx] = updated
                        break

        # 3. Upsert entities and synchronize name lookup + token trie.
        for entity in upserted_entities:
            previous = self._entities.get(entity.entity_id)
            if previous is not None:
                self._unregister_entity_names(previous)
            self._entities[entity.entity_id] = entity
            self.graph.add_node(entity.entity_id, entity=entity)

            norm_canonical = _normalize_name(entity.canonical_name)
            if norm_canonical:
                self._name_to_entity_id[norm_canonical] = entity.entity_id
                self._trie.insert(norm_canonical, entity.entity_id, is_canonical=True)
            for alias in entity.aliases:
                norm_alias = _normalize_name(alias)
                if norm_alias:
                    self._trie.insert(norm_alias, entity.entity_id, is_canonical=False)
                    best = self._trie.best_entity_for_term(norm_alias)
                    if best is not None:
                        self._name_to_entity_id[norm_alias] = best

        # 4. Upsert directed edges keyed by edge_id.
        for edge in upserted_edges:
            prev_edge = self._edges.get(edge.edge_id)
            if prev_edge is not None:
                self._remove_edge_from_indices(prev_edge)
            self._edges[edge.edge_id] = edge
            self.graph.add_edge(
                edge.src_entity_id,
                edge.dst_entity_id,
                key=edge.edge_id,
                edge=edge,
                relation_type=edge.relation_type,
                source_block_id=edge.source_block_id,
                weight=edge.weight,
                authority_weight=edge.authority_weight,
            )
            linked = self._block_to_entities.setdefault(edge.source_block_id, set())
            linked.add(edge.src_entity_id)
            linked.add(edge.dst_entity_id)
            self._block_to_edges.setdefault(edge.source_block_id, []).append(edge)

        # 5. Remove orphan entities and any remaining incident edges.
        for entity_id in removed_entity_ids:
            removed_entity = self._entities.pop(entity_id, None)
            if removed_entity is not None:
                self._unregister_entity_names(removed_entity)
            else:
                self._trie.remove_entity(entity_id)
            if self.graph.has_node(entity_id):
                incident: list[GraphEdge] = []
                for _src, _dst, data in self.graph.out_edges(entity_id, data=True):
                    edge_obj: GraphEdge | None = data.get("edge")
                    if edge_obj is not None:
                        incident.append(edge_obj)
                for _src, _dst, data in self.graph.in_edges(entity_id, data=True):
                    edge_obj = data.get("edge")
                    if edge_obj is not None:
                        incident.append(edge_obj)
                for inc_edge in incident:
                    self._remove_edge_from_indices(inc_edge)
                if self.graph.has_node(entity_id):
                    self.graph.remove_node(entity_id)

        return (time.perf_counter_ns() - start_ns) / 1_000_000.0

    def is_edge_active(self, edge: GraphEdge, *, as_of: str | None = None) -> bool:
        """Return whether an edge is active now or at the given ``as_of`` timestamp."""
        if as_of is None:
            return edge.valid_to is None and edge.superseded_by_edge_id is None
        starts_ok = edge.valid_from is None or edge.valid_from <= as_of
        ends_ok = edge.valid_to is None or edge.valid_to > as_of
        return starts_ok and ends_ok

    def find_entity_id(self, name_or_id: str) -> str | None:
        """Resolve an entity ID from an exact ID, canonical name, or alias."""
        raw = name_or_id.strip()
        if not raw:
            return None
        if raw in self._entities:
            return raw
        normalized = _normalize_name(raw)
        if not normalized:
            return None
        return self._name_to_entity_id.get(normalized)

    def get_entity(self, entity_id: str) -> GraphEntity | None:
        """Return the ``GraphEntity`` for ``entity_id`` if present."""
        return self._entities.get(entity_id)

    def entities_for_blocks(self, block_ids: Sequence[str]) -> list[str]:
        """Return unique entity IDs linked to any edge sourced from ``block_ids``."""
        seen: set[str] = set()
        result: list[str] = []
        for block_id in block_ids:
            linked = self._block_to_entities.get(block_id)
            if not linked:
                continue
            for entity_id in sorted(linked):
                if entity_id not in seen:
                    seen.add(entity_id)
                    result.append(entity_id)
        return result

    def edges_for_block(self, block_id: str) -> list[GraphEdge]:
        """Return edges whose ``source_block_id`` equals ``block_id``."""
        return list(self._block_to_edges.get(block_id, ()))

    def match_entities_in_text(self, text: str) -> list[str]:
        """Return entity IDs whose canonical name or alias appears in ``text``."""
        return self._trie.match_text(text)

    def has_active_supersedes_edge(
        self,
        entity_id: str,
        *,
        after_ingested_at: str,
        exclude_block_id: str,
        as_of: str | None = None,
    ) -> bool:
        """Return whether a newer active ``SUPERSEDES`` edge targets ``entity_id``."""
        if not self.graph.has_node(entity_id):
            return False
        for _src, _dst, data in self.graph.in_edges(entity_id, data=True):
            edge: GraphEdge | None = data.get("edge")
            if edge is None:
                continue
            if edge.relation_type.upper() != "SUPERSEDES":
                continue
            if edge.source_block_id == exclude_block_id:
                continue
            if not self.is_edge_active(edge, as_of=as_of):
                continue
            if edge.ingested_at > after_ingested_at:
                return True
        return False

    def traverse_entity(
        self,
        entity_name: str,
        *,
        hops: int = 2,
        relation_types: Sequence[str] | None = None,
        active_only: bool = True,
        as_of: str | None = None,
    ) -> TraversalResult:
        """Perform a bi-temporal BFS traversal around ``entity_name``."""
        root_id = self.find_entity_id(entity_name)
        if root_id is None:
            return TraversalResult(
                root_entity=None,
                entities=[],
                edges=[],
                provenance_block_ids=[],
                hops_used=0,
            )

        root_entity = self._entities[root_id]
        if hops <= 0:
            return TraversalResult(
                root_entity=root_entity,
                entities=[root_entity],
                edges=[],
                provenance_block_ids=[],
                hops_used=0,
            )

        allowed_relations: set[str] | None = (
            {rel.upper() for rel in relation_types} if relation_types is not None else None
        )

        visited_entities: dict[str, GraphEntity] = {root_id: root_entity}
        seen_edges: dict[str, GraphEdge] = {}
        queue: deque[tuple[str, int]] = deque([(root_id, 0)])
        hops_used = 0

        while queue:
            current_id, depth = queue.popleft()
            if depth >= hops:
                continue

            incident_edges: list[GraphEdge] = []
            for _src, _dst, data in self.graph.out_edges(current_id, data=True):
                edge_obj: GraphEdge | None = data.get("edge")
                if edge_obj is not None:
                    incident_edges.append(edge_obj)
            for _src, _dst, data in self.graph.in_edges(current_id, data=True):
                edge_obj = data.get("edge")
                if edge_obj is not None:
                    incident_edges.append(edge_obj)

            filtered_edges: list[GraphEdge] = []
            for edge in incident_edges:
                if (
                    allowed_relations is not None
                    and edge.relation_type.upper() not in allowed_relations
                ):
                    continue
                if active_only and not self.is_edge_active(edge, as_of=as_of):
                    continue
                filtered_edges.append(edge)

            filtered_edges.sort(
                key=lambda e: (
                    not self.is_edge_active(e, as_of=as_of),
                    -e.authority_weight,
                    -e.weight,
                    e.edge_id,
                )
            )

            for edge in filtered_edges:
                if edge.edge_id not in seen_edges:
                    seen_edges[edge.edge_id] = edge
                    hops_used = max(hops_used, depth + 1)
                neighbor_id = (
                    edge.dst_entity_id
                    if edge.src_entity_id == current_id
                    else edge.src_entity_id
                )
                if neighbor_id not in visited_entities and neighbor_id in self._entities:
                    visited_entities[neighbor_id] = self._entities[neighbor_id]
                    queue.append((neighbor_id, depth + 1))

        ordered_edges = sorted(
            seen_edges.values(),
            key=lambda e: (
                not self.is_edge_active(e, as_of=as_of),
                -e.authority_weight,
                -e.weight,
                e.edge_id,
            ),
        )

        provenance_block_ids: list[str] = []
        seen_blocks: set[str] = set()
        for edge in ordered_edges:
            if edge.source_block_id not in seen_blocks:
                seen_blocks.add(edge.source_block_id)
                provenance_block_ids.append(edge.source_block_id)

        return TraversalResult(
            root_entity=root_entity,
            entities=list(visited_entities.values()),
            edges=ordered_edges,
            provenance_block_ids=provenance_block_ids,
            hops_used=hops_used,
        )

    def _active_incident_edges(
        self,
        entity_id: str,
        *,
        active_only: bool,
        as_of: str | None,
    ) -> list[tuple[GraphEdge, str, float]]:
        """Return ``(edge, neighbor_id, direction_factor)`` for incident edges."""
        if not self.graph.has_node(entity_id):
            return []
        results: list[tuple[GraphEdge, str, float]] = []
        for _src, dst, data in self.graph.out_edges(entity_id, data=True):
            edge_obj: GraphEdge | None = data.get("edge")
            if edge_obj is None:
                continue
            if active_only and not self.is_edge_active(edge_obj, as_of=as_of):
                continue
            results.append((edge_obj, str(dst), 1.0))
        for src, _dst, data in self.graph.in_edges(entity_id, data=True):
            edge_obj = data.get("edge")
            if edge_obj is None:
                continue
            if active_only and not self.is_edge_active(edge_obj, as_of=as_of):
                continue
            results.append((edge_obj, str(src), _TPPR_INCOMING_FACTOR))
        return results

    def traverse_tppr(
        self,
        seed_weights: Mapping[str, float],
        *,
        alpha: float = 0.80,
        max_iter: int = 25,
        max_hops: int = 3,
        top_k_entities: int = 12,
        active_only: bool = True,
        as_of: str | None = None,
    ) -> TPPRResult:
        """Run hub-damped bi-temporal Personalized PageRank around seed entities."""
        start_ns = time.perf_counter_ns()

        resolved_weights: dict[str, float] = {}
        for key, raw_weight in seed_weights.items():
            weight = float(raw_weight)
            if weight <= 0.0:
                continue
            eid = self.find_entity_id(key)
            if eid is None:
                continue
            resolved_weights[eid] = resolved_weights.get(eid, 0.0) + weight

        total_seed = sum(resolved_weights.values())
        if not resolved_weights or total_seed <= 0.0:
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return TPPRResult(
                ranked_entities=[],
                ranked_blocks=[],
                edges=[],
                hops_used=0,
                elapsed_ms=elapsed_ms,
            )

        personalization: dict[str, float] = {
            eid: w / total_seed for eid, w in resolved_weights.items()
        }
        seed_set = set(personalization.keys())

        if max_hops <= 0:
            ranked_seeds = sorted(
                ((self._entities[eid], score) for eid, score in personalization.items()),
                key=lambda item: (-item[1], item[0].canonical_name, item[0].entity_id),
            )
            if top_k_entities >= 0:
                ranked_seeds = ranked_seeds[:top_k_entities]
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return TPPRResult(
                ranked_entities=ranked_seeds,
                ranked_blocks=[],
                edges=[],
                hops_used=0,
                elapsed_ms=elapsed_ms,
            )

        # 1. Extract local induced neighborhood within max_hops around seeds.
        local_nodes: set[str] = set(seed_set)
        traversed_edges: dict[str, GraphEdge] = {}
        incident_cache: dict[str, list[tuple[GraphEdge, str, float]]] = {}
        queue: deque[tuple[str, int]] = deque((eid, 0) for eid in seed_set)
        hops_used = 0

        while queue:
            current_id, depth = queue.popleft()
            if depth >= max_hops:
                continue
            incident = incident_cache.get(current_id)
            if incident is None:
                incident = self._active_incident_edges(
                    current_id, active_only=active_only, as_of=as_of
                )
                incident_cache[current_id] = incident
            for edge, neighbor_id, _dir_factor in incident:
                if neighbor_id not in self._entities:
                    continue
                if edge.edge_id not in traversed_edges:
                    traversed_edges[edge.edge_id] = edge
                    hops_used = max(hops_used, depth + 1)
                if neighbor_id not in local_nodes:
                    local_nodes.add(neighbor_id)
                    queue.append((neighbor_id, depth + 1))

        # 2. Compute active full-graph degree for hub damping on every local node.
        reference_dt = _parse_iso_datetime(as_of) or datetime.now(UTC)
        active_degree: dict[str, float] = {}
        for node_id in local_nodes:
            incident = incident_cache.get(node_id)
            if incident is None:
                incident = self._active_incident_edges(
                    node_id, active_only=active_only, as_of=as_of
                )
                incident_cache[node_id] = incident
            active_degree[node_id] = float(max(1, len(incident)))

        # 3. Build hub-damped, relation-weighted, recency-decayed transition matrix.
        transitions: dict[str, list[tuple[str, float]]] = {}
        dangling_nodes: list[str] = []
        edge_weight_cache: dict[str, float] = {}

        for edge_id, edge in traversed_edges.items():
            cond = RELATION_CONDUCTANCE.get(
                edge.relation_type.upper(), _DEFAULT_RELATION_CONDUCTANCE
            )
            decay = _recency_decay(edge.valid_from, reference_dt=reference_dt)
            edge_weight_cache[edge_id] = cond * max(0.1, edge.authority_weight) * decay

        for node_id in local_nodes:
            pair_weights: dict[str, float] = {}
            for edge, neighbor_id, dir_factor in incident_cache[node_id]:
                if neighbor_id not in local_nodes or neighbor_id == node_id:
                    continue
                base_w = edge_weight_cache.get(edge.edge_id)
                if base_w is None:
                    continue
                conductance = dir_factor * base_w / math.sqrt(active_degree[neighbor_id])
                if conductance > 0.0:
                    pair_weights[neighbor_id] = pair_weights.get(neighbor_id, 0.0) + conductance

            total_w = sum(pair_weights.values())
            if total_w <= 0.0:
                dangling_nodes.append(node_id)
                transitions[node_id] = []
            else:
                transitions[node_id] = [
                    (nbr_id, w / total_w) for nbr_id, w in pair_weights.items()
                ]

        # 4. Run power-iteration Personalized PageRank.
        clamped_alpha = min(1.0, max(0.0, alpha))
        scores: dict[str, float] = {
            node_id: personalization.get(node_id, 0.0) for node_id in local_nodes
        }
        teleport_base = 1.0 - clamped_alpha

        for _ in range(max(0, max_iter)):
            dangling_mass = sum(scores[nid] for nid in dangling_nodes)
            teleport_factor = teleport_base + clamped_alpha * dangling_mass
            next_scores: dict[str, float] = {
                node_id: teleport_factor * personalization.get(node_id, 0.0)
                for node_id in local_nodes
            }
            for node_id, node_score in scores.items():
                if node_score <= 0.0:
                    continue
                pushed = clamped_alpha * node_score
                for nbr_id, prob in transitions[node_id]:
                    next_scores[nbr_id] += pushed * prob
            residual = sum(abs(next_scores[nid] - scores[nid]) for nid in local_nodes)
            scores = next_scores
            if residual < _TPPR_CONVERGENCE_EPS:
                break

        # 5. Rank entities, provenance blocks, and traversed edges.
        ranked_entities_all = [
            (self._entities[nid], score)
            for nid, score in scores.items()
            if score > 0.0 and nid in self._entities
        ]
        ranked_entities_all.sort(
            key=lambda item: (-item[1], item[0].canonical_name, item[0].entity_id)
        )
        ranked_entities = (
            ranked_entities_all[:top_k_entities]
            if top_k_entities >= 0
            else ranked_entities_all
        )

        block_scores: dict[str, float] = {}
        edge_rank_scores: dict[str, float] = {}
        for edge_id, edge in traversed_edges.items():
            cond = RELATION_CONDUCTANCE.get(
                edge.relation_type.upper(), _DEFAULT_RELATION_CONDUCTANCE
            )
            src_score = scores.get(edge.src_entity_id, 0.0)
            dst_score = scores.get(edge.dst_entity_id, 0.0)
            src_factor = 0.5 if edge.src_entity_id in seed_set else 1.0
            dst_factor = 0.5 if edge.dst_entity_id in seed_set else 1.0
            active_bonus = 1.0 if self.is_edge_active(edge, as_of=as_of) else 0.5
            edge_score = (
                (src_score * src_factor + dst_score * dst_factor)
                * cond
                * max(0.1, edge.authority_weight)
                * active_bonus
            )
            edge_rank_scores[edge_id] = edge_score
            if edge_score > block_scores.get(edge.source_block_id, 0.0):
                block_scores[edge.source_block_id] = edge_score

        ranked_blocks = sorted(block_scores.items(), key=lambda item: (-item[1], item[0]))
        ordered_edges = sorted(
            traversed_edges.values(),
            key=lambda e: (
                not self.is_edge_active(e, as_of=as_of),
                -edge_rank_scores.get(e.edge_id, 0.0),
                -e.authority_weight,
                e.edge_id,
            ),
        )

        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        return TPPRResult(
            ranked_entities=ranked_entities,
            ranked_blocks=ranked_blocks,
            edges=ordered_edges,
            hops_used=hops_used,
            elapsed_ms=elapsed_ms,
        )

    def analyze_impact(
        self,
        entity_or_block_id: str,
        *,
        max_hops: int = 3,
        active_only: bool = True,
    ) -> BlastRadiusResult:
        """Deterministically trace dependents via incoming impact edges."""
        start_ns = time.perf_counter_ns()

        resolved_eid = self.find_entity_id(entity_or_block_id)
        if resolved_eid is not None:
            root_entity_ids = [resolved_eid]
        elif entity_or_block_id in self._block_to_entities:
            root_entity_ids = sorted(self._block_to_entities[entity_or_block_id])
        else:
            root_entity_ids = []

        root_names = [
            self._entities[eid].canonical_name
            for eid in root_entity_ids
            if eid in self._entities
        ]

        if not root_entity_ids or max_hops <= 0:
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return BlastRadiusResult(
                root_query=entity_or_block_id,
                root_entity_ids=root_entity_ids,
                root_names=root_names,
                impacted_nodes=[],
                impacted_files=[],
                chains=[],
                elapsed_ms=elapsed_ms,
                llm_calls=0,
            )

        visited: set[str] = set(root_entity_ids)
        impacted_nodes: list[ImpactedNode] = []
        chain_entries: list[tuple[int, list[str]]] = []
        extended_indices: set[int] = set()
        queue: deque[tuple[str, int, list[str], int | None]] = deque()

        for eid in root_entity_ids:
            entity = self._entities.get(eid)
            if entity is None:
                continue
            queue.append((eid, 0, [entity.canonical_name], None))

        while queue:
            current_id, depth, chain, parent_chain_idx = queue.popleft()
            if depth >= max_hops or not self.graph.has_node(current_id):
                continue

            incoming_edges: list[GraphEdge] = []
            for _src, _dst, data in self.graph.in_edges(current_id, data=True):
                edge_obj: GraphEdge | None = data.get("edge")
                if edge_obj is None:
                    continue
                if edge_obj.relation_type.upper() not in _IMPACT_RELATION_TYPES:
                    continue
                if active_only and not self.is_edge_active(edge_obj):
                    continue
                incoming_edges.append(edge_obj)

            incoming_edges.sort(
                key=lambda e: (-e.authority_weight, -e.weight, e.src_name, e.edge_id)
            )

            for edge in incoming_edges:
                dependent_id = edge.src_entity_id
                if dependent_id in visited or dependent_id not in self._entities:
                    continue
                visited.add(dependent_id)
                dep_entity = self._entities[dependent_id]
                hop_distance = depth + 1
                new_chain = [*chain, dep_entity.canonical_name]
                chain_idx = len(chain_entries)
                chain_entries.append((chain_idx, new_chain))
                if parent_chain_idx is not None:
                    extended_indices.add(parent_chain_idx)

                symbol_meta = self._block_to_symbol.get(edge.source_block_id)
                impacted_nodes.append(
                    ImpactedNode(
                        entity_id=dep_entity.entity_id,
                        canonical_name=dep_entity.canonical_name,
                        entity_type=dep_entity.entity_type,
                        hop_distance=hop_distance,
                        via_edge_id=edge.edge_id,
                        source_block_id=edge.source_block_id,
                        file_path=edge.file_path,
                        heading_path=edge.heading_path,
                        citation=_format_citation(edge.file_path, edge.heading_path),
                        relation_type=edge.relation_type,
                        symbol_kind=symbol_meta[1] if symbol_meta is not None else None,
                        line_start=symbol_meta[2] if symbol_meta is not None else None,
                        line_end=symbol_meta[3] if symbol_meta is not None else None,
                    )
                )
                queue.append((dependent_id, hop_distance, new_chain, chain_idx))

        chains = [
            chain for idx, chain in chain_entries if idx not in extended_indices
        ]
        impacted_files = sorted(
            {node.file_path for node in impacted_nodes if node.file_path}
        )
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

        return BlastRadiusResult(
            root_query=entity_or_block_id,
            root_entity_ids=root_entity_ids,
            root_names=root_names,
            impacted_nodes=impacted_nodes,
            impacted_files=impacted_files,
            chains=chains,
            elapsed_ms=elapsed_ms,
            llm_calls=0,
        )

    def summary(self) -> dict[str, Any]:
        """Return compact graph statistics and top-10 entities by degree."""
        active_edge_count = sum(
            1 for edge in self._edges.values() if self.is_edge_active(edge)
        )
        superseded_edge_count = sum(
            1 for edge in self._edges.values() if edge.is_superseded
        )

        ranked_entities: list[tuple[int, str, GraphEntity]] = []
        for entity_id, entity in self._entities.items():
            degree = int(self.graph.degree(entity_id)) if self.graph.has_node(entity_id) else 0
            ranked_entities.append((-degree, entity.canonical_name, entity))
        ranked_entities.sort(key=lambda item: (item[0], item[1]))

        top_entities = [
            {
                "entity_id": entity.entity_id,
                "canonical_name": entity.canonical_name,
                "entity_type": entity.entity_type,
                "degree": -neg_degree,
            }
            for neg_degree, _name, entity in ranked_entities[:10]
        ]

        return {
            "node_count": int(self.graph.number_of_nodes()),
            "edge_count": len(self._edges),
            "active_edge_count": active_edge_count,
            "superseded_edge_count": superseded_edge_count,
            "top_entities": top_entities,
        }
