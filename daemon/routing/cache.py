"""Provenance- and epoch-safe semantic cache (PRD FR-3.4)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np

from daemon.retrieval.embedder import BaseEmbedder
from daemon.storage.db import DatabaseManager
from daemon.storage.vector_store import VectorStore

_SQLITE_IN_CHUNK_SIZE = 500
_GRAPH_INVALIDATION_RELATIONS = ("CONTRADICTS", "SUPERSEDES")


@dataclass(frozen=True)
class CacheLookupResult:
    """Outcome of a provenance- and epoch-validated cache lookup."""

    hit: bool
    cache_id: str | None = None
    response: dict[str, Any] | None = None
    similarity: float = 0.0
    invalidated_ids: tuple[str, ...] = ()
    invalidation_reason: str | None = None


def _load_str_list(raw: Any) -> list[str]:
    """Parse a JSON array column into a list of strings."""
    if not raw:
        return []
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        return []
    return [str(item) for item in parsed]


def _parse_iso_timestamp(value: str) -> datetime:
    """Parse an ISO 8601 timestamp into an aware UTC datetime."""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def compute_cache_scope_key(
    *,
    filters: Mapping[str, Any] | None = None,
    as_of: str | None = None,
    allow_local_only: bool = True,
    mode: str = "hybrid",
) -> str:
    """Compute a stable partition key for temporal/filter/privacy cache scopes."""
    if filters is None and as_of is None and allow_local_only is True and mode == "hybrid":
        return "default"
    payload = {
        "allow_local_only": bool(allow_local_only),
        "as_of": as_of,
        "filters": filters or {},
        "mode": mode,
    }
    canonical = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


class EpochSafeSemanticCache:
    """Semantic response cache guarded by provenance, corpus, and graph epochs."""

    def __init__(
        self,
        db: DatabaseManager,
        embedder: BaseEmbedder,
        *,
        sim_threshold: float = 0.96,
        invalidation_sim: float = 0.80,
        max_entries: int = 1024,
        ttl_seconds: float | None = None,
    ) -> None:
        self.db = db
        self.embedder = embedder
        self.sim_threshold = float(sim_threshold)
        self.invalidation_sim = float(invalidation_sim)
        self.max_entries = int(max_entries)
        self.ttl_seconds = float(ttl_seconds) if ttl_seconds is not None else None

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
        """Return a cached response only if all provenance and epoch invariants hold."""
        effective_allow_local_only = allow_local_only and not bool(
            (filters or {}).get("exclude_local_only", False)
        )
        effective_scope = scope_key or compute_cache_scope_key(
            filters=filters,
            as_of=as_of,
            allow_local_only=effective_allow_local_only,
            mode=mode,
        )
        q_vec = (
            query_embedding
            if query_embedding is not None
            else await asyncio.to_thread(self.embedder.embed_query, query)
        )
        candidates = await asyncio.to_thread(
            self.db.vector_store.search_cache_vectors,
            q_vec,
            top_k=10,
        )

        current_corpus_epoch = await self.db.get_corpus_epoch()
        current_graph_epoch = await self.db.get_graph_epoch()

        invalidated: list[str] = []
        last_reason: str | None = None

        for cand in candidates:
            if cand.score < self.sim_threshold:
                continue

            cache_id = str(cand.item_id)
            row = await self.db.fetch_one(
                "SELECT cache_id, response_json, cited_block_hashes_json, "
                "cited_entity_ids_json, corpus_epoch, graph_epoch, created_at, "
                "scope_key, privacy_level, last_accessed_at "
                "FROM semantic_cache WHERE cache_id = ?",
                (cache_id,),
            )
            if row is None:
                await self.invalidate(cache_id)
                continue

            # Scope isolation: never delete or use candidates from another scope.
            if str(row["scope_key"] or "default") != effective_scope:
                continue

            # Hard #local-only isolation: respect privacy level before any hit.
            if (
                not effective_allow_local_only
                and str(row["privacy_level"] or "standard") == "local_only"
            ):
                continue

            cited_hashes = _load_str_list(row["cited_block_hashes_json"])
            cited_hash_set = set(cited_hashes)
            cited_entity_ids = _load_str_list(row["cited_entity_ids_json"])
            cached_corpus_epoch = int(row["corpus_epoch"])
            cached_graph_epoch = int(row["graph_epoch"])
            created_at = str(row["created_at"])

            # TTL check: expire entries older than the configured lifetime.
            if self.ttl_seconds is not None:
                created_dt = _parse_iso_timestamp(created_at)
                if (datetime.now(UTC) - created_dt).total_seconds() > self.ttl_seconds:
                    await self.invalidate(cache_id)
                    invalidated.append(cache_id)
                    last_reason = "ttl_expired"
                    continue

            # Invariant (a): every cited block hash must still exist unchanged.
            if not await self._all_cited_blocks_exist(cited_hash_set):
                await self.invalidate(cache_id)
                invalidated.append(cache_id)
                last_reason = "cited_block_changed"
                continue

            # Invariant (b): no newly added/updated non-cited block is
            # semantically close to the cached query.
            if current_corpus_epoch > cached_corpus_epoch:
                new_blocks = await self.db.fetch_all(
                    "SELECT block_id, block_hash FROM blocks WHERE updated_at >= ?",
                    (created_at,),
                )
                new_block_ids = {
                    str(block["block_id"])
                    for block in new_blocks
                    if str(block["block_hash"]) not in cited_hash_set
                }
                if new_block_ids:
                    nearby = await asyncio.to_thread(
                        self.db.vector_store.search_block_vectors,
                        q_vec,
                        top_k=5,
                        allowed_block_ids=new_block_ids,
                    )
                    if any(hit.score >= self.invalidation_sim for hit in nearby):
                        await self.invalidate(cache_id)
                        invalidated.append(cache_id)
                        last_reason = "new_semantically_close_block"
                        continue

            # Invariant (c): no touching graph edge (or contradiction/supersession)
            # was created/updated at or after the cache entry.
            if (
                current_graph_epoch > cached_graph_epoch
                and cited_entity_ids
                and await self._has_new_graph_edge(cited_entity_ids, created_at)
            ):
                await self.invalidate(cache_id)
                invalidated.append(cache_id)
                last_reason = "cited_entity_graph_changed"
                continue

            response_raw = row["response_json"]
            response: Any = json.loads(response_raw)
            if not isinstance(response, dict):
                response = {}
            await self.db.execute_write(
                "UPDATE semantic_cache SET last_accessed_at = ? WHERE cache_id = ?",
                (datetime.now(UTC).isoformat(), cache_id),
            )
            return CacheLookupResult(
                hit=True,
                cache_id=cache_id,
                response=response,
                similarity=float(cand.score),
                invalidated_ids=tuple(invalidated),
            )

        return CacheLookupResult(
            hit=False,
            invalidated_ids=tuple(invalidated),
            invalidation_reason=last_reason,
        )

    async def _all_cited_blocks_exist(self, cited_hashes: set[str]) -> bool:
        """Return True when every cited block hash still exists in ``blocks``."""
        if not cited_hashes:
            return True
        hashes = list(cited_hashes)
        found: set[str] = set()
        for idx in range(0, len(hashes), _SQLITE_IN_CHUNK_SIZE):
            chunk = hashes[idx : idx + _SQLITE_IN_CHUNK_SIZE]
            placeholders = ",".join("?" for _ in chunk)
            rows = await self.db.fetch_all(
                f"SELECT DISTINCT block_hash FROM blocks WHERE block_hash IN ({placeholders})",
                tuple(chunk),
            )
            for row in rows:
                found.add(str(row["block_hash"]))
        return found == cited_hashes

    async def _has_new_graph_edge(self, cited_entity_ids: Sequence[str], created_at: str) -> bool:
        """Check for a newly created/updated edge touching cited entities."""
        ids = list(dict.fromkeys(cited_entity_ids))
        if not ids:
            return False
        placeholders = ",".join("?" for _ in ids)
        relation_placeholders = ",".join("?" for _ in _GRAPH_INVALIDATION_RELATIONS)
        sql = (
            "SELECT 1 FROM edges WHERE "
            f"(src_entity_id IN ({placeholders}) OR dst_entity_id IN ({placeholders}) "
            f"OR relation_type IN ({relation_placeholders})) "
            "AND (created_at >= ? OR ingested_at >= ?) LIMIT 1"
        )
        params = (
            *ids,
            *ids,
            *_GRAPH_INVALIDATION_RELATIONS,
            created_at,
            created_at,
        )
        row = await self.db.fetch_one(sql, params)
        return row is not None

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
        """Persist a response with its provenance, epochs, and query embedding."""
        effective_allow_local_only = allow_local_only and not bool(
            (filters or {}).get("exclude_local_only", False)
        )
        effective_scope = scope_key or compute_cache_scope_key(
            filters=filters,
            as_of=as_of,
            allow_local_only=effective_allow_local_only,
            mode=mode,
        )
        q_vec = (
            query_embedding
            if query_embedding is not None
            else await asyncio.to_thread(self.embedder.embed_query, query)
        )
        response_json = json.dumps(response)
        hashes_json = json.dumps(list(cited_block_hashes))
        entities_json = json.dumps(list(cited_entity_ids))
        cache_id = str(uuid.uuid4())
        now = datetime.now(UTC).isoformat()

        def _tx(conn: sqlite3.Connection, vector_store: VectorStore) -> str:
            corpus_row = conn.execute(
                "SELECT value FROM index_metadata WHERE key = ?",
                ("corpus_epoch",),
            ).fetchone()
            graph_row = conn.execute(
                "SELECT value FROM index_metadata WHERE key = ?",
                ("graph_epoch",),
            ).fetchone()
            corpus_epoch = int(corpus_row["value"]) if corpus_row is not None else 0
            graph_epoch = int(graph_row["value"]) if graph_row is not None else 0

            conn.execute(
                "INSERT INTO semantic_cache("
                "cache_id, query_text, response_json, cited_block_hashes_json, "
                "cited_entity_ids_json, corpus_epoch, graph_epoch, created_at, "
                "scope_key, privacy_level, last_accessed_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    cache_id,
                    query,
                    response_json,
                    hashes_json,
                    entities_json,
                    corpus_epoch,
                    graph_epoch,
                    now,
                    effective_scope,
                    privacy_level,
                    now,
                ),
            )
            vector_store.upsert_cache_vector(cache_id, q_vec)

            count_row = conn.execute("SELECT COUNT(*) AS count FROM semantic_cache").fetchone()
            total = int(count_row["count"]) if count_row is not None else 0
            excess = total - self.max_entries
            if excess > 0:
                evicted_rows = conn.execute(
                    "SELECT cache_id FROM semantic_cache "
                    "ORDER BY COALESCE(last_accessed_at, created_at) ASC LIMIT ?",
                    (excess,),
                ).fetchall()
                for evicted_row in evicted_rows:
                    evicted_id = str(evicted_row["cache_id"])
                    conn.execute(
                        "DELETE FROM semantic_cache WHERE cache_id = ?",
                        (evicted_id,),
                    )
                    vector_store.delete_cache_vector(evicted_id)
            return cache_id

        return await self.db.run_write(_tx)

    async def invalidate(self, cache_id: str) -> None:
        """Atomically delete a cache entry and its vector from storage."""

        def _tx(conn: sqlite3.Connection, vector_store: VectorStore) -> None:
            conn.execute("DELETE FROM semantic_cache WHERE cache_id = ?", (cache_id,))
            vector_store.delete_cache_vector(cache_id)

        await self.db.run_write(_tx)
