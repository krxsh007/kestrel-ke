"""Block-level SHA-256 delta ingestion engine for Kestrel (`kestrel-ke`)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sqlite3
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from daemon.config import EngineConfig, PrivacyLevel
from daemon.ingestion.chunker import BlockCandidate, chunk_document
from daemon.ingestion.code_ast import ExtractedCodeSymbol, normalize_identifier_phrase
from daemon.ingestion.parsers import (
    SUPPORTED_EXTENSIONS,
    ParsedDocument,
    ParseError,
    parse_file,
    parse_web_clip,
)
from daemon.ingestion.sandbox import PathSandbox, SecurityError
from daemon.retrieval.embedder import BaseEmbedder
from daemon.storage.db import DatabaseManager
from daemon.storage.vector_store import VectorStore

if TYPE_CHECKING:
    from daemon.retrieval.graph import KnowledgeGraph

logger = logging.getLogger(__name__)

IngestionStatus = Literal["indexed", "unchanged", "error", "deleted"]

_SQLITE_IN_CHUNK_SIZE = 500
_WHITESPACE_RE = re.compile(r"\s+")
_DOC_DEPENDENCY_TYPES: frozenset[str] = frozenset({"Decision", "Project", "Tool", "Concept"})
_PART_HEADING_PREFIX_RE = re.compile(r"^(.*) \[part \d+\]$")
_QUALIFIED_SPLIT_RE = re.compile(r"(?:\.|::)")

_PRIVACY_RANK: dict[PrivacyLevel, int] = {
    "standard": 0,
    "confidential": 1,
    "local_only": 2,
}


@dataclass(frozen=True)
class IngestionResult:
    """Outcome of ingesting, updating, or deleting a document."""

    doc_id: str | None
    path: str
    status: IngestionStatus
    blocks_total: int = 0
    blocks_embedded: int = 0
    blocks_unchanged: int = 0
    blocks_deleted: int = 0
    corpus_epoch: int = 0
    elapsed_ms: float = 0.0
    error: str | None = None


def merge_privacy(folder_privacy: PrivacyLevel, doc_privacy: PrivacyLevel) -> PrivacyLevel:
    """Return the strictest privacy tier between folder and document settings."""
    if _PRIVACY_RANK[doc_privacy] > _PRIVACY_RANK[folder_privacy]:
        return doc_privacy
    return folder_privacy


def _utc_now_iso() -> str:
    """Return the current UTC timestamp as an ISO 8601 string."""
    return datetime.now(UTC).isoformat()


def _bump_epoch_in_tx(conn: sqlite3.Connection, key: str, now: str) -> int:
    """Atomically increment an epoch counter inside an open SQLite transaction."""
    row = conn.execute("SELECT value FROM index_metadata WHERE key = ?", (key,)).fetchone()
    current = int(row["value"]) if row is not None else 0
    updated = current + 1
    conn.execute(
        "INSERT INTO index_metadata(key, value, updated_at) VALUES (?, ?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
        (key, str(updated), now),
    )
    return updated


def _count_edges_for_blocks(conn: sqlite3.Connection, block_ids: Sequence[str]) -> int:
    """Count edges referencing any of the given block IDs."""
    total = 0
    for idx in range(0, len(block_ids), _SQLITE_IN_CHUNK_SIZE):
        chunk = block_ids[idx : idx + _SQLITE_IN_CHUNK_SIZE]
        placeholders = ",".join("?" for _ in chunk)
        row = conn.execute(
            f"SELECT COUNT(*) AS cnt FROM edges WHERE source_block_id IN ({placeholders})",
            tuple(chunk),
        ).fetchone()
        if row is not None:
            total += int(row["cnt"])
    return total


def _gc_orphan_entities(conn: sqlite3.Connection) -> int:
    """Delete degree-0 orphan entities and return the number removed."""
    cur = conn.execute(
        "DELETE FROM entities WHERE entity_id NOT IN ("
        "SELECT src_entity_id FROM edges UNION SELECT dst_entity_id FROM edges"
        ")"
    )
    return int(cur.rowcount) if cur.rowcount is not None and cur.rowcount > 0 else 0


def _resolve_path_unchecked(path: Path | str) -> Path:
    """Expand and resolve a path without requiring it to exist on disk."""
    return Path(path).expanduser().resolve(strict=False)


def _path_exists(path_str: str) -> bool:
    """Check whether a filesystem path exists."""
    return Path(path_str).exists()


def _normalize_entity_key(value: str) -> str:
    """Normalize an entity name or alias for deterministic case-insensitive lookup."""
    return _WHITESPACE_RE.sub(" ", value.strip().lower())


def _parse_aliases_json(raw: Any) -> list[str]:
    """Decode an ``aliases_json`` column into a list of non-empty strings."""
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item).strip() for item in parsed if str(item).strip()]


def _has_table(conn: sqlite3.Connection, table_name: str) -> bool:
    """Return True when ``table_name`` exists in the SQLite schema."""
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def _contains_term_boundary(haystack: str, needle: str) -> bool:
    """Return True if normalized ``needle`` appears on word boundaries in ``haystack``."""
    if len(needle) < 3 or not haystack:
        return False
    pattern = rf"(?<![a-z0-9_]){re.escape(needle)}(?![a-z0-9_])"
    return re.search(pattern, haystack) is not None


def _match_symbols_to_blocks(
    symbols: Sequence[ExtractedCodeSymbol],
    committed_blocks: Sequence[sqlite3.Row],
) -> list[tuple[ExtractedCodeSymbol, str]]:
    """Pair each extracted code symbol with its committed SQLite ``block_id``."""
    by_heading: dict[str, deque[str]] = defaultdict(deque)
    by_base_heading: dict[str, str] = {}
    block_spans: list[tuple[str, int, int]] = []

    for row in committed_blocks:
        block_id = str(row["block_id"])
        heading = str(row["heading_path"])
        by_heading[heading].append(block_id)
        part_match = _PART_HEADING_PREFIX_RE.match(heading)
        if part_match is not None:
            by_base_heading.setdefault(part_match.group(1), block_id)
        if row["char_start"] is not None and row["char_end"] is not None:
            block_spans.append((block_id, int(row["char_start"]), int(row["char_end"])))

    matched: list[tuple[ExtractedCodeSymbol, str]] = []
    for sym in symbols:
        if not sym.content.strip():
            continue
        exact_bucket = by_heading.get(sym.qualified_name)
        if exact_bucket:
            matched.append((sym, exact_bucket.popleft()))
            continue
        part_bid = by_base_heading.get(sym.qualified_name)
        if part_bid is not None:
            matched.append((sym, part_bid))
            continue
        fallback_bid: str | None = None
        for bid, c_start, c_end in block_spans:
            if c_start <= sym.char_start < c_end or (
                sym.char_start <= c_start < sym.char_end
            ):
                fallback_bid = bid
                break
        if fallback_bid is not None:
            matched.append((sym, fallback_bid))
    return matched


def _load_entity_indices(
    conn: sqlite3.Connection,
) -> tuple[
    dict[str, tuple[str, str, str, list[str]]],
    dict[str, str],
    dict[str, list[tuple[str, str]]],
    list[tuple[str, str, str]],
]:
    """Load entities and build normalized lookup indices for deterministic linking."""
    rows = conn.execute(
        "SELECT entity_id, canonical_name, entity_type, aliases_json FROM entities"
    ).fetchall()

    by_id: dict[str, tuple[str, str, str, list[str]]] = {}
    by_canonical: dict[str, str] = {}
    by_key: dict[str, list[tuple[str, str]]] = defaultdict(list)
    dep_targets: list[tuple[str, str, str]] = []

    def _register(key: str, entity_id: str, entity_type: str) -> None:
        norm = _normalize_entity_key(key)
        if not norm:
            return
        bucket = by_key[norm]
        if not any(existing_id == entity_id for existing_id, _ in bucket):
            bucket.append((entity_id, entity_type))

    for row in rows:
        entity_id = str(row["entity_id"])
        canonical_name = str(row["canonical_name"])
        entity_type = str(row["entity_type"])
        aliases = _parse_aliases_json(row["aliases_json"])

        by_id[entity_id] = (canonical_name, entity_type, str(row["aliases_json"] or "[]"), aliases)
        by_canonical[_normalize_entity_key(canonical_name)] = entity_id

        _register(canonical_name, entity_id, entity_type)
        phrase = normalize_identifier_phrase(canonical_name)
        if phrase:
            _register(phrase, entity_id, entity_type)
        parts = _QUALIFIED_SPLIT_RE.split(canonical_name)
        if len(parts) > 1 and parts[-1]:
            _register(parts[-1], entity_id, entity_type)
            tail_phrase = normalize_identifier_phrase(parts[-1])
            if tail_phrase:
                _register(tail_phrase, entity_id, entity_type)

        for alias in aliases:
            _register(alias, entity_id, entity_type)
            alias_phrase = normalize_identifier_phrase(alias)
            if alias_phrase:
                _register(alias_phrase, entity_id, entity_type)

        if entity_type in _DOC_DEPENDENCY_TYPES:
            norm_canon = _normalize_entity_key(canonical_name)
            if len(norm_canon) >= 3:
                dep_targets.append((entity_id, norm_canon, entity_type))

    return by_id, by_canonical, by_key, dep_targets


def _resolve_target_entities(
    raw_name: str,
    by_key: dict[str, list[tuple[str, str]]],
    *,
    exclude_entity_id: str,
) -> list[str]:
    """Resolve a reference or call identifier to matching existing entity IDs."""
    candidates: list[str] = []
    seen: set[str] = set()
    lookup_keys = [
        _normalize_entity_key(raw_name),
        _normalize_entity_key(normalize_identifier_phrase(raw_name)),
    ]
    parts = _QUALIFIED_SPLIT_RE.split(raw_name.strip())
    if len(parts) > 1 and parts[-1]:
        lookup_keys.append(_normalize_entity_key(parts[-1]))
        lookup_keys.append(_normalize_entity_key(normalize_identifier_phrase(parts[-1])))

    for key in lookup_keys:
        if not key:
            continue
        for entity_id, _etype in by_key.get(key, ()):
            if entity_id != exclude_entity_id and entity_id not in seen:
                seen.add(entity_id)
                candidates.append(entity_id)
    return candidates


def _insert_active_edge_if_missing(
    conn: sqlite3.Connection,
    *,
    src_entity_id: str,
    dst_entity_id: str,
    relation_type: str,
    source_block_id: str,
    now: str,
) -> bool:
    """Insert an active edge unless an identical active edge already exists."""
    if src_entity_id == dst_entity_id:
        return False
    existing = conn.execute(
        "SELECT 1 FROM edges WHERE src_entity_id = ? AND dst_entity_id = ? "
        "AND relation_type = ? AND source_block_id = ? "
        "AND valid_to IS NULL AND superseded_by_edge_id IS NULL LIMIT 1",
        (src_entity_id, dst_entity_id, relation_type, source_block_id),
    ).fetchone()
    if existing is not None:
        return False
    conn.execute(
        "INSERT INTO edges("
        "edge_id, src_entity_id, dst_entity_id, relation_type, source_block_id, "
        "weight, authority_weight, valid_from, valid_to, ingested_at, "
        "superseded_by_edge_id, created_at"
        ") VALUES (?, ?, ?, ?, ?, 1.0, 1.0, ?, NULL, ?, NULL, ?)",
        (
            str(uuid.uuid4()),
            src_entity_id,
            dst_entity_id,
            relation_type,
            source_block_id,
            now,
            now,
            now,
        ),
    )
    return True


def _persist_and_link_code_symbols(
    conn: sqlite3.Connection,
    doc_id: str,
    symbol_pairs: Sequence[tuple[ExtractedCodeSymbol, str]],
    now: str,
) -> bool:
    """Persist ``code_symbols`` rows and create deterministic Code↔Doc graph edges."""
    if not _has_table(conn, "code_symbols"):
        return False

    conn.execute("DELETE FROM code_symbols WHERE doc_id = ?", (doc_id,))
    if not symbol_pairs:
        return False

    graph_changed = False
    for sym, block_id in symbol_pairs:
        conn.execute(
            "INSERT INTO code_symbols("
            "symbol_id, doc_id, block_id, symbol_name, qualified_name, symbol_kind, "
            "language, signature, imports_json, line_start, line_end, updated_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                str(uuid.uuid4()),
                doc_id,
                block_id,
                sym.symbol_name,
                sym.qualified_name,
                sym.symbol_kind,
                sym.language,
                sym.signature,
                json.dumps(list(sym.imports)),
                sym.line_start,
                sym.line_end,
                now,
            ),
        )

    by_id, by_canonical, by_key, dep_targets = _load_entity_indices(conn)

    # First pass: upsert canonical entities for every symbol in this file so
    # intra-file CALLS/IMPLEMENTS links resolve on the first ingestion pass.
    sym_entity_ids: list[str] = []
    for sym, _block_id in symbol_pairs:
        canon_key = _normalize_entity_key(sym.qualified_name)
        desired_aliases: list[str] = []
        phrase = normalize_identifier_phrase(sym.symbol_name)
        if phrase and _normalize_entity_key(phrase) != canon_key:
            desired_aliases.append(phrase)
        if sym.symbol_name and _normalize_entity_key(sym.symbol_name) != canon_key:
            desired_aliases.append(sym.symbol_name)

        existing_eid = by_canonical.get(canon_key)
        if existing_eid is not None:
            canon_name, entity_type, _raw_aliases, current_aliases = by_id[existing_eid]
            merged = list(current_aliases)
            alias_added = False
            lower_existing = {_normalize_entity_key(a) for a in merged}
            for alias in desired_aliases:
                norm_alias = _normalize_entity_key(alias)
                if norm_alias and norm_alias not in lower_existing:
                    merged.append(alias)
                    lower_existing.add(norm_alias)
                    alias_added = True
            if alias_added:
                aliases_json = json.dumps(merged)
                conn.execute(
                    "UPDATE entities SET aliases_json = ?, updated_at = ? WHERE entity_id = ?",
                    (aliases_json, now, existing_eid),
                )
                by_id[existing_eid] = (canon_name, entity_type, aliases_json, merged)
                graph_changed = True
            sym_entity_ids.append(existing_eid)
            continue

        entity_id = str(uuid.uuid4())
        aliases_json = json.dumps(desired_aliases)
        conn.execute(
            "INSERT INTO entities("
            "entity_id, canonical_name, entity_type, aliases_json, version_tokens_json, "
            "summary, updated_at"
            ") VALUES (?, ?, 'Tool', ?, '[]', ?, ?)",
            (entity_id, sym.qualified_name, aliases_json, sym.signature or None, now),
        )
        by_id[entity_id] = (sym.qualified_name, "Tool", aliases_json, desired_aliases)
        by_canonical[canon_key] = entity_id
        for key in (
            sym.qualified_name,
            sym.symbol_name,
            normalize_identifier_phrase(sym.qualified_name),
            *desired_aliases,
        ):
            norm_k = _normalize_entity_key(key)
            if norm_k:
                bucket = by_key[norm_k]
                if not any(eid == entity_id for eid, _ in bucket):
                    bucket.append((entity_id, "Tool"))
        sym_entity_ids.append(entity_id)
        graph_changed = True

    # Second pass: emit deterministic IMPLEMENTS, CALLS, and DEPENDS_ON edges.
    for (sym, block_id), sym_eid in zip(symbol_pairs, sym_entity_ids, strict=True):
        linked_dst: set[str] = set()

        for ref_name in sym.references:
            for dst_eid in _resolve_target_entities(
                ref_name, by_key, exclude_entity_id=sym_eid
            ):
                if _insert_active_edge_if_missing(
                    conn,
                    src_entity_id=sym_eid,
                    dst_entity_id=dst_eid,
                    relation_type="IMPLEMENTS",
                    source_block_id=block_id,
                    now=now,
                ):
                    graph_changed = True
                linked_dst.add(dst_eid)

        for call_name in sym.calls:
            for dst_eid in _resolve_target_entities(
                call_name, by_key, exclude_entity_id=sym_eid
            ):
                if _insert_active_edge_if_missing(
                    conn,
                    src_entity_id=sym_eid,
                    dst_entity_id=dst_eid,
                    relation_type="CALLS",
                    source_block_id=block_id,
                    now=now,
                ):
                    graph_changed = True
                linked_dst.add(dst_eid)

        qual_phrase = _normalize_entity_key(normalize_identifier_phrase(sym.qualified_name))
        doc_text = _normalize_entity_key(sym.docstring) if sym.docstring else ""
        search_text = f"{qual_phrase}\n{doc_text}".strip()
        if search_text:
            for dst_eid, norm_canon, _etype in dep_targets:
                if dst_eid == sym_eid or dst_eid in linked_dst:
                    continue
                if _contains_term_boundary(search_text, norm_canon) and (
                    _insert_active_edge_if_missing(
                        conn,
                        src_entity_id=sym_eid,
                        dst_entity_id=dst_eid,
                        relation_type="DEPENDS_ON",
                        source_block_id=block_id,
                        now=now,
                    )
                ):
                    graph_changed = True

    return graph_changed


def _reverse_link_existing_code_symbols(conn: sqlite3.Connection, now: str) -> bool:
    """Link existing code symbols to newly present doc/decision entities."""
    if not _has_table(conn, "code_symbols"):
        return False

    sym_rows = conn.execute(
        "SELECT cs.block_id, cs.qualified_name, b.content "
        "FROM code_symbols cs "
        "JOIN blocks b ON cs.block_id = b.block_id"
    ).fetchall()
    if not sym_rows:
        return False

    _by_id, by_canonical, _by_key, dep_targets = _load_entity_indices(conn)
    if not dep_targets:
        return False

    graph_changed = False
    for row in sym_rows:
        qual_name = str(row["qualified_name"])
        sym_eid = by_canonical.get(_normalize_entity_key(qual_name))
        if sym_eid is None:
            continue
        block_id = str(row["block_id"])
        search_text = _normalize_entity_key(
            f"{normalize_identifier_phrase(qual_name)}\n{row['content']}"
        )
        for dst_eid, norm_canon, _etype in dep_targets:
            if dst_eid == sym_eid:
                continue
            if _contains_term_boundary(search_text, norm_canon) and (
                _insert_active_edge_if_missing(
                    conn,
                    src_entity_id=sym_eid,
                    dst_entity_id=dst_eid,
                    relation_type="DEPENDS_ON",
                    source_block_id=block_id,
                    now=now,
                )
            ):
                graph_changed = True
    return graph_changed


class DeltaIngestionEngine:
    """Performs SHA-256 block-level delta ingestion into SQLite and VectorStore."""

    def __init__(
        self,
        db: DatabaseManager,
        sandbox: PathSandbox,
        embedder: BaseEmbedder,
        config: EngineConfig,
        *,
        extraction_queue: asyncio.Queue[str] | None = None,
        graph: KnowledgeGraph | None = None,
    ) -> None:
        self.db = db
        self.sandbox = sandbox
        self.embedder = embedder
        self.config = config
        self.extraction_queue = extraction_queue
        self.graph = graph

    async def ingest_file(
        self,
        path: Path | str,
        *,
        force_reembed: bool = False,
    ) -> IngestionResult:
        """Validate, parse, chunk, delta-embed, and atomically commit a local file."""
        start = time.perf_counter()
        resolved = self.sandbox.validate_path(path, must_exist=True)
        folder_privacy = self.sandbox.classify_privacy(resolved)

        try:
            parsed = await asyncio.to_thread(parse_file, resolved)
        except (ParseError, OSError) as exc:
            await self.db.log_ingestion_error(str(resolved), "parse", str(exc))
            corpus_epoch = await self.db.get_corpus_epoch()
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return IngestionResult(
                doc_id=None,
                path=str(resolved),
                status="error",
                corpus_epoch=corpus_epoch,
                elapsed_ms=elapsed_ms,
                error=str(exc),
            )

        effective_privacy = merge_privacy(folder_privacy, parsed.privacy_level)
        return await self._commit_parsed_document(
            parsed,
            effective_privacy,
            force_reembed=force_reembed,
            start=start,
        )

    async def ingest_web_clip(
        self,
        title: str,
        content: str,
        *,
        source_url: str | None = None,
        tags: Sequence[str] = (),
        privacy_level: PrivacyLevel = "standard",
    ) -> IngestionResult:
        """Parse and delta-ingest a virtual ``clip://`` web clip document."""
        start = time.perf_counter()
        parsed = parse_web_clip(
            title,
            content,
            source_url=source_url,
            tags=tags,
            privacy_level=privacy_level,
        )
        effective_privacy = merge_privacy(privacy_level, parsed.privacy_level)
        return await self._commit_parsed_document(
            parsed,
            effective_privacy,
            force_reembed=False,
            start=start,
        )

    async def _commit_parsed_document(
        self,
        parsed: ParsedDocument,
        effective_privacy: PrivacyLevel,
        *,
        force_reembed: bool,
        start: float,
    ) -> IngestionResult:
        """Diff incoming blocks against SQLite, embed only deltas, and commit atomically."""
        cfg = self.config.ingestion
        doc_path = str(parsed.path)
        candidates: list[BlockCandidate] = chunk_document(
            parsed,
            max_block_tokens=cfg.max_block_tokens,
            overlap_tokens=cfg.block_overlap_tokens,
        )

        existing_doc = await self.db.fetch_one(
            "SELECT doc_id, file_hash, privacy_level, created_at FROM documents WHERE path = ?",
            (doc_path,),
        )
        existing_blocks: list[dict[str, Any]] = []
        if existing_doc is not None:
            existing_blocks = await self.db.fetch_all(
                "SELECT block_id, block_hash, block_index, char_start, char_end "
                "FROM blocks WHERE doc_id = ? ORDER BY block_index ASC",
                (existing_doc["doc_id"],),
            )

        existing_by_hash: dict[str, deque[dict[str, Any]]] = defaultdict(deque)
        for row in existing_blocks:
            existing_by_hash[str(row["block_hash"])].append(row)

        to_embed: list[BlockCandidate] = []
        to_update_meta: list[tuple[str, int, int | None, int | None]] = []
        unchanged_count = 0

        for cand in candidates:
            bucket = existing_by_hash.get(cand.block_hash)
            if not force_reembed and bucket:
                matched = bucket.popleft()
                unchanged_count += 1
                if (
                    matched["block_index"] != cand.block_index
                    or matched["char_start"] != cand.char_start
                    or matched["char_end"] != cand.char_end
                ):
                    to_update_meta.append(
                        (
                            str(matched["block_id"]),
                            cand.block_index,
                            cand.char_start,
                            cand.char_end,
                        )
                    )
            else:
                to_embed.append(cand)

        to_delete: list[str] = [
            str(row["block_id"]) for bucket in existing_by_hash.values() for row in bucket
        ]

        if (
            existing_doc is not None
            and not to_embed
            and not to_delete
            and existing_doc["file_hash"] == parsed.file_hash
            and existing_doc["privacy_level"] == effective_privacy
            and not force_reembed
        ):
            corpus_epoch = await self.db.get_corpus_epoch()
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return IngestionResult(
                doc_id=str(existing_doc["doc_id"]),
                path=doc_path,
                status="unchanged",
                blocks_total=len(candidates),
                blocks_embedded=0,
                blocks_unchanged=len(candidates),
                blocks_deleted=0,
                corpus_epoch=corpus_epoch,
                elapsed_ms=elapsed_ms,
            )

        vectors: Any | None = None
        if to_embed:
            embed_texts = [f"{cand.heading_path}\n{cand.content}" for cand in to_embed]
            vectors = await asyncio.to_thread(self.embedder.embed_texts, embed_texts)
            if len(vectors) != len(to_embed):
                raise ValueError(
                    f"Embedder returned {len(vectors)} vectors for {len(to_embed)} blocks"
                )

        frontmatter_json = json.dumps(parsed.frontmatter, default=str)
        is_local_only = 1 if effective_privacy == "local_only" else 0
        now = _utc_now_iso()
        doc_timestamp: str | None = parsed.doc_timestamp

        def _tx(
            conn: sqlite3.Connection, vector_store: VectorStore
        ) -> tuple[str, int, list[str], bool]:
            graph_changed = False
            row = conn.execute(
                "SELECT doc_id, created_at FROM documents WHERE path = ?",
                (doc_path,),
            ).fetchone()
            if row is not None:
                doc_id = str(row["doc_id"])
                created_at = str(row["created_at"])
            else:
                doc_id = str(uuid.uuid4())
                created_at = now

            conn.execute(
                "INSERT INTO documents("
                "doc_id, path, source_type, file_hash, title, frontmatter_json, "
                "privacy_level, is_local_only, doc_timestamp, created_at, updated_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(path) DO UPDATE SET "
                "source_type = excluded.source_type, "
                "file_hash = excluded.file_hash, "
                "title = excluded.title, "
                "frontmatter_json = excluded.frontmatter_json, "
                "privacy_level = excluded.privacy_level, "
                "is_local_only = excluded.is_local_only, "
                "doc_timestamp = excluded.doc_timestamp, "
                "updated_at = excluded.updated_at",
                (
                    doc_id,
                    doc_path,
                    parsed.source_type,
                    parsed.file_hash,
                    parsed.title,
                    frontmatter_json,
                    effective_privacy,
                    is_local_only,
                    doc_timestamp,
                    created_at,
                    now,
                ),
            )

            for block_id, block_index, char_start, char_end in to_update_meta:
                conn.execute(
                    "UPDATE blocks SET block_index = ?, char_start = ?, char_end = ?, "
                    "updated_at = ? WHERE block_id = ?",
                    (block_index, char_start, char_end, now, block_id),
                )

            if to_delete:
                edges_removed = _count_edges_for_blocks(conn, to_delete)
                for bid in to_delete:
                    vector_store.delete_block_vector(bid)
                for idx in range(0, len(to_delete), _SQLITE_IN_CHUNK_SIZE):
                    chunk = to_delete[idx : idx + _SQLITE_IN_CHUNK_SIZE]
                    placeholders = ",".join("?" for _ in chunk)
                    conn.execute(
                        f"DELETE FROM blocks WHERE block_id IN ({placeholders})",
                        tuple(chunk),
                    )
                entities_removed = _gc_orphan_entities(conn)
                if edges_removed > 0 or entities_removed > 0:
                    graph_changed = True

            new_block_ids: list[str] = []
            if to_embed and vectors is not None:
                for cand, vec in zip(to_embed, vectors, strict=True):
                    block_id = str(uuid.uuid4())
                    conn.execute(
                        "INSERT INTO blocks("
                        "block_id, doc_id, heading_path, block_index, content, block_hash, "
                        "token_count, char_start, char_end, updated_at"
                        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            block_id,
                            doc_id,
                            cand.heading_path,
                            cand.block_index,
                            cand.content,
                            cand.block_hash,
                            cand.token_count,
                            cand.char_start,
                            cand.char_end,
                            now,
                        ),
                    )
                    vector_store.upsert_block_vector(block_id, vec)
                    new_block_ids.append(block_id)

            if parsed.source_type == "code":
                committed_blocks = conn.execute(
                    "SELECT block_id, heading_path, block_index, char_start, char_end "
                    "FROM blocks WHERE doc_id = ? ORDER BY block_index ASC",
                    (doc_id,),
                ).fetchall()
                symbol_pairs = _match_symbols_to_blocks(parsed.code_symbols, committed_blocks)
                if _persist_and_link_code_symbols(conn, doc_id, symbol_pairs, now):
                    graph_changed = True
            elif _reverse_link_existing_code_symbols(conn, now):
                graph_changed = True

            if graph_changed:
                _bump_epoch_in_tx(conn, "graph_epoch", now)

            new_corpus_epoch = _bump_epoch_in_tx(conn, "corpus_epoch", now)
            return doc_id, new_corpus_epoch, new_block_ids, graph_changed

        doc_id, new_corpus_epoch, inserted_block_ids, graph_changed = await self.db.run_write(_tx)

        if graph_changed and self.graph is not None:
            await self.graph.load_from_db(self.db)

        if (
            self.extraction_queue is not None
            and self.config.ingestion.async_graph_extraction
            and inserted_block_ids
        ):
            for block_id in inserted_block_ids:
                try:
                    self.extraction_queue.put_nowait(block_id)
                except asyncio.QueueFull:
                    logger.debug(
                        "Extraction queue full; dropping block_id=%s for path=%s",
                        block_id,
                        doc_path,
                    )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return IngestionResult(
            doc_id=doc_id,
            path=doc_path,
            status="indexed",
            blocks_total=len(candidates),
            blocks_embedded=len(inserted_block_ids),
            blocks_unchanged=unchanged_count,
            blocks_deleted=len(to_delete),
            corpus_epoch=new_corpus_epoch,
            elapsed_ms=elapsed_ms,
        )

    async def delete_file(self, path: Path | str) -> bool:
        """Remove a document, its blocks, vectors, cascade edges, and orphan entities."""
        resolved = await asyncio.to_thread(_resolve_path_unchecked, path)
        doc_path = str(resolved)
        now = _utc_now_iso()

        def _tx(conn: sqlite3.Connection, vector_store: VectorStore) -> bool:
            doc_row = conn.execute(
                "SELECT doc_id FROM documents WHERE path = ?",
                (doc_path,),
            ).fetchone()
            if doc_row is None:
                return False

            doc_id = str(doc_row["doc_id"])
            block_rows = conn.execute(
                "SELECT block_id FROM blocks WHERE doc_id = ?",
                (doc_id,),
            ).fetchall()
            for row in block_rows:
                vector_store.delete_block_vector(str(row["block_id"]))

            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            _gc_orphan_entities(conn)
            _bump_epoch_in_tx(conn, "corpus_epoch", now)
            _bump_epoch_in_tx(conn, "graph_epoch", now)
            return True

        deleted = await self.db.run_write(_tx)
        if deleted and self.graph is not None:
            await self.graph.load_from_db(self.db)
        return deleted

    async def rename_file(self, old_path: Path | str, new_path: Path | str) -> IngestionResult:
        """Relocate an indexed document path before delta-ingesting the renamed file."""
        resolved_new = self.sandbox.validate_path(new_path, must_exist=True)
        resolved_old = await asyncio.to_thread(_resolve_path_unchecked, old_path)
        old_str = str(resolved_old)
        new_str = str(resolved_new)
        now = _utc_now_iso()

        if old_str != new_str:

            def _rename_tx(conn: sqlite3.Connection, vector_store: VectorStore) -> None:
                old_row = conn.execute(
                    "SELECT doc_id FROM documents WHERE path = ?",
                    (old_str,),
                ).fetchone()
                if old_row is None:
                    return

                target_row = conn.execute(
                    "SELECT doc_id FROM documents WHERE path = ?",
                    (new_str,),
                ).fetchone()
                if target_row is not None:
                    target_doc_id = str(target_row["doc_id"])
                    target_blocks = conn.execute(
                        "SELECT block_id FROM blocks WHERE doc_id = ?",
                        (target_doc_id,),
                    ).fetchall()
                    for row in target_blocks:
                        vector_store.delete_block_vector(str(row["block_id"]))
                    conn.execute("DELETE FROM documents WHERE doc_id = ?", (target_doc_id,))
                    _gc_orphan_entities(conn)
                    _bump_epoch_in_tx(conn, "graph_epoch", now)

                conn.execute(
                    "UPDATE documents SET path = ?, updated_at = ? WHERE doc_id = ?",
                    (new_str, now, str(old_row["doc_id"])),
                )
                _bump_epoch_in_tx(conn, "corpus_epoch", now)

            await self.db.run_write(_rename_tx)

        return await self.ingest_file(resolved_new)

    async def reindex_all(self, *, full: bool = False) -> list[IngestionResult]:
        """Walk all watched directories to index changes and purge deleted documents."""
        from daemon.ingestion.watcher import IgnoreMatcher

        ignore_matcher = IgnoreMatcher(self.config.ingestion.ignore_patterns)
        seen_files: set[Path] = set()
        candidate_files: list[Path] = []

        for raw_root in self.config.ingestion.resolved_watched_dirs:
            root = raw_root.resolve(strict=False)
            if not root.is_dir():
                logger.warning("Watched directory does not exist; skipping: %s", root)
                continue

            for dirpath, dirnames, filenames in os.walk(root):
                current_dir = Path(dirpath)
                dirnames[:] = sorted(
                    d for d in dirnames if not ignore_matcher.is_ignored(current_dir / d, root)
                )
                for filename in sorted(filenames):
                    file_path = current_dir / filename
                    if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                        continue
                    if ignore_matcher.is_ignored(file_path, root):
                        continue
                    resolved = file_path.resolve(strict=False)
                    if resolved in seen_files:
                        continue
                    seen_files.add(resolved)
                    candidate_files.append(resolved)

        candidate_files.sort()
        results: list[IngestionResult] = []
        for file_path in candidate_files:
            try:
                result = await self.ingest_file(file_path, force_reembed=full)
            except (SecurityError, FileNotFoundError) as exc:
                logger.warning("Skipping file during reindex (%s): %s", file_path, exc)
                continue
            results.append(result)

        existing_docs = await self.db.fetch_all("SELECT path FROM documents")
        for row in existing_docs:
            doc_path_str = str(row["path"])
            if doc_path_str.startswith("clip://"):
                continue
            if not await asyncio.to_thread(_path_exists, doc_path_str):
                deleted = await self.delete_file(doc_path_str)
                if deleted:
                    results.append(
                        IngestionResult(
                            doc_id=None,
                            path=doc_path_str,
                            status="deleted",
                            corpus_epoch=await self.db.get_corpus_epoch(),
                        )
                    )

        return results
