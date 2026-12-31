"""Block-level SHA-256 delta ingestion engine for Kestrel (`kestrel-ke`)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from daemon.config import EngineConfig, PrivacyLevel
from daemon.ingestion.chunker import BlockCandidate, chunk_document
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

logger = logging.getLogger(__name__)

IngestionStatus = Literal["indexed", "unchanged", "error", "deleted"]

_SQLITE_IN_CHUNK_SIZE = 500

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
    ) -> None:
        self.db = db
        self.sandbox = sandbox
        self.embedder = embedder
        self.config = config
        self.extraction_queue = extraction_queue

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

        def _tx(conn: sqlite3.Connection, vector_store: VectorStore) -> tuple[str, int, list[str]]:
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
                    _bump_epoch_in_tx(conn, "graph_epoch", now)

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

            new_corpus_epoch = _bump_epoch_in_tx(conn, "corpus_epoch", now)
            return doc_id, new_corpus_epoch, new_block_ids

        doc_id, new_corpus_epoch, inserted_block_ids = await self.db.run_write(_tx)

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

        return await self.db.run_write(_tx)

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
