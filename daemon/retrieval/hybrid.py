"""Hybrid retrieval combining FTS5 BM25 and vector search via Reciprocal Rank Fusion."""

from __future__ import annotations

import asyncio
import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from daemon.retrieval.embedder import BaseEmbedder
    from daemon.storage.db import DatabaseManager

logger = logging.getLogger(__name__)

SearchMode = Literal["hybrid", "lexical", "vector"]

_FTS_TOKEN_RE = re.compile(r"[^\W_]+(?:[._\-][^\W_]+)*", re.UNICODE)
_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*")


@dataclass(frozen=True)
class HybridCandidate:
    """A single fused retrieval candidate with full block/document metadata."""

    block_id: str
    doc_id: str
    file_path: str
    heading_path: str
    content: str
    block_hash: str
    privacy_level: str
    is_local_only: bool
    doc_timestamp: str | None
    bm25_rank: int | None
    vector_rank: int | None
    vector_score: float | None
    rrf_score: float


@dataclass(frozen=True)
class HybridSearchResult:
    """Result of a hybrid, lexical, or vector search."""

    candidates: list[HybridCandidate]
    rrf_entropy: float
    bm25_hits: int
    vector_hits: int


def sanitize_fts5_query(query: str) -> str:
    """Convert an arbitrary user query into a safe FTS5 MATCH expression.

    Extracts alphanumeric/underscore/dot/hyphen tokens, quotes each token to
    neutralize FTS5 operators and punctuation, and joins them with ``OR`` so
    partial multi-word queries still match. Returns ``""`` when there are no
    valid tokens.
    """
    if not query:
        return ""

    tokens: list[str] = []
    seen: set[str] = set()
    for raw in _FTS_TOKEN_RE.findall(query):
        token = raw.strip("._-")
        if not token:
            continue
        lowered = token.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        tokens.append(token)

    if not tokens:
        return ""

    quoted: list[str] = []
    for token in tokens:
        escaped = token.replace('"', '""')
        quoted.append(f'"{escaped}"')
    return " OR ".join(quoted)


def compute_rrf_entropy(scores: Sequence[float]) -> float:
    """Return normalized Shannon entropy in ``[0, 1]`` over positive scores."""
    count = len(scores)
    if count <= 1:
        return 0.0

    positives = [float(s) for s in scores if float(s) > 0.0]
    total = sum(positives)
    if total <= 0.0:
        return 0.0

    entropy = 0.0
    for score in positives:
        p = score / total
        if p > 0.0:
            entropy -= p * math.log(p)

    normalized = entropy / math.log(count)
    return max(0.0, min(1.0, normalized))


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


class HybridRetriever:
    """Phase 2 first-stage Hybrid Retriever (BM25 + vector + RRF)."""

    def __init__(
        self,
        db: DatabaseManager,
        embedder: BaseEmbedder,
        *,
        rrf_k: int = 60,
        candidate_limit: int = 50,
    ) -> None:
        if rrf_k < 0:
            raise ValueError(f"rrf_k must be non-negative, got {rrf_k}")
        if candidate_limit <= 0:
            raise ValueError(f"candidate_limit must be positive, got {candidate_limit}")
        self._db = db
        self._embedder = embedder
        self._rrf_k = int(rrf_k)
        self._candidate_limit = int(candidate_limit)

    async def _allowed_block_ids(
        self,
        filters: dict[str, Any] | None,
        as_of: str | None,
    ) -> set[str] | None:
        if not filters and as_of is None:
            return None
        rows = await self._db.fetch_all(
            "SELECT d.doc_id, d.privacy_level, d.is_local_only, d.source_type, d.path, "
            "d.doc_timestamp FROM documents d"
        )
        doc_ids = [
            str(row["doc_id"])
            for row in rows
            if _matches_filters(
                privacy_level=str(row["privacy_level"]),
                is_local_only=bool(row["is_local_only"]),
                source_type=str(row["source_type"]),
                path=str(row["path"]),
                doc_timestamp=row["doc_timestamp"],
                filters=filters,
                as_of=as_of,
            )
        ]
        if not doc_ids:
            return set()
        placeholders = ",".join("?" for _ in doc_ids)
        block_rows = await self._db.fetch_all(
            f"SELECT block_id FROM blocks WHERE doc_id IN ({placeholders})",
            tuple(doc_ids),
        )
        return {str(row["block_id"]) for row in block_rows}

    async def _bm25_search(
        self,
        query: str,
        candidate_limit: int,
    ) -> list[tuple[str, int]]:
        fts_query = sanitize_fts5_query(query)
        if not fts_query:
            return []
        rows = await self._db.fetch_all(
            "SELECT f.block_id, bm25(blocks_fts) AS bm25_score FROM blocks_fts f "
            "WHERE blocks_fts MATCH ? ORDER BY bm25_score ASC LIMIT ?",
            (fts_query, candidate_limit),
        )
        results: list[tuple[str, int]] = []
        seen: set[str] = set()
        for row in rows:
            block_id = str(row["block_id"])
            if block_id in seen:
                continue
            seen.add(block_id)
            results.append((block_id, len(results) + 1))
        return results

    async def _vector_search(
        self,
        query: str,
        candidate_limit: int,
        allowed_block_ids: set[str] | None,
    ) -> list[tuple[str, int, float]]:
        query_vec = await asyncio.to_thread(self._embedder.embed_query, query)
        hits = await asyncio.to_thread(
            self._db.vector_store.search_block_vectors,
            query_vec,
            top_k=candidate_limit,
            allowed_block_ids=allowed_block_ids,
        )
        results: list[tuple[str, int, float]] = []
        seen: set[str] = set()
        for hit in hits:
            block_id = str(hit.item_id)
            if block_id in seen:
                continue
            seen.add(block_id)
            results.append((block_id, len(results) + 1, float(hit.score)))
        return results

    async def search(
        self,
        query: str,
        *,
        mode: SearchMode = "hybrid",
        top_n: int = 25,
        filters: dict[str, Any] | None = None,
        as_of: str | None = None,
    ) -> HybridSearchResult:
        """Run a hybrid, lexical, or vector search and fuse results with RRF."""
        if top_n <= 0:
            return HybridSearchResult(
                candidates=[],
                rrf_entropy=0.0,
                bm25_hits=0,
                vector_hits=0,
            )

        candidate_limit = max(self._candidate_limit, top_n)
        allowed_block_ids = await self._allowed_block_ids(filters, as_of)
        if allowed_block_ids is not None and not allowed_block_ids:
            return HybridSearchResult(
                candidates=[],
                rrf_entropy=0.0,
                bm25_hits=0,
                vector_hits=0,
            )

        bm25_hits: list[tuple[str, int]] = []
        vector_hits: list[tuple[str, int, float]] = []

        if mode == "hybrid":
            bm25_result, vector_result = await asyncio.gather(
                self._bm25_search(query, candidate_limit),
                self._vector_search(query, candidate_limit, allowed_block_ids),
            )
            bm25_hits = bm25_result
            vector_hits = vector_result
        elif mode == "lexical":
            bm25_hits = await self._bm25_search(query, candidate_limit)
        else:
            vector_hits = await self._vector_search(query, candidate_limit, allowed_block_ids)

        bm25_ranks = {block_id: rank for block_id, rank in bm25_hits}
        vector_ranks = {block_id: (rank, score) for block_id, rank, score in vector_hits}

        fused_ids = set(bm25_ranks) | set(vector_ranks)
        if not fused_ids:
            return HybridSearchResult(
                candidates=[],
                rrf_entropy=0.0,
                bm25_hits=len(bm25_hits),
                vector_hits=len(vector_hits),
            )

        block_ids = sorted(fused_ids)
        placeholders = ",".join("?" for _ in block_ids)
        rows = await self._db.fetch_all(
            "SELECT b.block_id, b.doc_id, b.heading_path, b.content, b.block_hash, "
            "d.path AS file_path, d.privacy_level, d.is_local_only, d.doc_timestamp, "
            "d.source_type "
            "FROM blocks b JOIN documents d ON d.doc_id = b.doc_id "
            f"WHERE b.block_id IN ({placeholders})",
            tuple(block_ids),
        )

        k = self._rrf_k
        candidates: list[HybridCandidate] = []
        for row in rows:
            if not _matches_filters(
                privacy_level=str(row["privacy_level"]),
                is_local_only=bool(row["is_local_only"]),
                source_type=str(row["source_type"]),
                path=str(row["file_path"]),
                doc_timestamp=row["doc_timestamp"],
                filters=filters,
                as_of=as_of,
            ):
                continue

            block_id = str(row["block_id"])
            bm25_rank = bm25_ranks.get(block_id)
            vector_entry = vector_ranks.get(block_id)
            vector_rank = vector_entry[0] if vector_entry is not None else None
            vector_score = vector_entry[1] if vector_entry is not None else None

            rrf_score = 0.0
            if bm25_rank is not None:
                rrf_score += 1.0 / (k + bm25_rank)
            if vector_rank is not None:
                rrf_score += 1.0 / (k + vector_rank)

            candidates.append(
                HybridCandidate(
                    block_id=block_id,
                    doc_id=str(row["doc_id"]),
                    file_path=str(row["file_path"]),
                    heading_path=str(row["heading_path"]),
                    content=str(row["content"]),
                    block_hash=str(row["block_hash"]),
                    privacy_level=str(row["privacy_level"]),
                    is_local_only=bool(row["is_local_only"]),
                    doc_timestamp=(
                        str(row["doc_timestamp"]) if row["doc_timestamp"] is not None else None
                    ),
                    bm25_rank=bm25_rank,
                    vector_rank=vector_rank,
                    vector_score=vector_score,
                    rrf_score=rrf_score,
                )
            )

        candidates.sort(key=lambda c: (-c.rrf_score, c.block_id))
        candidates = candidates[:top_n]
        entropy = compute_rrf_entropy([c.rrf_score for c in candidates])

        return HybridSearchResult(
            candidates=candidates,
            rrf_entropy=entropy,
            bm25_hits=len(bm25_hits),
            vector_hits=len(vector_hits),
        )
