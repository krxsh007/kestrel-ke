"""Version-aware entity canonicalization for Kestrel (`kestrel-ke`).

Prevents false entity merges across distinct version numbers, numeric
qualifiers, or pre-release tiers (e.g. ``"API v1"`` vs ``"API v2"``,
``"Postgres 15"`` vs ``"Postgres 16"``, ``"Release alpha"`` vs
``"Release beta"``), while collapsing true synonyms via exact matching, a
built-in technical alias table, and cosine-similarity resolution.
"""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np

from daemon.retrieval.embedder import BaseEmbedder
from daemon.storage.db import DatabaseManager
from daemon.storage.vector_store import VectorStore

DEFAULT_ALIAS_GROUPS: list[tuple[str, ...]] = [
    ("postgresql", "postgres", "pg"),
    ("kubernetes", "k8s"),
    ("javascript", "js"),
    ("typescript", "ts"),
    ("python", "py"),
    ("sqlite", "sqlite3"),
    ("fastapi", "fast api"),
    ("opentelemetry", "otel"),
    ("model context protocol", "mcp"),
]

ConfirmMergeCallback = Callable[[str, str, float], Awaitable[bool]]

_WHITESPACE_RE = re.compile(r"\s+")
_VERSION_TOKEN_RE = re.compile(
    r"(?<![a-z0-9])"
    r"("
    r"v\d+(?:\.\d+)*"
    r"|rc\d*"
    r"|q[1-4]"
    r"|alpha|beta|canary|lts|legacy|deprecated"
    r"|\d+(?:\.\d+)*"
    r")"
    r"(?![a-z0-9])",
    re.IGNORECASE,
)


def _utc_now_iso() -> str:
    """Return the current UTC timestamp as an ISO 8601 string."""
    return datetime.now(UTC).isoformat()


def _collapse_whitespace(name: str) -> str:
    """Strip leading/trailing whitespace and collapse internal runs."""
    return _WHITESPACE_RE.sub(" ", name.strip())


def normalize_entity_name(name: str) -> str:
    """Normalize an entity name by stripping, collapsing whitespace, and lowercasing."""
    return _collapse_whitespace(name).lower()


def extract_version_tokens(name: str) -> tuple[str, ...]:
    """Extract normalized version, numeric, and qualifier tokens from ``name``.

    Uses alphanumeric boundaries so tokens embedded inside identifiers or
    aliases (e.g. ``"k8s"``, ``"sqlite3"``) do not emit spurious version tokens,
    while standalone versions, ports, HTTP versions, quarters, and pre-release
    qualifiers are preserved in order of appearance.
    """
    if not name:
        return ()
    tokens = [match.group(1).lower() for match in _VERSION_TOKEN_RE.finditer(name)]
    return tuple(dict.fromkeys(tokens))


def versions_compatible(tokens_a: Sequence[str], tokens_b: Sequence[str]) -> bool:
    """Return ``True`` only when both entities carry identical version tokens."""
    return tuple(tokens_a) == tuple(tokens_b)


@dataclass(frozen=True)
class CanonicalEntity:
    """Resolved canonical entity record returned by :class:`VersionSafeCanonicalizer`."""

    entity_id: str
    canonical_name: str
    entity_type: str
    aliases: tuple[str, ...]
    version_tokens: tuple[str, ...]
    merged: bool


@dataclass(frozen=True)
class _ExistingEntity:
    entity_id: str
    canonical_name: str
    entity_type: str
    aliases: tuple[str, ...]
    version_tokens: tuple[str, ...]
    summary: str | None
    normalized_canonical: str
    normalized_aliases: frozenset[str]


def _parse_json_str_list(raw_json: str | None) -> tuple[str, ...]:
    if not raw_json:
        return ()
    parsed = json.loads(raw_json)
    if not isinstance(parsed, list):
        return ()
    return tuple(str(item) for item in parsed)


def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


class VersionSafeCanonicalizer:
    """Resolves entity mentions to canonical DB rows without merging across versions."""

    def __init__(
        self,
        db: DatabaseManager,
        embedder: BaseEmbedder,
        *,
        auto_merge_threshold: float = 0.92,
        confirm_low_threshold: float = 0.88,
        confirm_callback: ConfirmMergeCallback | None = None,
        alias_groups: Sequence[Sequence[str]] | None = None,
    ) -> None:
        self._db = db
        self._embedder = embedder
        self.auto_merge_threshold = float(auto_merge_threshold)
        self.confirm_low_threshold = float(confirm_low_threshold)
        self._confirm_callback = confirm_callback

        groups = DEFAULT_ALIAS_GROUPS if alias_groups is None else alias_groups
        self._alias_map: dict[str, str] = {}
        phrase_pairs: list[tuple[str, str]] = []
        for group in groups:
            normalized_group = [normalize_entity_name(term) for term in group if term.strip()]
            if not normalized_group:
                continue
            canonical = normalized_group[0]
            for term in normalized_group:
                self._alias_map[term] = canonical
                if term != canonical:
                    phrase_pairs.append((term, canonical))

        phrase_pairs.sort(key=lambda pair: len(pair[0]), reverse=True)
        self._alias_patterns: tuple[tuple[re.Pattern[str], str], ...] = tuple(
            (
                re.compile(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", re.IGNORECASE),
                canonical,
            )
            for alias, canonical in phrase_pairs
        )

    def _alias_key(self, normalized_name: str) -> str:
        """Map a normalized entity name through the built-in alias table."""
        direct = self._alias_map.get(normalized_name)
        if direct is not None:
            return direct

        mapped = normalized_name
        for pattern, canonical in self._alias_patterns:
            if pattern.search(mapped):
                mapped = pattern.sub(canonical, mapped)
        return _collapse_whitespace(mapped)

    async def _load_existing_entities(self) -> list[_ExistingEntity]:
        rows = await self._db.fetch_all(
            "SELECT entity_id, canonical_name, entity_type, aliases_json, "
            "version_tokens_json, summary FROM entities"
        )
        entities: list[_ExistingEntity] = []
        for row in rows:
            canonical_name = str(row["canonical_name"])
            aliases = _parse_json_str_list(row.get("aliases_json"))
            stored_tokens = _parse_json_str_list(row.get("version_tokens_json"))
            version_tokens = (
                stored_tokens if stored_tokens else extract_version_tokens(canonical_name)
            )
            norm_canonical = normalize_entity_name(canonical_name)
            norm_aliases = frozenset(normalize_entity_name(alias) for alias in aliases)
            entities.append(
                _ExistingEntity(
                    entity_id=str(row["entity_id"]),
                    canonical_name=canonical_name,
                    entity_type=str(row["entity_type"]),
                    aliases=aliases,
                    version_tokens=version_tokens,
                    summary=str(row["summary"]) if row.get("summary") is not None else None,
                    normalized_canonical=norm_canonical,
                    normalized_aliases=norm_aliases,
                )
            )
        return entities

    async def _merge_into_existing(
        self,
        existing: _ExistingEntity,
        display_name: str,
        normalized_name: str,
        summary: str | None,
    ) -> CanonicalEntity:
        needs_alias = (
            normalized_name != existing.normalized_canonical
            and normalized_name not in existing.normalized_aliases
        )
        needs_summary = summary is not None and not existing.summary

        if not needs_alias and not needs_summary:
            return CanonicalEntity(
                entity_id=existing.entity_id,
                canonical_name=existing.canonical_name,
                entity_type=existing.entity_type,
                aliases=existing.aliases,
                version_tokens=existing.version_tokens,
                merged=True,
            )

        now = _utc_now_iso()

        def _op(conn: sqlite3.Connection, _vs: VectorStore) -> tuple[str, ...]:
            row = conn.execute(
                "SELECT aliases_json, summary FROM entities WHERE entity_id = ?",
                (existing.entity_id,),
            ).fetchone()
            if row is None:
                return existing.aliases

            current_aliases = list(_parse_json_str_list(row["aliases_json"]))
            current_norm = {normalize_entity_name(a) for a in current_aliases}
            if (
                normalized_name != existing.normalized_canonical
                and normalized_name not in current_norm
            ):
                current_aliases.append(display_name)

            current_summary = row["summary"]
            updated_summary = current_summary if current_summary else summary

            conn.execute(
                "UPDATE entities SET aliases_json = ?, summary = ?, updated_at = ? "
                "WHERE entity_id = ?",
                (
                    json.dumps(current_aliases),
                    updated_summary,
                    now,
                    existing.entity_id,
                ),
            )
            return tuple(current_aliases)

        updated_aliases = await self._db.run_write(_op)
        return CanonicalEntity(
            entity_id=existing.entity_id,
            canonical_name=existing.canonical_name,
            entity_type=existing.entity_type,
            aliases=updated_aliases,
            version_tokens=existing.version_tokens,
            merged=True,
        )

    async def _find_embedding_match(
        self,
        display_name: str,
        candidates: list[_ExistingEntity],
    ) -> _ExistingEntity | None:
        if not candidates:
            return None

        texts = [display_name, *(candidate.canonical_name for candidate in candidates)]
        vectors = await asyncio.to_thread(self._embedder.embed_texts, texts)
        query_vec = vectors[0]

        best_candidate: _ExistingEntity | None = None
        best_sim = -1.0
        for idx, candidate in enumerate(candidates, start=1):
            sim = _cosine_similarity(query_vec, vectors[idx])
            if sim > best_sim:
                best_sim = sim
                best_candidate = candidate

        if best_candidate is None:
            return None
        if best_sim >= self.auto_merge_threshold:
            return best_candidate
        if (
            self.confirm_low_threshold <= best_sim < self.auto_merge_threshold
            and self._confirm_callback is not None
        ):
            approved = await self._confirm_callback(
                display_name,
                best_candidate.canonical_name,
                best_sim,
            )
            if approved:
                return best_candidate
        return None

    async def resolve_or_create(
        self,
        raw_name: str,
        entity_type: str,
        *,
        summary: str | None = None,
    ) -> CanonicalEntity:
        """Resolve ``raw_name`` to a canonical entity or create a new row."""
        display_name = _collapse_whitespace(raw_name)
        if not display_name:
            raise ValueError("Entity name must not be empty")

        normalized_name = display_name.lower()
        version_tokens = extract_version_tokens(display_name)
        existing_entities = await self._load_existing_entities()

        # Step 1: Exact canonical or alias match guarded by version compatibility.
        for existing in existing_entities:
            if not versions_compatible(version_tokens, existing.version_tokens):
                continue
            if (
                normalized_name == existing.normalized_canonical
                or normalized_name in existing.normalized_aliases
            ):
                return await self._merge_into_existing(
                    existing, display_name, normalized_name, summary
                )

        # Step 2: Built-in alias table match guarded by version compatibility.
        query_alias_key = self._alias_key(normalized_name)
        for existing in existing_entities:
            if not versions_compatible(version_tokens, existing.version_tokens):
                continue
            if query_alias_key == self._alias_key(existing.normalized_canonical) or any(
                query_alias_key == self._alias_key(alias) for alias in existing.normalized_aliases
            ):
                return await self._merge_into_existing(
                    existing, display_name, normalized_name, summary
                )

        # Step 3: Embedding cosine-similarity match among version-compatible entities.
        compatible_candidates = [
            existing
            for existing in existing_entities
            if versions_compatible(version_tokens, existing.version_tokens)
            and existing.entity_type == entity_type
        ]
        matched = await self._find_embedding_match(display_name, compatible_candidates)
        if matched is not None:
            return await self._merge_into_existing(matched, display_name, normalized_name, summary)

        # Step 4: Create a new canonical entity row.
        entity_id = str(uuid.uuid4())
        now = _utc_now_iso()
        version_tokens_json = json.dumps(list(version_tokens))

        def _insert_op(conn: sqlite3.Connection, _vs: VectorStore) -> CanonicalEntity:
            try:
                conn.execute(
                    "INSERT INTO entities("
                    "entity_id, canonical_name, entity_type, aliases_json, "
                    "version_tokens_json, summary, updated_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        entity_id,
                        display_name,
                        entity_type,
                        "[]",
                        version_tokens_json,
                        summary,
                        now,
                    ),
                )
            except sqlite3.IntegrityError:
                row = conn.execute(
                    "SELECT entity_id, canonical_name, entity_type, aliases_json, "
                    "version_tokens_json FROM entities WHERE canonical_name = ?",
                    (display_name,),
                ).fetchone()
                if row is None:
                    raise
                existing_tokens = _parse_json_str_list(row["version_tokens_json"])
                return CanonicalEntity(
                    entity_id=str(row["entity_id"]),
                    canonical_name=str(row["canonical_name"]),
                    entity_type=str(row["entity_type"]),
                    aliases=_parse_json_str_list(row["aliases_json"]),
                    version_tokens=existing_tokens,
                    merged=True,
                )

            return CanonicalEntity(
                entity_id=entity_id,
                canonical_name=display_name,
                entity_type=entity_type,
                aliases=(),
                version_tokens=version_tokens,
                merged=False,
            )

        return await self._db.run_write(_insert_op)
