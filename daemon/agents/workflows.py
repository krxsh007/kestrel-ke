"""Proactive Phase 5 gardener workflows for Kestrel (`kestrel-ke`).

Implements four background knowledge-maintenance workflows that stage unified
diffs for human review rather than mutating vault files directly:

1. Link suggester (vector cosine similarity or shared canonical entities)
2. Deterministic-first bi-temporal contradiction and supersession detector
3. Zero-LLM blast-radius auditor (delegates to ``KnowledgeGraph.analyze_impact``)
4. Stale open-task auditor
"""

from __future__ import annotations

import logging
import re
import sqlite3
import uuid
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from daemon.agents.diff_applier import SandboxedDiffApplier, generate_unified_diff
from daemon.api.events import EventBus
from daemon.config import EngineConfig
from daemon.retrieval.graph import GraphEdge, KnowledgeGraph
from daemon.storage.db import DatabaseManager
from daemon.storage.vector_store import VectorStore

logger = logging.getLogger(__name__)

NLIVerifier = Callable[
    [str, str],
    Awaitable[tuple[Literal["CONTRADICT", "SUPERSEDE", "NEUTRAL"], float]],
]

_CONFLICT_ENTITY_TYPES: frozenset[str] = frozenset({"Decision", "Project", "Tool", "Concept"})
_WIKILINK_RE = re.compile(r"\[\[([^\[\]]+)\]\]")
_UNCHECKED_TASK_RE = re.compile(r"^\s*[-*]\s+\[\s\]\s+(.+)$", re.MULTILINE)
_GARDENER_ANNOTATION_LINE_RE = re.compile(
    r"^\s*>\s*(?:\[(?:SUPERSEDED|CONFLICT|IMPACTED|Stale Tasks)\b|Related:\s*\[\[).*$",
    re.MULTILINE | re.IGNORECASE,
)

_NEGATIVE_CUE_RE = re.compile(
    r"\b("
    r"do\s+not\s+use|don't\s+use|never\s+use|stop\s+using|avoid\s+using|"
    r"avoid|deprecat(?:e|ed|ing|ion)|drop(?:ped|ping)?|remove(?:d)?|"
    r"replace(?:d|s|ing)?|instead\s+of|migrate\s+from|migrating\s+from|"
    r"move\s+(?:away\s+)?from|switch(?:ed|ing)?\s+(?:away\s+)?from|"
    r"rather\s+than|no\s+longer|supersed(?:e|ed|es|ing)|"
    r"ban(?:ned)?|prohibit(?:ed)?|reject(?:ed)?|abandoned?"
    r")\b",
    re.IGNORECASE,
)
_POSITIVE_CUE_RE = re.compile(
    r"\b("
    r"use|using|adopt(?:ed|ing)?|choose|chose|chosen|select(?:ed)?|"
    r"recommend(?:ed)?|standardize\s+on|standardised\s+on|built\s+with|"
    r"powered\s+by|depend(?:s)?\s+on|switch(?:ed)?\s+to|migrate\s+to|"
    r"we\s+will\s+use|we\s+use|keep\s+using"
    r")\b",
    re.IGNORECASE,
)
_SUPERSESSION_CUE_RE = re.compile(
    r"\b("
    r"replace(?:d|s|ing)?|instead\s+of|migrate\s+from|migrating\s+from|"
    r"move\s+(?:away\s+)?from|switch(?:ed|ing)?\s+to|switch(?:ed|ing)?\s+from|"
    r"deprecat(?:e|ed|ing)|no\s+longer|supersed(?:e|ed|es|ing)|rather\s+than"
    r")\b",
    re.IGNORECASE,
)
_CHOICE_RE = re.compile(
    r"\b(?:use|adopt|choose|chose|select|standardize\s+on|standardised\s+on|"
    r"switch(?:ed)?\s+to|migrate\s+to|decided\s+(?:on|to\s+use)|"
    r"backend\s+is|database\s+is|engine\s+is|store\s+is)\s+"
    r"([A-Za-z0-9][A-Za-z0-9._+-]{1,30})",
    re.IGNORECASE,
)
_CHOICE_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "this",
        "that",
        "these",
        "those",
        "our",
        "your",
        "their",
        "new",
        "old",
        "it",
        "its",
        "for",
        "to",
        "in",
        "on",
        "with",
        "instead",
        "not",
        "no",
        "as",
        "by",
        "all",
        "any",
        "more",
        "only",
    }
)


@dataclass(frozen=True)
class ConflictDecision:
    """Bi-temporal resolution outcome for a conflicting or superseding block pair."""

    conflict_class: Literal["SUPERSEDED", "CONFLICT"]
    older_block_id: str
    newer_block_id: str
    older_file_path: str
    newer_file_path: str
    entity_id: str
    entity_name: str
    confidence: float
    rationale: str


@dataclass(frozen=True)
class _BlockRecord:
    """Internal snapshot of a Markdown block joined with its document metadata."""

    block_id: str
    doc_id: str
    file_path: str
    title: str | None
    doc_timestamp: str | None
    content: str
    char_end: int | None = None


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _parse_iso_timestamp(value: str | None) -> datetime | None:
    """Parse an ISO 8601 timestamp or ``YYYY-MM-DD`` date string into UTC datetime."""
    if value is None:
        return None
    raw = value.strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = f"{raw[:-1]}+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _compare_timestamps(ts_a: str | None, ts_b: str | None) -> int | None:
    """Return -1 if ts_a < ts_b, 0 if equal, 1 if ts_a > ts_b, or None if incomparable."""
    dt_a = _parse_iso_timestamp(ts_a)
    dt_b = _parse_iso_timestamp(ts_b)
    if dt_a is None or dt_b is None:
        return None
    if dt_a < dt_b:
        return -1
    if dt_a > dt_b:
        return 1
    return 0


def _display_target(title: str | None, file_path: Path | str) -> str:
    """Return a clean wikilink label preferring the document title over file stem."""
    if title and title.strip():
        return title.strip()
    return Path(file_path).stem


def _read_markdown_file(file_path: Path | str) -> str | None:
    """Safely read a UTF-8 Markdown file, returning ``None`` if unavailable."""
    path = Path(file_path)
    if not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _has_wikilink(text: str, *, target_stem: str, target_title: str | None) -> bool:
    """Return True if ``text`` already contains a wikilink targeting ``target``."""
    candidates = {target_stem.strip().lower()}
    if target_title and target_title.strip():
        candidates.add(target_title.strip().lower())
    candidates.discard("")
    if not candidates:
        return False

    for match in _WIKILINK_RE.finditer(text):
        raw = match.group(1)
        cleaned = raw.split("|", 1)[0].split("#", 1)[0].strip().lower()
        if cleaned in candidates:
            return True
    return False


def _strip_gardener_annotations(text: str) -> str:
    """Strip previously generated gardener callouts before conflict detection."""
    return _GARDENER_ANNOTATION_LINE_RE.sub("", text).strip()


def _extract_choices(text: str) -> set[str]:
    """Extract normalized technology/option tokens from choice statements."""
    choices: set[str] = set()
    for match in _CHOICE_RE.finditer(text):
        token = match.group(1).strip(".,;:!?`'\"()[]").lower()
        if len(token) >= 2 and token not in _CHOICE_STOPWORDS:
            choices.add(token)
    return choices


def _detect_deterministic_cue(
    text_a: str,
    text_b: str,
    *,
    entity_type: str,
) -> tuple[bool, float, str]:
    """Check whether two blocks exhibit deterministic conflict or supersession cues."""
    clean_a = _strip_gardener_annotations(text_a)
    clean_b = _strip_gardener_annotations(text_b)
    if not clean_a or not clean_b:
        return False, 0.0, ""

    neg_a = _NEGATIVE_CUE_RE.search(clean_a)
    neg_b = _NEGATIVE_CUE_RE.search(clean_b)
    pos_a = _POSITIVE_CUE_RE.search(clean_a)
    pos_b = _POSITIVE_CUE_RE.search(clean_b)
    sup_a = _SUPERSESSION_CUE_RE.search(clean_a)
    sup_b = _SUPERSESSION_CUE_RE.search(clean_b)

    if (neg_a and pos_b) or (neg_b and pos_a):
        cue = (neg_a or neg_b)
        cue_text = cue.group(0) if cue is not None else "opposing polarity"
        return (
            True,
            0.88 if (sup_a or sup_b) else 0.85,
            f"Opposing polarity detected ('{cue_text}')",
        )

    if sup_a or sup_b:
        cue = sup_a or sup_b
        cue_text = cue.group(0) if cue is not None else "supersession cue"
        return True, 0.86, f"Supersession/replacement cue detected ('{cue_text}')"

    choices_a = _extract_choices(clean_a)
    choices_b = _extract_choices(clean_b)
    if (
        choices_a
        and choices_b
        and choices_a.isdisjoint(choices_b)
        and (entity_type == "Decision" or (pos_a and pos_b))
    ):
        sample_a = sorted(choices_a)[0]
        sample_b = sorted(choices_b)[0]
        return (
            True,
            0.85,
            f"Differing choice statements ('{sample_a}' vs '{sample_b}')",
        )

    return False, 0.0, ""


class GardenerWorkflows:
    """Proactive background workflows that stage sandboxed Markdown diffs."""

    def __init__(
        self,
        db: DatabaseManager,
        graph: KnowledgeGraph,
        diff_applier: SandboxedDiffApplier,
        config: EngineConfig,
        *,
        nli_verifier: NLIVerifier | None = None,
        event_bus: EventBus | None = None,
    ) -> None:
        self.db = db
        self.graph = graph
        self.diff_applier = diff_applier
        self.config = config
        self.nli_verifier = nli_verifier
        self.event_bus = event_bus

    @staticmethod
    def _append_section_diff(file_path: Path, addition: str) -> str:
        """Read ``file_path``, append ``addition`` with clean spacing, and return unified diff."""
        original_text = file_path.read_text(encoding="utf-8")
        body = addition.strip("\n")
        if not body:
            return generate_unified_diff(file_path, original_text, original_text)
        if not original_text:
            updated_text = f"{body}\n"
        elif original_text.endswith("\n\n"):
            updated_text = f"{original_text}{body}\n"
        elif original_text.endswith("\n"):
            updated_text = f"{original_text}\n{body}\n"
        else:
            updated_text = f"{original_text}\n\n{body}\n"
        return generate_unified_diff(file_path, original_text, updated_text)

    @classmethod
    def _insert_at_block_span_diff(
        cls,
        file_path: Path,
        char_end: int | None,
        addition: str,
    ) -> str:
        """Insert ``addition`` surgically after the block ending at ``char_end``.

        Falls back to ``_append_section_diff`` when ``char_end`` is missing or out
        of bounds. Preserves standard unified diff context (``n=3``) for safe
        rebasing.
        """
        original_text = file_path.read_text(encoding="utf-8")
        body = addition.strip()
        if not body:
            return generate_unified_diff(file_path, original_text, original_text)

        if char_end is None or not (0 < char_end <= len(original_text)):
            return cls._append_section_diff(file_path, addition)

        if original_text[char_end - 1] == "\n":
            insert_pos = char_end
            updated_text = f"{original_text[:insert_pos]}\n{body}\n{original_text[insert_pos:]}"
        else:
            newline_idx = original_text.find("\n", char_end)
            if newline_idx == -1:
                updated_text = f"{original_text}\n\n{body}\n"
            else:
                insert_pos = newline_idx + 1
                updated_text = (
                    f"{original_text[:insert_pos]}\n{body}\n{original_text[insert_pos:]}"
                )

        return generate_unified_diff(file_path, original_text, updated_text)

    async def run_link_suggester(self, *, min_similarity: float = 0.85) -> list[dict[str, Any]]:
        """Suggest missing wikilinks between semantically similar or entity-sharing notes."""
        doc_rows = await self.db.fetch_all(
            "SELECT doc_id, path, title FROM documents "
            "WHERE source_type = 'markdown' ORDER BY path"
        )
        if len(doc_rows) < 2:
            return []

        docs: dict[str, dict[str, Any]] = {str(r["doc_id"]): r for r in doc_rows}
        block_rows = await self.db.fetch_all(
            "SELECT b.block_id, b.doc_id FROM blocks b "
            "JOIN documents d ON b.doc_id = d.doc_id "
            "WHERE d.source_type = 'markdown' ORDER BY d.path, b.block_index"
        )
        doc_blocks: dict[str, list[str]] = defaultdict(list)
        for row in block_rows:
            doc_blocks[str(row["doc_id"])].append(str(row["block_id"]))

        # Directed pair -> (confidence, reasons)
        pair_scores: dict[tuple[str, str], float] = {}
        pair_reasons: dict[tuple[str, str], list[str]] = defaultdict(list)

        def _record(doc_a: str, doc_b: str, score: float, reason: str) -> None:
            key = (doc_a, doc_b)
            prev = pair_scores.get(key)
            if prev is None or score > prev:
                pair_scores[key] = score
            if reason not in pair_reasons[key]:
                pair_reasons[key].append(reason)

        # (a) Vector cosine similarity via block_vectors_blob dot products.
        vec_rows = await self.db.fetch_all(
            "SELECT bv.block_id, bv.embedding, b.doc_id "
            "FROM block_vectors_blob bv "
            "JOIN blocks b ON bv.block_id = b.block_id "
            "JOIN documents d ON b.doc_id = d.doc_id "
            "WHERE d.source_type = 'markdown'"
        )
        if len(vec_rows) >= 2:
            vec_doc_ids: list[str] = []
            vectors: list[npt.NDArray[np.float32]] = []
            dim = self.db.embedding_dim
            for row in vec_rows:
                raw_blob = row["embedding"]
                if not isinstance(raw_blob, (bytes, bytearray, memoryview)):
                    continue
                arr = np.frombuffer(raw_blob, dtype=np.float32).copy()
                if arr.shape[0] != dim:
                    continue
                norm = float(np.linalg.norm(arr))
                if norm <= 0.0:
                    continue
                vectors.append(arr / norm)
                vec_doc_ids.append(str(row["doc_id"]))

            if len(vectors) >= 2:
                matrix = np.vstack(vectors)
                sim_matrix = matrix @ matrix.T
                count = len(vec_doc_ids)
                for i in range(count):
                    doc_i = vec_doc_ids[i]
                    for j in range(i + 1, count):
                        doc_j = vec_doc_ids[j]
                        if doc_i == doc_j:
                            continue
                        sim = float(max(-1.0, min(1.0, float(sim_matrix[i, j]))))
                        if sim >= min_similarity:
                            reason = f"High vector similarity ({sim:.2f})"
                            _record(doc_i, doc_j, sim, reason)
                            _record(doc_j, doc_i, sim, reason)

        # (b) Shared canonical entities in KnowledgeGraph (confidence 0.85).
        entity_to_docs: dict[str, set[str]] = defaultdict(set)
        for doc_id, block_ids in doc_blocks.items():
            for entity_id in self.graph.entities_for_blocks(block_ids):
                entity_to_docs[entity_id].add(doc_id)

        shared_entity_names: dict[tuple[str, str], list[str]] = defaultdict(list)
        for entity_id, linked_docs in entity_to_docs.items():
            if len(linked_docs) < 2:
                continue
            entity = self.graph.get_entity(entity_id)
            entity_name = entity.canonical_name if entity is not None else entity_id
            ordered_docs = sorted(linked_docs)
            for i in range(len(ordered_docs)):
                for j in range(i + 1, len(ordered_docs)):
                    d_a, d_b = ordered_docs[i], ordered_docs[j]
                    shared_entity_names[(d_a, d_b)].append(entity_name)
                    shared_entity_names[(d_b, d_a)].append(entity_name)

        for (doc_a, doc_b), names in shared_entity_names.items():
            top_names = ", ".join(sorted(set(names))[:3])
            reason = f"Shared canonical entity: {top_names}"
            _record(doc_a, doc_b, 0.85, reason)

        min_confidence = self.config.gardener.min_confidence
        staged: list[dict[str, Any]] = []
        file_text_cache: dict[str, str | None] = {}

        ordered_pairs = sorted(
            pair_scores.keys(),
            key=lambda pair: (str(docs[pair[0]]["path"]), str(docs[pair[1]]["path"])),
        )
        for doc_a, doc_b in ordered_pairs:
            confidence = pair_scores[(doc_a, doc_b)]
            if confidence < min_confidence:
                continue

            path_a_str = str(docs[doc_a]["path"])
            path_b_str = str(docs[doc_b]["path"])
            path_a = Path(path_a_str)
            path_b = Path(path_b_str)
            title_b = str(docs[doc_b]["title"]) if docs[doc_b]["title"] is not None else None

            if path_a_str not in file_text_cache:
                file_text_cache[path_a_str] = _read_markdown_file(path_a)
            text_a = file_text_cache[path_a_str]
            if text_a is None:
                continue

            if _has_wikilink(text_a, target_stem=path_b.stem, target_title=title_b):
                continue

            target_label = _display_target(title_b, path_b)
            addition = f"\n> Related: [[{target_label}]]\n"
            if f"> Related: [[{target_label}]]" in text_a:
                continue

            unified_diff = self._append_section_diff(path_a, addition)
            rationale = "; ".join(pair_reasons[(doc_a, doc_b)])
            result = await self.diff_applier.stage_diff(
                file_path=path_a,
                unified_diff=unified_diff,
                agent_type="link_suggester",
                rationale=rationale,
                confidence=confidence,
                conflict_class=None,
            )
            if result is not None:
                staged.append(result)

        return staged

    async def _load_markdown_blocks(self) -> dict[str, _BlockRecord]:
        rows = await self.db.fetch_all(
            "SELECT b.block_id, b.doc_id, b.content, b.char_end, "
            "d.path, d.title, d.doc_timestamp "
            "FROM blocks b "
            "JOIN documents d ON b.doc_id = d.doc_id "
            "WHERE d.source_type = 'markdown' "
            "ORDER BY d.path, b.block_index"
        )
        records: dict[str, _BlockRecord] = {}
        for row in rows:
            block_id = str(row["block_id"])
            records[block_id] = _BlockRecord(
                block_id=block_id,
                doc_id=str(row["doc_id"]),
                file_path=str(row["path"]),
                title=str(row["title"]) if row["title"] is not None else None,
                doc_timestamp=(
                    str(row["doc_timestamp"]) if row["doc_timestamp"] is not None else None
                ),
                content=str(row["content"]),
                char_end=int(row["char_end"]) if row["char_end"] is not None else None,
            )
        return records

    def _authority_and_edge_for(
        self,
        block_id: str,
        entity_id: str,
    ) -> tuple[float, str | None]:
        """Return ``(max_authority_weight, representative_edge_id)`` for active edges."""
        best_aw: float | None = None
        best_edge_id: str | None = None
        for edge in self.graph.edges_for_block(block_id):
            if not self.graph.is_edge_active(edge):
                continue
            if edge.src_entity_id != entity_id and edge.dst_entity_id != entity_id:
                continue
            if best_aw is None or edge.authority_weight > best_aw:
                best_aw = edge.authority_weight
                best_edge_id = edge.edge_id
        return (best_aw if best_aw is not None else 1.0, best_edge_id)

    async def _mark_edges_superseded(
        self,
        *,
        older_block_id: str,
        valid_to: str,
        superseded_by_edge_id: str | None,
    ) -> int:
        """Close active edges sourced from ``older_block_id`` in SQLite."""

        def _op(conn: sqlite3.Connection, _vs: VectorStore) -> int:
            if superseded_by_edge_id is not None:
                cur = conn.execute(
                    "UPDATE edges SET valid_to = ?, superseded_by_edge_id = ? "
                    "WHERE source_block_id = ? AND valid_to IS NULL "
                    "AND superseded_by_edge_id IS NULL AND edge_id != ?",
                    (valid_to, superseded_by_edge_id, older_block_id, superseded_by_edge_id),
                )
            else:
                cur = conn.execute(
                    "UPDATE edges SET valid_to = ? "
                    "WHERE source_block_id = ? AND valid_to IS NULL "
                    "AND superseded_by_edge_id IS NULL",
                    (valid_to, older_block_id),
                )
            return int(cur.rowcount)

        return await self.db.run_write(_op)

    async def _ensure_contradicts_edge(
        self,
        *,
        src_entity_id: str,
        dst_entity_id: str,
        source_block_id: str,
        authority_weight: float,
        valid_from: str | None,
    ) -> bool:
        """Insert an active ``CONTRADICTS`` edge if none exists between the entity pair."""
        now = _utc_now_iso()
        edge_id = str(uuid.uuid4())

        def _op(conn: sqlite3.Connection, _vs: VectorStore) -> bool:
            existing = conn.execute(
                "SELECT edge_id FROM edges "
                "WHERE relation_type = 'CONTRADICTS' "
                "AND valid_to IS NULL AND superseded_by_edge_id IS NULL "
                "AND ((src_entity_id = ? AND dst_entity_id = ?) "
                "     OR (src_entity_id = ? AND dst_entity_id = ?)) "
                "LIMIT 1",
                (src_entity_id, dst_entity_id, dst_entity_id, src_entity_id),
            ).fetchone()
            if existing is not None:
                return False
            conn.execute(
                "INSERT INTO edges("
                "edge_id, src_entity_id, dst_entity_id, relation_type, source_block_id, "
                "weight, authority_weight, valid_from, valid_to, ingested_at, "
                "superseded_by_edge_id, created_at"
                ") VALUES (?, ?, ?, 'CONTRADICTS', ?, 1.0, ?, ?, NULL, ?, NULL, ?)",
                (
                    edge_id,
                    src_entity_id,
                    dst_entity_id,
                    source_block_id,
                    authority_weight,
                    valid_from,
                    now,
                    now,
                ),
            )
            return True

        return await self.db.run_write(_op)

    def _resolve_bitemporal_decision(
        self,
        *,
        block_a: _BlockRecord,
        block_b: _BlockRecord,
        entity_id: str,
        entity_name: str,
        raw_confidence: float,
        rationale: str,
        explicit_supersedes: bool,
        aw_a: float,
        aw_b: float,
    ) -> ConflictDecision:
        """Apply deterministic Rule 1 (SUPERSEDED) vs Rule 2 (CONFLICT)."""
        cmp_ts = _compare_timestamps(block_a.doc_timestamp, block_b.doc_timestamp)

        # Orient so ``older`` is chronologically earlier when timestamps are strictly ordered.
        if cmp_ts == 1:
            older, newer = block_b, block_a
            older_aw, newer_aw = aw_b, aw_a
            strictly_ordered = True
        elif cmp_ts == -1:
            older, newer = block_a, block_b
            older_aw, newer_aw = aw_a, aw_b
            strictly_ordered = True
        else:
            older, newer = block_a, block_b
            older_aw, newer_aw = aw_a, aw_b
            strictly_ordered = False

        confidence = max(0.85, min(1.0, raw_confidence))

        if explicit_supersedes or (strictly_ordered and newer_aw >= older_aw):
            return ConflictDecision(
                conflict_class="SUPERSEDED",
                older_block_id=older.block_id,
                newer_block_id=newer.block_id,
                older_file_path=older.file_path,
                newer_file_path=newer.file_path,
                entity_id=entity_id,
                entity_name=entity_name,
                confidence=confidence,
                rationale=rationale,
            )

        return ConflictDecision(
            conflict_class="CONFLICT",
            older_block_id=older.block_id,
            newer_block_id=newer.block_id,
            older_file_path=older.file_path,
            newer_file_path=newer.file_path,
            entity_id=entity_id,
            entity_name=entity_name,
            confidence=confidence,
            rationale=rationale,
        )

    async def run_contradiction_detector(self) -> list[dict[str, Any]]:
        """Run deterministic-first bi-temporal contradiction and supersession detection."""
        blocks = await self._load_markdown_blocks()
        if len(blocks) < 2:
            return []

        entity_to_blocks: dict[str, list[str]] = defaultdict(list)
        for block_id in blocks:
            for entity_id in self.graph.entities_for_blocks([block_id]):
                entity_to_blocks[entity_id].append(block_id)

        min_confidence = self.config.gardener.min_confidence
        seen_pairs: set[tuple[str, str, str]] = set()
        candidates: list[
            tuple[
                _BlockRecord,
                _BlockRecord,
                str,
                str,
                float,
                str,
                bool,
                float,
                float,
                str | None,
                str,
                str,
            ]
        ] = []

        # (a) Explicit active CONTRADICTS / SUPERSEDES edges.
        active_edges: list[GraphEdge] = []
        for _src, _dst, data in self.graph.graph.edges(data=True):
            edge_obj: GraphEdge | None = data.get("edge")
            if edge_obj is None:
                continue
            if edge_obj.relation_type.upper() not in ("CONTRADICTS", "SUPERSEDES"):
                continue
            if not self.graph.is_edge_active(edge_obj):
                continue
            active_edges.append(edge_obj)
        active_edges.sort(key=lambda e: e.edge_id)

        for edge in active_edges:
            newer_block = blocks.get(edge.source_block_id)
            if newer_block is None:
                continue

            other_candidates = [
                blocks[bid]
                for bid in entity_to_blocks.get(edge.dst_entity_id, ())
                if bid in blocks and blocks[bid].doc_id != newer_block.doc_id
            ]
            if not other_candidates:
                other_candidates = [
                    blocks[bid]
                    for bid in entity_to_blocks.get(edge.src_entity_id, ())
                    if bid in blocks and blocks[bid].doc_id != newer_block.doc_id
                ]
            if not other_candidates:
                continue

            # Prefer the chronologically earliest counterpart for explicit supersession.
            other_candidates.sort(
                key=lambda b: (b.doc_timestamp or "9999", b.file_path, b.block_id)
            )
            older_block = other_candidates[0]
            pair_key = (
                min(older_block.block_id, newer_block.block_id),
                max(older_block.block_id, newer_block.block_id),
                edge.dst_entity_id,
            )
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            dst_entity = self.graph.get_entity(edge.dst_entity_id)
            entity_name = (
                dst_entity.canonical_name if dst_entity is not None else edge.dst_name
            )
            aw_older, _ = self._authority_and_edge_for(older_block.block_id, edge.dst_entity_id)
            is_supersedes = edge.relation_type.upper() == "SUPERSEDES"
            rationale = (
                f"Explicit {edge.relation_type.upper()} edge on '{entity_name}'"
            )
            candidates.append(
                (
                    older_block,
                    newer_block,
                    edge.dst_entity_id,
                    entity_name,
                    0.95,
                    rationale,
                    is_supersedes,
                    aw_older,
                    edge.authority_weight,
                    edge.edge_id,
                    edge.src_entity_id,
                    edge.dst_entity_id,
                )
            )

        # (b) Shared canonical entities (Decision / Project / Tool / Concept) across files.
        for entity_id in sorted(entity_to_blocks):
            entity = self.graph.get_entity(entity_id)
            if entity is None or entity.entity_type not in _CONFLICT_ENTITY_TYPES:
                continue
            linked_ids = sorted(set(entity_to_blocks[entity_id]))
            if len(linked_ids) < 2:
                continue

            for i in range(len(linked_ids)):
                block_a = blocks[linked_ids[i]]
                for j in range(i + 1, len(linked_ids)):
                    block_b = blocks[linked_ids[j]]
                    if block_a.doc_id == block_b.doc_id:
                        continue
                    pair_key = (
                        min(block_a.block_id, block_b.block_id),
                        max(block_a.block_id, block_b.block_id),
                        entity_id,
                    )
                    if pair_key in seen_pairs:
                        continue

                    has_cue, cue_conf, cue_reason = _detect_deterministic_cue(
                        block_a.content,
                        block_b.content,
                        entity_type=entity.entity_type,
                    )
                    raw_conf = cue_conf
                    rationale = (
                        f"{cue_reason} regarding '{entity.canonical_name}'"
                        if cue_reason
                        else f"Potential conflict regarding '{entity.canonical_name}'"
                    )

                    if self.nli_verifier is not None:
                        clean_a = _strip_gardener_annotations(block_a.content)
                        clean_b = _strip_gardener_annotations(block_b.content)
                        verdict, nli_conf = await self.nli_verifier(clean_a, clean_b)
                        if verdict == "NEUTRAL":
                            continue
                        raw_conf = max(0.0, min(1.0, float(nli_conf)))
                        rationale = (
                            f"NLI classified pair as {verdict} ({raw_conf:.2f}) "
                            f"for '{entity.canonical_name}'"
                        )
                    elif not has_cue:
                        continue

                    if raw_conf < min_confidence:
                        continue

                    seen_pairs.add(pair_key)
                    aw_a, _edge_a = self._authority_and_edge_for(block_a.block_id, entity_id)
                    aw_b, _edge_b = self._authority_and_edge_for(block_b.block_id, entity_id)
                    candidates.append(
                        (
                            block_a,
                            block_b,
                            entity_id,
                            entity.canonical_name,
                            raw_conf,
                            rationale,
                            False,
                            aw_a,
                            aw_b,
                            None,
                            entity_id,
                            entity_id,
                        )
                    )

        staged_diffs: list[dict[str, Any]] = []
        affected_entity_ids: set[str] = set()
        graph_dirty = False
        file_text_cache: dict[str, str | None] = {}

        for (
            block_a,
            block_b,
            entity_id,
            entity_name,
            raw_conf,
            rationale,
            explicit_supersedes,
            aw_a,
            aw_b,
            explicit_newer_edge_id,
            edge_src_id,
            edge_dst_id,
        ) in candidates:
            if raw_conf < min_confidence:
                continue

            decision = self._resolve_bitemporal_decision(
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

            if decision.confidence < min_confidence:
                continue

            older_block = blocks[decision.older_block_id]
            newer_block = blocks[decision.newer_block_id]
            newer_label = _display_target(newer_block.title, newer_block.file_path)

            if decision.older_file_path not in file_text_cache:
                file_text_cache[decision.older_file_path] = _read_markdown_file(
                    decision.older_file_path
                )
            older_text = file_text_cache[decision.older_file_path]

            if decision.conflict_class == "SUPERSEDED":
                ts_label = newer_block.doc_timestamp or _utc_now_iso()
                _, newer_edge_id = self._authority_and_edge_for(
                    newer_block.block_id,
                    decision.entity_id,
                )
                superseded_by_id = explicit_newer_edge_id or newer_edge_id
                updated_rows = await self._mark_edges_superseded(
                    older_block_id=decision.older_block_id,
                    valid_to=ts_label,
                    superseded_by_edge_id=superseded_by_id,
                )
                if updated_rows > 0:
                    graph_dirty = True

                if older_text is None:
                    continue
                marker = f"> [SUPERSEDED by [[{newer_label}]]"
                if marker in older_text:
                    continue
                addition = (
                    f"\n> [SUPERSEDED by [[{newer_label}]] on {ts_label}]: "
                    f"{decision.rationale}\n"
                )
                unified_diff = self._insert_at_block_span_diff(
                    Path(decision.older_file_path),
                    older_block.char_end,
                    addition,
                )
                result = await self.diff_applier.stage_diff(
                    file_path=decision.older_file_path,
                    unified_diff=unified_diff,
                    agent_type="contradiction",
                    rationale=decision.rationale,
                    confidence=decision.confidence,
                    conflict_class="SUPERSEDED",
                )
                if result is not None:
                    staged_diffs.append(result)
            else:
                inserted = await self._ensure_contradicts_edge(
                    src_entity_id=edge_src_id,
                    dst_entity_id=edge_dst_id,
                    source_block_id=decision.newer_block_id,
                    authority_weight=aw_b,
                    valid_from=newer_block.doc_timestamp,
                )
                if inserted:
                    graph_dirty = True

                if self.event_bus is not None:
                    await self.event_bus.publish(
                        "conflict_detected",
                        {
                            "conflict_class": decision.conflict_class,
                            "entity_id": decision.entity_id,
                            "entity_name": decision.entity_name,
                            "older_block_id": decision.older_block_id,
                            "newer_block_id": decision.newer_block_id,
                            "older_file_path": decision.older_file_path,
                            "newer_file_path": decision.newer_file_path,
                            "confidence": decision.confidence,
                            "rationale": decision.rationale,
                        },
                    )

                affected_entity_ids.add(decision.entity_id)
                affected_entity_ids.add(edge_src_id)
                affected_entity_ids.add(edge_dst_id)

                if older_text is None:
                    continue
                marker = f"> [CONFLICT with [[{newer_label}]]]"
                if marker in older_text:
                    continue
                addition = f"\n> [CONFLICT with [[{newer_label}]]]: {decision.rationale}\n"
                unified_diff = self._insert_at_block_span_diff(
                    Path(decision.older_file_path),
                    older_block.char_end,
                    addition,
                )
                result = await self.diff_applier.stage_diff(
                    file_path=decision.older_file_path,
                    unified_diff=unified_diff,
                    agent_type="contradiction",
                    rationale=decision.rationale,
                    confidence=decision.confidence,
                    conflict_class="CONFLICT",
                )
                if result is not None:
                    staged_diffs.append(result)

        if graph_dirty:
            await self.db.bump_graph_epoch()
            await self.graph.load_from_db(self.db)

        if affected_entity_ids:
            impact_diffs = await self.run_blast_radius_auditor(sorted(affected_entity_ids))
            staged_diffs.extend(impact_diffs)

        return staged_diffs

    async def run_blast_radius_auditor(
        self,
        changed_entities: Sequence[str],
        *,
        max_hops: int = 3,
    ) -> list[dict[str, Any]]:
        """Run deterministic zero-LLM blast-radius analysis and stage ``IMPACTED`` diffs."""
        confidence = 0.90
        if confidence < self.config.gardener.min_confidence:
            return []

        staged: list[dict[str, Any]] = []
        seen_annotations: set[tuple[str, str, str]] = set()
        file_text_cache: dict[str, str | None] = {}
        block_char_ends: dict[str, int | None] = {}

        for entity_ref in changed_entities:
            blast = self.graph.analyze_impact(entity_ref, max_hops=max_hops)
            if not blast.impacted_nodes:
                continue
            root_label = ", ".join(blast.root_names) if blast.root_names else entity_ref

            for node in blast.impacted_nodes:
                if not node.file_path:
                    continue
                dedupe_key = (node.file_path, root_label, node.entity_id)
                if dedupe_key in seen_annotations:
                    continue
                seen_annotations.add(dedupe_key)

                if node.file_path not in file_text_cache:
                    file_text_cache[node.file_path] = _read_markdown_file(node.file_path)
                file_text = file_text_cache[node.file_path]
                if file_text is None:
                    continue

                chain_parts: list[str] | None = None
                for chain in blast.chains:
                    if node.canonical_name in chain:
                        idx = chain.index(node.canonical_name)
                        chain_parts = chain[: idx + 1]
                        break
                chain_text = (
                    " -> ".join(chain_parts)
                    if chain_parts
                    else f"{root_label} -> {node.canonical_name}"
                )

                marker = f"> [IMPACTED by {root_label} (hop {node.hop_distance})]: {chain_text}"
                if marker in file_text:
                    continue

                rationale = (
                    f"Downstream entity '{node.canonical_name}' depends on '{root_label}' "
                    f"(hop {node.hop_distance}): {chain_text}"
                )
                char_end: int | None = None
                if node.source_block_id:
                    if node.source_block_id not in block_char_ends:
                        span_row = await self.db.fetch_one(
                            "SELECT char_end FROM blocks WHERE block_id = ?",
                            (node.source_block_id,),
                        )
                        block_char_ends[node.source_block_id] = (
                            int(span_row["char_end"])
                            if span_row is not None and span_row["char_end"] is not None
                            else None
                        )
                    char_end = block_char_ends[node.source_block_id]

                unified_diff = self._insert_at_block_span_diff(
                    Path(node.file_path),
                    char_end,
                    f"\n{marker}\n",
                )
                result = await self.diff_applier.stage_diff(
                    file_path=node.file_path,
                    unified_diff=unified_diff,
                    agent_type="blast_radius",
                    rationale=rationale,
                    confidence=confidence,
                    conflict_class="IMPACTED",
                )
                if result is not None:
                    staged.append(result)

        return staged

    async def run_stale_task_auditor(
        self,
        *,
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Flag unchecked Markdown tasks in notes older than ``stale_task_days``."""
        confidence = 0.85
        if confidence < self.config.gardener.min_confidence:
            return []

        reference_now = now if now is not None else datetime.now(UTC)
        if reference_now.tzinfo is None:
            reference_now = reference_now.replace(tzinfo=UTC)
        cutoff = reference_now - timedelta(days=self.config.gardener.stale_task_days)

        doc_rows = await self.db.fetch_all(
            "SELECT doc_id, path, title, doc_timestamp, updated_at "
            "FROM documents WHERE source_type = 'markdown' ORDER BY path"
        )
        staged: list[dict[str, Any]] = []

        for row in doc_rows:
            doc_ts = _parse_iso_timestamp(
                str(row["doc_timestamp"]) if row["doc_timestamp"] is not None else None
            )
            if doc_ts is None:
                doc_ts = _parse_iso_timestamp(
                    str(row["updated_at"]) if row["updated_at"] is not None else None
                )
            if doc_ts is None or doc_ts >= cutoff:
                continue

            file_path = Path(str(row["path"]))
            content = _read_markdown_file(file_path)
            if content is None:
                continue

            clean_content = _strip_gardener_annotations(content)
            tasks = [
                match.group(1).strip()
                for match in _UNCHECKED_TASK_RE.finditer(clean_content)
                if match.group(1).strip()
            ]
            if not tasks:
                continue

            if "> [Stale Tasks]" in content:
                continue

            date_label = doc_ts.date().isoformat()
            task_lines = "\n".join(f"> - [ ] {task}" for task in tasks)
            addition = (
                f"\n> [Stale Tasks] Open tasks older than {self.config.gardener.stale_task_days} "
                f"days (note dated {date_label}):\n{task_lines}\n"
            )
            rationale = (
                f"Found {len(tasks)} unchecked task(s) in note dated {date_label} "
                f"(cutoff {cutoff.date().isoformat()})"
            )
            unified_diff = self._append_section_diff(file_path, addition)
            result = await self.diff_applier.stage_diff(
                file_path=file_path,
                unified_diff=unified_diff,
                agent_type="stale_task",
                rationale=rationale,
                confidence=confidence,
                conflict_class=None,
            )
            if result is not None:
                staged.append(result)

        return staged

    async def run_all(
        self,
        *,
        now: datetime | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """Run all proactive gardener workflows and return staged diffs per workflow."""
        link_diffs = await self.run_link_suggester()
        contradiction_diffs = await self.run_contradiction_detector()
        stale_task_diffs = await self.run_stale_task_auditor(now=now)
        return {
            "link_suggester": link_diffs,
            "contradiction": contradiction_diffs,
            "stale_task": stale_task_diffs,
        }
