"""Async Pydantic-enforced bi-temporal entity and relation extractor.

Extracts typed entities and bi-temporal edges from indexed document blocks
using a local OpenAI-compatible LLM (with retries on invalid JSON/schema) or a
deterministic zero-LLM heuristic fallback. Background extraction yields whenever
an interactive query signals ``query_active_event``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import sqlite3
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Literal, cast

import httpx
from pydantic import BaseModel, Field, ValidationError

from daemon.config import EngineConfig
from daemon.retrieval.canonicalizer import (
    CanonicalEntity,
    VersionSafeCanonicalizer,
    normalize_entity_name,
)
from daemon.storage.db import DatabaseManager
from daemon.storage.vector_store import VectorStore

logger = logging.getLogger(__name__)

EntityType = Literal["Concept", "Person", "Project", "Decision", "Tool", "Document"]
RelationType = Literal[
    "DEPENDS_ON",
    "CONTRADICTS",
    "REFERENCES",
    "DECIDED_BY",
    "PART_OF",
    "SUPERSEDES",
]

LLMCaller = Callable[[str], Awaitable[str]]

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_WIKILINK_RE = re.compile(r"\[\[([^\[\]]+)\]\]")
_EXPLICIT_REL_RE = re.compile(
    r"^\s*(?:[-*>]\s*)?"
    r"([`\[\]\w][`\[\]\w\s./:-]{0,80}?)\s+"
    r"(DEPENDS_ON|CONTRADICTS|REFERENCES|DECIDED_BY|PART_OF|SUPERSEDES)\s+"
    r"([`\[\]\w][`\[\]\w\s./:-]{0,80}?)"
    r"(?:\s*[.,;]|$)",
    re.MULTILINE,
)


class ExtractionError(RuntimeError):
    """Raised when LLM output fails JSON parsing or Pydantic validation after retries."""


class ExtractedEntity(BaseModel):
    """Entity extracted from a document block."""

    name: str = Field(min_length=1)
    entity_type: EntityType
    summary: str | None = None


class ExtractedEdge(BaseModel):
    """Bi-temporal directed relation extracted from a document block."""

    src: str = Field(min_length=1)
    dst: str = Field(min_length=1)
    relation_type: RelationType
    valid_from: str | None = None
    valid_to: str | None = None
    authority_weight: float = Field(default=1.0, ge=0.0, le=10.0)


class ExtractionPayload(BaseModel):
    """Validated JSON payload returned by an extraction pass."""

    entities: list[ExtractedEntity] = Field(default_factory=list)
    edges: list[ExtractedEdge] = Field(default_factory=list)


def _utc_now_iso() -> str:
    """Return the current UTC timestamp as an ISO 8601 string."""
    return datetime.now(UTC).isoformat()


def _strip_code_fences(raw: str) -> str:
    """Strip optional markdown code fences surrounding a JSON payload."""
    stripped = raw.strip()
    match = _CODE_FENCE_RE.search(stripped)
    if match is not None:
        return match.group(1).strip()
    return stripped


def _clean_heuristic_name(raw: str) -> str:
    """Clean markdown wrappers such as wikilinks and backticks from an entity mention."""
    cleaned = raw.strip().strip("`").strip()
    if cleaned.startswith("[[") and cleaned.endswith("]]"):
        cleaned = cleaned[2:-2]
    cleaned = cleaned.split("|", 1)[0].split("#", 1)[0]
    cleaned = re.sub(r"\s+", " ", cleaned.strip().rstrip(".,;"))
    return cleaned


class BiTemporalExtractor:
    """Extracts typed entities and bi-temporal edges via LLM or deterministic heuristics."""

    def __init__(
        self,
        config: EngineConfig,
        *,
        llm_caller: LLMCaller | None = None,
        max_retries: int = 2,
    ) -> None:
        if max_retries < 0:
            raise ValueError(f"max_retries must be non-negative, got {max_retries}")
        self._config = config
        self._llm_caller = llm_caller
        self._max_retries = max_retries

    @property
    def has_custom_caller(self) -> bool:
        """Return ``True`` if an explicit LLM caller callback was provided."""
        return self._llm_caller is not None

    @property
    def is_offline_only(self) -> bool:
        """Return ``True`` if the engine configuration enforces offline-only mode."""
        return self._config.daemon.offline_only

    def _build_prompt(
        self,
        content: str,
        *,
        heading_path: str = "",
        doc_timestamp: str | None = None,
        error_feedback: str | None = None,
    ) -> str:
        lines = [
            "Extract knowledge-graph entities and directed bi-temporal relations from the text.",
            "Return ONLY valid JSON matching this exact schema (no prose, no extra keys):",
            "{",
            '  "entities": [',
            '    {"name": "<string>", '
            '"entity_type": "Concept|Person|Project|Decision|Tool|Document", '
            '"summary": "<string|null>"}',
            "  ],",
            '  "edges": [',
            '    {"src": "<entity name>", "dst": "<entity name>", '
            '"relation_type": "DEPENDS_ON|CONTRADICTS|REFERENCES|DECIDED_BY|PART_OF|SUPERSEDES", '
            '"valid_from": "<ISO8601|null>", "valid_to": "<ISO8601|null>", '
            '"authority_weight": 1.0}',
            "  ]",
            "}",
            "Rules:",
            "- Preserve exact version numbers and qualifiers in entity names "
            "(e.g. 'API v1', 'Postgres 15').",
            "- Only use the listed entity_type and relation_type values.",
            "- Set authority_weight between 0.0 and 10.0.",
        ]
        if heading_path:
            lines.append(f"Heading path: {heading_path}")
        if doc_timestamp:
            lines.append(f"Document timestamp: {doc_timestamp}")
        if error_feedback:
            lines.append(
                f"Previous output was invalid ({error_feedback}). "
                "Fix it and return valid JSON only."
            )
        lines.append("")
        lines.append("Text:")
        lines.append(content)
        return "\n".join(lines)

    async def _call_local_llm(self, prompt: str) -> str:
        base_url = self._config.routing.local_base_url.rstrip("/")
        url = f"{base_url}/chat/completions"
        request_body = {
            "model": self._config.routing.local_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a strict JSON knowledge-graph extraction engine. "
                        "Output valid JSON only."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(url, json=request_body)
            response.raise_for_status()
            data = response.json()
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ExtractionError("Local LLM response contained no choices")
        message = choices[0].get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise ExtractionError("Local LLM response message content was not a string")
        return content

    async def extract_from_block(
        self,
        content: str,
        *,
        heading_path: str = "",
        doc_timestamp: str | None = None,
    ) -> ExtractionPayload:
        """Extract and validate entities and edges using the configured LLM caller."""
        caller = self._llm_caller if self._llm_caller is not None else self._call_local_llm
        total_attempts = self._max_retries + 1
        last_error: str | None = None

        for _attempt in range(total_attempts):
            prompt = self._build_prompt(
                content,
                heading_path=heading_path,
                doc_timestamp=doc_timestamp,
                error_feedback=last_error,
            )
            raw_output = await caller(prompt)
            cleaned = _strip_code_fences(raw_output)
            try:
                return ExtractionPayload.model_validate_json(cleaned)
            except ValidationError as exc:
                last_error = str(exc)

        raise ExtractionError(
            f"Extraction failed validation after {total_attempts} attempts: {last_error}"
        )

    def extract_heuristic(
        self,
        content: str,
        *,
        heading_path: str = "",
        doc_title: str = "",
        doc_timestamp: str | None = None,
    ) -> ExtractionPayload:
        """Deterministically extract wikilinks and explicit relation annotations."""
        entities_by_key: dict[str, ExtractedEntity] = {}
        edges_by_key: dict[tuple[str, str, RelationType], ExtractedEdge] = {}

        def _add_entity(name: str, entity_type: EntityType) -> str:
            cleaned = _clean_heuristic_name(name)
            if not cleaned:
                return ""
            key = normalize_entity_name(cleaned)
            if key not in entities_by_key:
                entities_by_key[key] = ExtractedEntity(name=cleaned, entity_type=entity_type)
            return entities_by_key[key].name

        def _add_edge(src: str, dst: str, relation_type: RelationType) -> None:
            edge_key = (normalize_entity_name(src), normalize_entity_name(dst), relation_type)
            if edge_key not in edges_by_key:
                edges_by_key[edge_key] = ExtractedEdge(
                    src=src,
                    dst=dst,
                    relation_type=relation_type,
                    valid_from=doc_timestamp,
                )

        source_name = doc_title.strip()
        if not source_name and heading_path:
            segments = [seg.strip() for seg in heading_path.split(">") if seg.strip()]
            if segments:
                source_name = segments[-1]

        for match in _WIKILINK_RE.finditer(content):
            target = _add_entity(match.group(1), "Document")
            if not target or not source_name:
                continue
            src = _add_entity(source_name, "Document")
            if src and normalize_entity_name(src) != normalize_entity_name(target):
                _add_edge(src, target, "REFERENCES")

        for match in _EXPLICIT_REL_RE.finditer(content):
            raw_src = match.group(1)
            rel_type = match.group(2)
            raw_dst = match.group(3)
            if rel_type not in (
                "DEPENDS_ON",
                "CONTRADICTS",
                "REFERENCES",
                "DECIDED_BY",
                "PART_OF",
                "SUPERSEDES",
            ):
                continue
            typed_rel = cast(RelationType, rel_type)
            dst_type: EntityType = "Person" if typed_rel == "DECIDED_BY" else "Concept"
            src = _add_entity(raw_src, "Concept")
            dst = _add_entity(raw_dst, dst_type)
            if src and dst:
                _add_edge(src, dst, typed_rel)

        return ExtractionPayload(
            entities=list(entities_by_key.values()),
            edges=list(edges_by_key.values()),
        )


class AsyncExtractionWorker:
    """Background queue worker that extracts, canonicalizes, and persists graph edges."""

    def __init__(
        self,
        queue: asyncio.Queue[str],
        db: DatabaseManager,
        canonicalizer: VersionSafeCanonicalizer,
        extractor: BiTemporalExtractor,
        *,
        query_active_event: asyncio.Event | None = None,
        on_graph_updated: Callable[[], Awaitable[None]] | None = None,
        use_heuristic_when_offline: bool = False,
    ) -> None:
        self._queue = queue
        self._db = db
        self._canonicalizer = canonicalizer
        self._extractor = extractor
        self._query_active_event = query_active_event
        self._on_graph_updated = on_graph_updated
        self._use_heuristic_when_offline = use_heuristic_when_offline
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    async def process_block(self, block_id: str) -> int:
        """Extract and persist entities and bi-temporal edges for a single block."""
        row = await self._db.fetch_one(
            "SELECT b.block_id, b.content, b.heading_path, "
            "d.path AS doc_path, d.title AS doc_title, d.doc_timestamp "
            "FROM blocks b "
            "JOIN documents d ON d.doc_id = b.doc_id "
            "WHERE b.block_id = ?",
            (block_id,),
        )
        if row is None:
            return 0

        content = str(row["content"])
        heading_path = str(row["heading_path"] or "")
        doc_path = str(row["doc_path"])
        doc_title = str(row["doc_title"] or "")
        doc_timestamp = str(row["doc_timestamp"]) if row.get("doc_timestamp") is not None else None

        use_heuristic = self._use_heuristic_when_offline and (
            not self._extractor.has_custom_caller or self._extractor.is_offline_only
        )
        try:
            if use_heuristic:
                payload = self._extractor.extract_heuristic(
                    content,
                    heading_path=heading_path,
                    doc_title=doc_title,
                    doc_timestamp=doc_timestamp,
                )
            else:
                payload = await self._extractor.extract_from_block(
                    content,
                    heading_path=heading_path,
                    doc_timestamp=doc_timestamp,
                )
        except (ExtractionError, httpx.HTTPError) as exc:
            await self._db.log_ingestion_error(doc_path, "extract", str(exc))
            return 0

        resolved: dict[str, CanonicalEntity] = {}
        for entity in payload.entities:
            canonical = await self._canonicalizer.resolve_or_create(
                entity.name,
                entity.entity_type,
                summary=entity.summary,
            )
            resolved[normalize_entity_name(entity.name)] = canonical

        for edge in payload.edges:
            src_key = normalize_entity_name(edge.src)
            if src_key not in resolved:
                resolved[src_key] = await self._canonicalizer.resolve_or_create(
                    edge.src, "Concept"
                )
            dst_key = normalize_entity_name(edge.dst)
            if dst_key not in resolved:
                dst_type: EntityType = "Person" if edge.relation_type == "DECIDED_BY" else "Concept"
                resolved[dst_key] = await self._canonicalizer.resolve_or_create(edge.dst, dst_type)

        if not payload.edges:
            return 0

        ingested_at = _utc_now_iso()

        def _persist_edges(conn: sqlite3.Connection, _vs: VectorStore) -> int:
            written = 0
            for edge in payload.edges:
                src_entity = resolved[normalize_entity_name(edge.src)]
                dst_entity = resolved[normalize_entity_name(edge.dst)]
                edge_id = str(uuid.uuid4())
                valid_from = edge.valid_from or doc_timestamp or ingested_at
                conn.execute(
                    "INSERT INTO edges("
                    "edge_id, src_entity_id, dst_entity_id, relation_type, source_block_id, "
                    "weight, authority_weight, valid_from, valid_to, ingested_at, "
                    "superseded_by_edge_id, created_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        edge_id,
                        src_entity.entity_id,
                        dst_entity.entity_id,
                        edge.relation_type,
                        block_id,
                        1.0,
                        edge.authority_weight,
                        valid_from,
                        edge.valid_to,
                        ingested_at,
                        None,
                        ingested_at,
                    ),
                )
                if edge.relation_type == "SUPERSEDES":
                    conn.execute(
                        "UPDATE edges "
                        "SET valid_to = ?, superseded_by_edge_id = ? "
                        "WHERE (src_entity_id = ? OR dst_entity_id = ?) "
                        "AND edge_id != ? "
                        "AND relation_type != 'SUPERSEDES' "
                        "AND valid_to IS NULL "
                        "AND superseded_by_edge_id IS NULL",
                        (
                            valid_from,
                            edge_id,
                            dst_entity.entity_id,
                            dst_entity.entity_id,
                            edge_id,
                        ),
                    )
                written += 1
            return written

        edges_written = await self._db.run_write(_persist_edges)
        if edges_written >= 1:
            await self._db.bump_graph_epoch()
            if self._on_graph_updated is not None:
                await self._on_graph_updated()
        return edges_written

    async def _wait_for_query_idle(self) -> None:
        if self._query_active_event is None:
            return
        while self._query_active_event.is_set() and not self._stop_event.is_set():
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._stop_event.wait(), timeout=0.05)

    async def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            block_id = await self._queue.get()
            try:
                await self._wait_for_query_idle()
                await self.process_block(block_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Unexpected error during extraction of block %s", block_id)
            finally:
                self._queue.task_done()

    def start(self) -> None:
        """Start the background extraction worker task."""
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop(), name="kestrel-extraction-worker")

    async def stop(self) -> None:
        """Stop the background extraction worker task gracefully."""
        self._stop_event.set()
        if self._task is None:
            return
        task = self._task
        self._task = None
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
