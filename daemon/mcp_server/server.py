"""Dual-transport MCP server (`stdio` + Streamable HTTP) for Kestrel (`kestrel-ke`)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, Field

from daemon.config import EngineConfig, PrivacyLevel, load_config
from daemon.ingestion.delta import DeltaIngestionEngine
from daemon.ingestion.sandbox import PathSandbox
from daemon.retrieval.embedder import BaseEmbedder, LocalEmbedder
from daemon.retrieval.graph import KnowledgeGraph
from daemon.retrieval.hybrid import HybridRetriever
from daemon.retrieval.pipeline import HybridRetrievalPipeline
from daemon.retrieval.reranker import LocalReranker
from daemon.storage.db import DatabaseManager
from daemon.storage.vector_store import VectorStore

SERVER_NAME = "kestrel-ke"
SERVER_TITLE = "Kestrel Local Knowledge Engine"
SERVER_VERSION = "0.1.0"


def _utcnow_iso() -> str:
    """Return the current UTC timestamp as an ISO 8601 string."""
    return datetime.now(UTC).isoformat()


def _read_bytes_sync(path: Path) -> bytes:
    return path.read_bytes()


def _read_text_sync(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


@dataclass
class KestrelMCPRuntime:
    """Runtime dependencies shared across Kestrel MCP tools and resources."""

    config: EngineConfig
    db: DatabaseManager
    sandbox: PathSandbox
    embedder: BaseEmbedder
    ingestion_engine: DeltaIngestionEngine
    graph: KnowledgeGraph
    pipeline: HybridRetrievalPipeline

    async def close(self) -> None:
        """Close the underlying database manager cleanly."""
        await self.db.close()


async def build_standalone_runtime(
    config: EngineConfig | None = None,
    *,
    force_numpy_fallback: bool = False,
) -> KestrelMCPRuntime:
    """Initialize a standalone Kestrel runtime for ``stdio`` MCP execution."""
    cfg = config or load_config()
    db = DatabaseManager(
        cfg.daemon.resolved_db_path,
        embedding_model=cfg.retrieval.embedding_model,
        embedding_dim=cfg.retrieval.embedding_dim,
        force_numpy_fallback=force_numpy_fallback,
    )
    await db.initialize()
    try:
        sandbox = PathSandbox(
            cfg.ingestion.resolved_watched_dirs,
            private_dirs=cfg.ingestion.resolved_private_dirs,
            confidential_dirs=cfg.ingestion.resolved_confidential_dirs,
        )
        embedder = LocalEmbedder(
            model_name=cfg.retrieval.embedding_model,
            embedding_dim=cfg.retrieval.embedding_dim,
            allow_fallback=True,
            prefer_fallback=cfg.daemon.offline_only,
        )
        ingestion_engine = DeltaIngestionEngine(
            db=db,
            sandbox=sandbox,
            embedder=embedder,
            config=cfg,
        )
        graph = KnowledgeGraph()
        await graph.load_from_db(db)
        hybrid_retriever = HybridRetriever(
            db=db,
            embedder=embedder,
            rrf_k=cfg.retrieval.rrf_k,
        )
        reranker = LocalReranker(
            model_name=cfg.retrieval.reranker_model,
            allow_fallback=True,
            prefer_fallback=cfg.daemon.offline_only,
        )
        pipeline = HybridRetrievalPipeline(
            db=db,
            embedder=embedder,
            hybrid_retriever=hybrid_retriever,
            reranker=reranker,
            graph=graph,
            config=cfg,
        )
    except Exception:
        await db.close()
        raise

    return KestrelMCPRuntime(
        config=cfg,
        db=db,
        sandbox=sandbox,
        embedder=embedder,
        ingestion_engine=ingestion_engine,
        graph=graph,
        pipeline=pipeline,
    )


class SearchKnowledgeOutput(BaseModel):
    """Validated output schema for the ``search_knowledge`` MCP tool."""

    query: str
    mode: str
    chunks: list[dict[str, Any]]
    graph_entities: list[dict[str, Any]]
    graph_edges: list[dict[str, Any]]
    rrf_entropy: float
    rerank_margin: float
    graph_hops_used: int
    contains_local_only: bool
    contains_confidential: bool
    elapsed_ms: float


class TraverseEntityOutput(BaseModel):
    """Validated output schema for the ``traverse_entity`` MCP tool."""

    root_entity: dict[str, Any] | None
    entities: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    provenance_block_ids: list[str]
    hops_used: int


class SourceBlockItem(BaseModel):
    """A single source block returned by ``get_source_block``."""

    block_id: str
    heading_path: str
    content: str
    block_hash: str
    char_start: int | None
    char_end: int | None


class SourceBlockOutput(BaseModel):
    """Validated output schema for the ``get_source_block`` MCP tool."""

    file_path: str
    blocks: list[SourceBlockItem]
    privacy_level: str


class IngestContentOutput(BaseModel):
    """Validated output schema for the ``ingest_content`` MCP tool."""

    doc_id: str | None
    path: str
    status: str
    blocks_total: int
    blocks_embedded: int
    blocks_unchanged: int
    blocks_deleted: int
    corpus_epoch: int
    elapsed_ms: float
    error: str | None = None


class ProposeNoteEditOutput(BaseModel):
    """Validated output schema for the ``propose_note_edit`` MCP tool."""

    diff_id: str
    file_path: str
    base_file_hash: str
    agent_type: str
    confidence: float
    rationale: str
    status: str
    created_at: str


class AnalyzeImpactOutput(BaseModel):
    """Validated output schema for the ``analyze_impact`` MCP tool."""

    root_query: str
    root_entity_ids: list[str]
    root_names: list[str]
    impacted_nodes: list[dict[str, Any]]
    impacted_files: list[str]
    chains: list[list[str]] = Field(default_factory=list)
    elapsed_ms: float
    llm_calls: int = 0


def create_mcp_server(runtime: KestrelMCPRuntime) -> MCPServer:
    """Create and configure the Kestrel ``MCPServer`` with all tools and resources."""
    server = MCPServer(
        name=SERVER_NAME,
        title=SERVER_TITLE,
        version=SERVER_VERSION,
    )

    @server.tool()
    async def search_knowledge(
        query: str,
        mode: Literal["hybrid", "graph", "lexical", "global"] = "hybrid",
        top_k: int = 6,
        filters: dict[str, Any] | None = None,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        """Run hybrid, graph, lexical, or global community search over the knowledge base."""
        result = await runtime.pipeline.search(
            query,
            mode=mode,
            top_k=top_k,
            filters=filters,
            as_of=as_of,
        )
        output = SearchKnowledgeOutput(
            query=result.query,
            mode=result.mode,
            chunks=[asdict(chunk) for chunk in result.chunks],
            graph_entities=[asdict(entity) for entity in result.graph_entities],
            graph_edges=[asdict(edge) for edge in result.graph_edges],
            rrf_entropy=result.rrf_entropy,
            rerank_margin=result.rerank_margin,
            graph_hops_used=result.graph_hops_used,
            contains_local_only=result.contains_local_only,
            contains_confidential=result.contains_confidential,
            elapsed_ms=result.elapsed_ms,
        )
        return output.model_dump()

    @server.tool()
    def traverse_entity(
        entity_name: str,
        hops: int = 2,
        relation_types: list[str] | None = None,
        active_only: bool = True,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        """Traverse the bi-temporal knowledge graph around an entity."""
        result = runtime.graph.traverse_entity(
            entity_name,
            hops=hops,
            relation_types=relation_types,
            active_only=active_only,
            as_of=as_of,
        )
        output = TraverseEntityOutput(
            root_entity=asdict(result.root_entity) if result.root_entity is not None else None,
            entities=[asdict(entity) for entity in result.entities],
            edges=[asdict(edge) for edge in result.edges],
            provenance_block_ids=result.provenance_block_ids,
            hops_used=result.hops_used,
        )
        return output.model_dump()

    @server.tool()
    async def get_source_block(
        file_path: str,
        heading_path: str | None = None,
    ) -> dict[str, Any]:
        """Return indexed blocks (or raw content if unindexed) for a sandboxed file."""
        resolved = runtime.sandbox.validate_path(file_path, must_exist=True)
        resolved_str = str(resolved)

        doc_row = await runtime.db.fetch_one(
            "SELECT doc_id, privacy_level FROM documents WHERE path = ?",
            (resolved_str,),
        )
        if doc_row is not None:
            rows = await runtime.db.fetch_all(
                "SELECT b.block_id, b.heading_path, b.content, b.block_hash, "
                "b.char_start, b.char_end, d.privacy_level "
                "FROM blocks b JOIN documents d ON d.doc_id = b.doc_id "
                "WHERE d.path = ? ORDER BY b.block_index ASC",
                (resolved_str,),
            )
            if heading_path is not None:
                exact_matches = [r for r in rows if str(r["heading_path"]) == heading_path]
                if exact_matches:
                    rows = exact_matches
                else:
                    needle = heading_path.lower()
                    rows = [r for r in rows if needle in str(r["heading_path"]).lower()]
            blocks = [
                SourceBlockItem(
                    block_id=str(row["block_id"]),
                    heading_path=str(row["heading_path"]),
                    content=str(row["content"]),
                    block_hash=str(row["block_hash"]),
                    char_start=int(row["char_start"]) if row["char_start"] is not None else None,
                    char_end=int(row["char_end"]) if row["char_end"] is not None else None,
                )
                for row in rows
            ]
            privacy_level = str(doc_row["privacy_level"])
        else:
            raw_text = await asyncio.to_thread(_read_text_sync, resolved)
            block_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
            blocks = [
                SourceBlockItem(
                    block_id=f"raw:{block_hash[:12]}",
                    heading_path=resolved.name,
                    content=raw_text,
                    block_hash=block_hash,
                    char_start=0,
                    char_end=len(raw_text),
                )
            ]
            privacy_level = runtime.sandbox.classify_privacy(resolved)

        output = SourceBlockOutput(
            file_path=resolved_str,
            blocks=blocks,
            privacy_level=privacy_level,
        )
        return output.model_dump()

    @server.tool()
    async def ingest_content(
        title: str,
        content: str,
        source_url: str | None = None,
        tags: list[str] | None = None,
        privacy_level: PrivacyLevel = "standard",
    ) -> dict[str, Any]:
        """Delta-ingest a virtual web clip into the local knowledge index."""
        result = await runtime.ingestion_engine.ingest_web_clip(
            title=title,
            content=content,
            source_url=source_url,
            tags=tags or [],
            privacy_level=privacy_level,
        )
        output = IngestContentOutput(**asdict(result))
        return output.model_dump()

    @server.tool()
    async def propose_note_edit(
        file_path: str,
        unified_diff: str,
        rationale: str,
        confidence: float = 0.9,
    ) -> dict[str, Any]:
        """Stage a proposed unified diff for a sandboxed note without modifying disk."""
        resolved = runtime.sandbox.validate_path(file_path, must_exist=True)
        resolved_str = str(resolved)
        raw_bytes = await asyncio.to_thread(_read_bytes_sync, resolved)
        base_file_hash = hashlib.sha256(raw_bytes).hexdigest()

        diff_id = str(uuid.uuid4())
        created_at = _utcnow_iso()
        agent_type = "mcp_client"
        status = "PENDING"

        def _insert_diff(conn: sqlite3.Connection, _vs: VectorStore) -> None:
            conn.execute(
                "INSERT INTO staged_diffs("
                "diff_id, file_path, base_file_hash, unified_diff, agent_type, "
                "conflict_class, confidence, rationale, status, created_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    diff_id,
                    resolved_str,
                    base_file_hash,
                    unified_diff,
                    agent_type,
                    None,
                    confidence,
                    rationale,
                    status,
                    created_at,
                ),
            )

        await runtime.db.run_write(_insert_diff)
        output = ProposeNoteEditOutput(
            diff_id=diff_id,
            file_path=resolved_str,
            base_file_hash=base_file_hash,
            agent_type=agent_type,
            confidence=confidence,
            rationale=rationale,
            status=status,
            created_at=created_at,
        )
        return output.model_dump()

    @server.tool()
    def analyze_impact(
        entity_or_block_id: str,
        max_hops: int = 3,
        active_only: bool = True,
    ) -> dict[str, Any]:
        """Deterministically trace dependents via incoming DEPENDS_ON edges (0 LLM calls)."""
        result = runtime.graph.analyze_impact(
            entity_or_block_id,
            max_hops=max_hops,
            active_only=active_only,
        )
        output = AnalyzeImpactOutput(
            root_query=result.root_query,
            root_entity_ids=result.root_entity_ids,
            root_names=result.root_names,
            impacted_nodes=[asdict(node) for node in result.impacted_nodes],
            impacted_files=result.impacted_files,
            chains=result.chains,
            elapsed_ms=result.elapsed_ms,
            llm_calls=result.llm_calls,
        )
        return output.model_dump()

    @server.resource("knowledge://graph/summary", mime_type="application/json")
    async def graph_summary_resource() -> str:
        """Return live corpus/graph epochs, counts, summary stats, and active conflicts."""
        corpus_epoch = await runtime.db.get_corpus_epoch()
        graph_epoch = await runtime.db.get_graph_epoch()
        counts = await runtime.db.get_counts()
        conflict_diff_row = await runtime.db.fetch_one(
            "SELECT COUNT(*) AS cnt FROM staged_diffs "
            "WHERE status = 'PENDING' AND conflict_class = 'CONFLICT'"
        )
        contradicts_edge_row = await runtime.db.fetch_one(
            "SELECT COUNT(*) AS cnt FROM edges "
            "WHERE UPPER(relation_type) = 'CONTRADICTS' "
            "AND valid_to IS NULL AND superseded_by_edge_id IS NULL"
        )
        pending_conflict_diffs = int(conflict_diff_row["cnt"]) if conflict_diff_row else 0
        active_contradicts_edges = int(contradicts_edge_row["cnt"]) if contradicts_edge_row else 0

        payload = {
            "corpus_epoch": corpus_epoch,
            "graph_epoch": graph_epoch,
            "counts": counts,
            "graph_summary": runtime.graph.summary(),
            "active_conflicts": {
                "pending_conflict_diffs": pending_conflict_diffs,
                "active_contradicts_edges": active_contradicts_edges,
                "total": pending_conflict_diffs + active_contradicts_edges,
            },
        }
        return json.dumps(payload, indent=2)

    @server.resource("knowledge://diffs/pending", mime_type="application/json")
    async def pending_diffs_resource() -> str:
        """Return all pending staged diffs ordered newest first."""
        diffs = await runtime.db.fetch_all(
            "SELECT diff_id, file_path, base_file_hash, unified_diff, agent_type, "
            "conflict_class, confidence, rationale, status, created_at, resolved_at "
            "FROM staged_diffs WHERE status = 'PENDING' ORDER BY created_at DESC"
        )
        payload = {
            "pending_count": len(diffs),
            "diffs": diffs,
        }
        return json.dumps(payload, indent=2)

    return server


def create_streamable_http_subapp(server: MCPServer) -> Any:
    """Return a stateless JSON Streamable HTTP Starlette sub-app mounted at ``/``."""
    return server.streamable_http_app(
        streamable_http_path="/",
        json_response=True,
        stateless_http=True,
    )


async def run_stdio_server(config: EngineConfig | None = None) -> None:
    """Build a standalone runtime and serve the Kestrel MCP server over ``stdio``."""
    runtime = await build_standalone_runtime(config)
    try:
        server = create_mcp_server(runtime)
        await server.run_stdio_async()
    finally:
        await runtime.close()
