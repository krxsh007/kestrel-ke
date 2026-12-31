"""FastAPI daemon skeleton for the Kestrel local knowledge engine."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Any, Literal

import httpx
from fastapi import (
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from pydantic import BaseModel, Field
from starlette.routing import Route
from starlette.types import Receive, Scope, Send

from daemon.agents.diff_applier import DiffApplyError, SandboxedDiffApplier
from daemon.agents.scheduler import IdleGardenerScheduler
from daemon.agents.workflows import GardenerWorkflows
from daemon.api.auth import extract_bearer_token, load_or_create_token, verify_token
from daemon.api.events import EventBus
from daemon.config import EngineConfig, PrivacyLevel, load_config
from daemon.ingestion.delta import DeltaIngestionEngine
from daemon.ingestion.sandbox import PathSandbox, SecurityError
from daemon.ingestion.watcher import DebouncedVaultWatcher
from daemon.mcp_server.server import KestrelMCPRuntime, create_mcp_server
from daemon.retrieval.canonicalizer import VersionSafeCanonicalizer
from daemon.retrieval.embedder import BaseEmbedder, LocalEmbedder
from daemon.retrieval.extractor import AsyncExtractionWorker, BiTemporalExtractor
from daemon.retrieval.graph import KnowledgeGraph
from daemon.retrieval.hybrid import HybridRetriever
from daemon.retrieval.pipeline import HybridRetrievalPipeline
from daemon.retrieval.reranker import LocalReranker
from daemon.routing.cache import EpochSafeSemanticCache
from daemon.routing.conformal import ConformalCalibrator
from daemon.routing.router import HybridCascadeRouter
from daemon.routing.verifier import ClaimVerifier
from daemon.storage.db import DatabaseManager
from daemon.telemetry.tracing import KestrelTracer, configure_tracer


class HealthResponse(BaseModel):
    """Response schema for the unauthenticated ``GET /health`` endpoint."""

    status: str = "ok"
    service: str = "kestrel-ke"
    db_status: str = "ok"
    vector_backend: str
    corpus_epoch: int
    graph_epoch: int
    counts: dict[str, int]
    recent_ingestion_errors: list[dict[str, Any]]
    local_llm_reachable: bool


class StatsResponse(BaseModel):
    """Response schema for the authenticated ``GET /stats`` endpoint."""

    corpus_epoch: int
    graph_epoch: int
    counts: dict[str, int]
    route_counts: dict[str, int]
    total_runs: int
    cache_hits: int
    cache_hit_rate: float
    total_est_cost_usd: float
    daily_spend_usd: float = 0.0
    monthly_spend_usd: float = 0.0
    p95_latency_ms: float = 0.0


class IngestRequest(BaseModel):
    """Request payload for ``POST /ingest`` (file path or web clip)."""

    file_path: str | None = None
    title: str | None = None
    content: str | None = None
    source_url: str | None = None
    tags: list[str] = Field(default_factory=list)
    privacy_level: PrivacyLevel = "standard"
    force_reembed: bool = False


class IngestResponse(BaseModel):
    """Response payload for ``POST /ingest``."""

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


class ReindexRequest(BaseModel):
    """Request payload for ``POST /reindex``."""

    full: bool = False


class ReindexResponse(BaseModel):
    """Response payload for ``POST /reindex``."""

    processed: int
    indexed: int
    unchanged: int
    errors: int
    corpus_epoch: int


class QueryRequest(BaseModel):
    """Request payload for ``POST /query``."""

    query: str = Field(min_length=1)
    mode: Literal["hybrid", "graph", "lexical", "global"] = "hybrid"
    top_k: int | None = Field(default=None, ge=1, le=50)
    synthesize: bool = False
    max_hops: int | None = Field(default=None, ge=0, le=5)
    filters: dict[str, Any] | None = None
    as_of: str | None = None
    session_id: str | None = None


class QueryResponse(BaseModel):
    """Response payload for ``POST /query``."""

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
    answer: str | None = None
    route_target: str | None = None
    privacy_mode: str | None = None
    cache_hit: bool = False
    fallback_reason: str | None = None


class EntityTraversalResponse(BaseModel):
    """Response payload for ``GET /graph/entity/{name}``."""

    root_entity: dict[str, Any] | None
    entities: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    provenance_block_ids: list[str]
    hops_used: int


class ImpactResponse(BaseModel):
    """Response payload for ``GET /graph/impact/{entity}``."""

    root_query: str
    root_entity_ids: list[str]
    root_names: list[str]
    impacted_nodes: list[dict[str, Any]]
    impacted_files: list[str]
    chains: list[list[str]]
    elapsed_ms: float
    llm_calls: int = 0


class DiffListResponse(BaseModel):
    """Response payload for ``GET /diffs``."""

    diffs: list[dict[str, Any]]


class DiffApplyResponse(BaseModel):
    """Response payload for ``POST /diffs/{diff_id}/apply``."""

    diff_id: str
    file_path: str
    status: str
    backup_path: str | None = None
    new_file_hash: str | None = None
    message: str


def _row_to_dict(row: Any) -> dict[str, Any]:
    """Normalize a DB row (dict, sqlite3.Row, or mapping) to a plain dict."""
    if isinstance(row, dict):
        return row
    mapping = getattr(row, "_mapping", None)
    if mapping is not None:
        return dict(mapping)
    keys = getattr(row, "keys", None)
    if callable(keys):
        return {key: row[key] for key in keys()}
    return dict(row)


def _rows_to_dicts(rows: Iterable[Any]) -> list[dict[str, Any]]:
    return [_row_to_dict(row) for row in rows]


async def require_bearer_auth(
    request: Request,
    authorization: str | None = Header(default=None),
) -> str:
    """FastAPI dependency enforcing ``Authorization: Bearer <token>``."""
    token = extract_bearer_token(authorization)
    expected_token: str = request.app.state.api_token
    if not verify_token(expected_token, token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing bearer token",
        )
    assert token is not None
    return token


async def _check_local_llm(cfg: EngineConfig) -> bool:
    """Return True only when online routing is enabled and the local LLM responds."""
    if cfg.daemon.offline_only:
        return False
    url = f"{cfg.routing.local_base_url.rstrip('/')}/models"
    try:
        async with httpx.AsyncClient(timeout=0.15) as client:
            response = await client.get(url)
        return response.is_success
    except Exception:
        return False


def create_app(
    config: EngineConfig | None = None,
    *,
    force_numpy_fallback: bool = False,
    start_watcher: bool = False,
    start_extraction_worker: bool = False,
    start_gardener: bool = False,
    embedder: BaseEmbedder | None = None,
) -> FastAPI:
    """Create and configure the Kestrel FastAPI application."""
    cfg = config or load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        db = DatabaseManager(
            cfg.daemon.resolved_db_path,
            embedding_model=cfg.retrieval.embedding_model,
            embedding_dim=cfg.retrieval.embedding_dim,
            force_numpy_fallback=force_numpy_fallback,
        )
        await db.initialize()
        watcher: DebouncedVaultWatcher | None = None
        extraction_worker: AsyncExtractionWorker | None = None
        gardener_scheduler: IdleGardenerScheduler | None = None
        try:
            sandbox = PathSandbox(
                cfg.ingestion.resolved_watched_dirs,
                private_dirs=cfg.ingestion.resolved_private_dirs,
                confidential_dirs=cfg.ingestion.resolved_confidential_dirs,
            )
            active_embedder: BaseEmbedder = embedder or LocalEmbedder(
                model_name=cfg.retrieval.embedding_model,
                embedding_dim=cfg.retrieval.embedding_dim,
                allow_fallback=True,
                prefer_fallback=cfg.daemon.offline_only,
            )
            extraction_queue: asyncio.Queue[str] = asyncio.Queue()
            query_active_event = asyncio.Event()
            graph = KnowledgeGraph()
            await graph.load_from_db(db)
            ingestion_engine = DeltaIngestionEngine(
                db=db,
                sandbox=sandbox,
                embedder=active_embedder,
                config=cfg,
                extraction_queue=extraction_queue,
                graph=graph,
            )
            hybrid_retriever = HybridRetriever(
                db=db,
                embedder=active_embedder,
                rrf_k=cfg.retrieval.rrf_k,
            )
            reranker = LocalReranker(
                model_name=cfg.retrieval.reranker_model,
                allow_fallback=True,
                prefer_fallback=cfg.daemon.offline_only,
            )
            retrieval_pipeline = HybridRetrievalPipeline(
                db=db,
                embedder=active_embedder,
                hybrid_retriever=hybrid_retriever,
                reranker=reranker,
                graph=graph,
                config=cfg,
                query_active_event=query_active_event,
            )
            canonicalizer = VersionSafeCanonicalizer(db, active_embedder)
            extractor = BiTemporalExtractor(cfg)

            async def _reload_graph() -> None:
                await graph.load_from_db(db)

            extraction_worker = AsyncExtractionWorker(
                queue=extraction_queue,
                db=db,
                canonicalizer=canonicalizer,
                extractor=extractor,
                query_active_event=query_active_event,
                on_graph_updated=_reload_graph,
                use_heuristic_when_offline=cfg.daemon.offline_only,
            )
            if start_extraction_worker and cfg.ingestion.async_graph_extraction:
                extraction_worker.start()

            api_token = load_or_create_token(cfg.daemon.resolved_token_path)
            tracer = configure_tracer(cfg.observability)
            event_bus = EventBus()
            semantic_cache = EpochSafeSemanticCache(
                db=db,
                embedder=active_embedder,
                sim_threshold=cfg.routing.semantic_cache_threshold,
                invalidation_sim=cfg.routing.semantic_cache_invalidation_sim,
            )
            conformal_calibrator = ConformalCalibrator(db=db)
            claim_verifier = ClaimVerifier()
            cascade_router = HybridCascadeRouter(
                config=cfg,
                db=db,
                embedder=active_embedder,
                cache=semantic_cache,
                event_bus=event_bus,
                claim_verifier=claim_verifier,
                conformal_calibrator=conformal_calibrator,
            )
            diff_applier = SandboxedDiffApplier(
                db=db,
                sandbox=sandbox,
                backup_dir=cfg.daemon.resolved_db_path.parent / "backups",
                event_bus=event_bus,
                on_file_applied=ingestion_engine.ingest_file,
            )
            gardener_workflows = GardenerWorkflows(
                db=db,
                graph=graph,
                diff_applier=diff_applier,
                config=cfg,
                event_bus=event_bus,
            )
            mcp_runtime = KestrelMCPRuntime(
                config=cfg,
                db=db,
                sandbox=sandbox,
                embedder=active_embedder,
                ingestion_engine=ingestion_engine,
                graph=graph,
                pipeline=retrieval_pipeline,
            )
            mcp_server = create_mcp_server(mcp_runtime)
            mcp_http_app = mcp_server.streamable_http_app(
                streamable_http_path="/mcp",
                json_response=True,
                stateless_http=True,
            )
            app.state.config = cfg
            app.state.db = db
            app.state.sandbox = sandbox
            app.state.embedder = active_embedder
            app.state.extraction_queue = extraction_queue
            app.state.query_active_event = query_active_event
            app.state.ingestion_engine = ingestion_engine
            app.state.graph = graph
            app.state.hybrid_retriever = hybrid_retriever
            app.state.reranker = reranker
            app.state.retrieval_pipeline = retrieval_pipeline
            app.state.canonicalizer = canonicalizer
            app.state.extractor = extractor
            app.state.extraction_worker = extraction_worker
            app.state.event_bus = event_bus
            app.state.tracer = tracer
            app.state.semantic_cache = semantic_cache
            app.state.cascade_router = cascade_router
            app.state.diff_applier = diff_applier
            app.state.gardener_workflows = gardener_workflows
            app.state.mcp_runtime = mcp_runtime
            app.state.mcp_server = mcp_server
            app.state.mcp_http_app = mcp_http_app
            app.state.api_token = api_token
            if start_watcher and cfg.ingestion.resolved_watched_dirs:
                watcher = DebouncedVaultWatcher(
                    ingestion_engine, cfg, loop=asyncio.get_running_loop()
                )
                watcher.start()
            app.state.watcher = watcher
            if start_gardener and cfg.gardener.enabled:
                last_fn = (
                    (lambda: watcher.last_event_monotonic) if watcher is not None else None
                )
                gardener_scheduler = IdleGardenerScheduler(
                    workflows=gardener_workflows,
                    config=cfg,
                    query_active_event=query_active_event,
                    last_activity_fn=last_fn,
                )
                gardener_scheduler.start()
            app.state.gardener_scheduler = gardener_scheduler
        except Exception:
            if gardener_scheduler is not None:
                await gardener_scheduler.stop()
            if extraction_worker is not None:
                await extraction_worker.stop()
            if watcher is not None:
                await watcher.stop()
            await db.close()
            raise

        try:
            async with mcp_server.session_manager.run():
                yield
        finally:
            if gardener_scheduler is not None:
                await gardener_scheduler.stop()
            if extraction_worker is not None:
                await extraction_worker.stop()
            if watcher is not None:
                await watcher.stop()
            await db.close()

    app = FastAPI(
        title="Kestrel Knowledge Engine",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        db: DatabaseManager = request.app.state.db
        corpus_epoch = await db.get_corpus_epoch()
        graph_epoch = await db.get_graph_epoch()
        counts = await db.get_counts()
        error_rows = await db.fetch_all(
            "SELECT error_id, file_path, stage, error_message, created_at "
            "FROM ingestion_errors ORDER BY created_at DESC LIMIT 5"
        )
        local_llm_reachable = await _check_local_llm(cfg)
        return HealthResponse(
            status="ok",
            service="kestrel-ke",
            db_status="ok",
            vector_backend=str(db.vector_backend),
            corpus_epoch=corpus_epoch,
            graph_epoch=graph_epoch,
            counts=counts,
            recent_ingestion_errors=_rows_to_dicts(error_rows),
            local_llm_reachable=local_llm_reachable,
        )

    @app.get("/stats", response_model=StatsResponse)
    async def stats(
        request: Request,
        _token: str = Depends(require_bearer_auth),
    ) -> StatsResponse:
        db: DatabaseManager = request.app.state.db
        corpus_epoch = await db.get_corpus_epoch()
        graph_epoch = await db.get_graph_epoch()
        counts = await db.get_counts()
        rows = await db.fetch_all(
            "SELECT route_target, cache_hit, est_cost_usd, total_latency_ms FROM telemetry_runs"
        )

        route_counts: dict[str, int] = {}
        total_runs = 0
        cache_hits = 0
        total_est_cost_usd = 0.0
        latencies: list[float] = []
        for row in _rows_to_dicts(rows):
            route_target = str(row.get("route_target", "unknown"))
            route_counts[route_target] = route_counts.get(route_target, 0) + 1
            total_runs += 1
            cache_hits += int(row.get("cache_hit") or 0)
            total_est_cost_usd += float(row.get("est_cost_usd") or 0.0)
            if row.get("total_latency_ms") is not None:
                latencies.append(float(row["total_latency_ms"]))

        p95_latency_ms = 0.0
        if latencies:
            latencies.sort()
            p95_idx = min(len(latencies) - 1, int(0.95 * (len(latencies) - 1)))
            p95_latency_ms = latencies[p95_idx]

        router: HybridCascadeRouter = request.app.state.cascade_router
        daily_spend_usd, monthly_spend_usd = await router.get_spend()
        cache_hit_rate = cache_hits / total_runs if total_runs else 0.0
        return StatsResponse(
            corpus_epoch=corpus_epoch,
            graph_epoch=graph_epoch,
            counts=counts,
            route_counts=route_counts,
            total_runs=total_runs,
            cache_hits=cache_hits,
            cache_hit_rate=cache_hit_rate,
            total_est_cost_usd=total_est_cost_usd,
            daily_spend_usd=daily_spend_usd,
            monthly_spend_usd=monthly_spend_usd,
            p95_latency_ms=p95_latency_ms,
        )

    @app.post("/ingest", response_model=IngestResponse)
    async def ingest(
        payload: IngestRequest,
        request: Request,
        _token: str = Depends(require_bearer_auth),
    ) -> IngestResponse:
        engine: DeltaIngestionEngine = request.app.state.ingestion_engine
        if payload.file_path is not None:
            try:
                result = await engine.ingest_file(
                    payload.file_path,
                    force_reembed=payload.force_reembed,
                )
            except SecurityError as exc:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=str(exc),
                ) from exc
            except FileNotFoundError as exc:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=str(exc),
                ) from exc
            if result.blocks_embedded > 0:
                event_bus: EventBus = request.app.state.event_bus
                await event_bus.publish(
                    "block_indexed",
                    {
                        "path": result.path,
                        "blocks_embedded": result.blocks_embedded,
                        "corpus_epoch": result.corpus_epoch,
                    },
                )
            return IngestResponse(**asdict(result))

        if payload.content is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Either 'file_path' or 'content' must be provided",
            )
        title = payload.title or payload.source_url or "Untitled Clip"
        result = await engine.ingest_web_clip(
            title=title,
            content=payload.content,
            source_url=payload.source_url,
            tags=payload.tags,
            privacy_level=payload.privacy_level,
        )
        return IngestResponse(**asdict(result))

    @app.post("/reindex", response_model=ReindexResponse)
    async def reindex(
        payload: ReindexRequest,
        request: Request,
        _token: str = Depends(require_bearer_auth),
    ) -> ReindexResponse:
        engine: DeltaIngestionEngine = request.app.state.ingestion_engine
        db: DatabaseManager = request.app.state.db
        results = await engine.reindex_all(full=payload.full)
        return ReindexResponse(
            processed=len(results),
            indexed=sum(1 for r in results if r.status == "indexed"),
            unchanged=sum(1 for r in results if r.status == "unchanged"),
            errors=sum(1 for r in results if r.status == "error"),
            corpus_epoch=await db.get_corpus_epoch(),
        )

    @app.post("/query", response_model=QueryResponse)
    async def query_knowledge(
        payload: QueryRequest,
        request: Request,
        _token: str = Depends(require_bearer_auth),
    ) -> QueryResponse:
        pipeline: HybridRetrievalPipeline = request.app.state.retrieval_pipeline
        tracer: KestrelTracer = request.app.state.tracer
        with tracer.span("retrieve.hybrid", kind="RETRIEVER", attributes={"mode": payload.mode}):
            result = await pipeline.search(
                payload.query,
                mode=payload.mode,
                top_k=payload.top_k,
                max_hops=payload.max_hops,
                filters=payload.filters,
                as_of=payload.as_of,
            )
        answer: str | None = None
        route_target: str | None = None
        privacy_mode: str | None = None
        cache_hit = False
        fallback_reason: str | None = None
        if payload.synthesize:
            router: HybridCascadeRouter = request.app.state.cascade_router
            routed = await router.synthesize(
                payload.query,
                result,
                session_id=payload.session_id,
                filters=payload.filters,
                as_of=payload.as_of,
            )
            answer = routed.answer
            route_target = routed.route_target
            privacy_mode = routed.privacy_mode
            cache_hit = routed.cache_hit
            fallback_reason = routed.fallback_reason

        return QueryResponse(
            query=result.query,
            mode=result.mode,
            chunks=[asdict(c) for c in result.chunks],
            graph_entities=[asdict(e) for e in result.graph_entities],
            graph_edges=[asdict(ed) for ed in result.graph_edges],
            rrf_entropy=result.rrf_entropy,
            rerank_margin=result.rerank_margin,
            graph_hops_used=result.graph_hops_used,
            contains_local_only=result.contains_local_only,
            contains_confidential=result.contains_confidential,
            elapsed_ms=result.elapsed_ms,
            answer=answer,
            route_target=route_target,
            privacy_mode=privacy_mode,
            cache_hit=cache_hit,
            fallback_reason=fallback_reason,
        )

    @app.get("/graph/entity/{name}", response_model=EntityTraversalResponse)
    async def graph_entity(
        name: str,
        request: Request,
        hops: int = Query(default=2, ge=0, le=5),
        active_only: bool = Query(default=True),
        as_of: str | None = Query(default=None),
        relation_types: list[str] | None = Query(default=None),
        _token: str = Depends(require_bearer_auth),
    ) -> EntityTraversalResponse:
        graph: KnowledgeGraph = request.app.state.graph
        trav = graph.traverse_entity(
            name,
            hops=hops,
            relation_types=relation_types,
            active_only=active_only,
            as_of=as_of,
        )
        if trav.root_entity is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Entity not found: {name}",
            )
        return EntityTraversalResponse(
            root_entity=asdict(trav.root_entity),
            entities=[asdict(e) for e in trav.entities],
            edges=[asdict(ed) for ed in trav.edges],
            provenance_block_ids=trav.provenance_block_ids,
            hops_used=trav.hops_used,
        )

    @app.get("/graph/impact/{entity}", response_model=ImpactResponse)
    async def graph_impact(
        entity: str,
        request: Request,
        max_hops: int = Query(default=3, ge=1, le=6),
        active_only: bool = Query(default=True),
        _token: str = Depends(require_bearer_auth),
    ) -> ImpactResponse:
        graph: KnowledgeGraph = request.app.state.graph
        impact = graph.analyze_impact(entity, max_hops=max_hops, active_only=active_only)
        return ImpactResponse(
            root_query=impact.root_query,
            root_entity_ids=impact.root_entity_ids,
            root_names=impact.root_names,
            impacted_nodes=[asdict(n) for n in impact.impacted_nodes],
            impacted_files=impact.impacted_files,
            chains=impact.chains,
            elapsed_ms=impact.elapsed_ms,
            llm_calls=impact.llm_calls,
        )

    @app.get("/diffs", response_model=DiffListResponse)
    async def list_diffs(
        request: Request,
        diff_status: str | None = Query(default=None, alias="status"),
        _token: str = Depends(require_bearer_auth),
    ) -> DiffListResponse:
        applier: SandboxedDiffApplier = request.app.state.diff_applier
        diffs = await applier.list_diffs(status=diff_status)
        return DiffListResponse(diffs=diffs)

    @app.post("/diffs/{diff_id}/apply", response_model=DiffApplyResponse)
    async def apply_diff(
        diff_id: str,
        request: Request,
        _token: str = Depends(require_bearer_auth),
    ) -> DiffApplyResponse:
        applier: SandboxedDiffApplier = request.app.state.diff_applier
        try:
            res = await applier.apply_diff(diff_id)
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except SecurityError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=str(exc),
            ) from exc
        except DiffApplyError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        return DiffApplyResponse(**asdict(res))

    @app.post("/diffs/{diff_id}/reject")
    async def reject_diff(
        diff_id: str,
        request: Request,
        _token: str = Depends(require_bearer_auth),
    ) -> dict[str, Any]:
        applier: SandboxedDiffApplier = request.app.state.diff_applier
        try:
            return await applier.reject_diff(diff_id)
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

    @app.websocket("/events")
    async def events_ws(websocket: WebSocket) -> None:
        auth_header = websocket.headers.get("authorization")
        token = extract_bearer_token(auth_header) or websocket.query_params.get("token")
        expected: str = websocket.app.state.api_token
        if not verify_token(expected, token):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        event_bus: EventBus = websocket.app.state.event_bus
        queue = event_bus.subscribe()
        try:
            while True:
                msg = await queue.get()
                await websocket.send_json(msg)
        except WebSocketDisconnect:
            pass
        finally:
            event_bus.unsubscribe(queue)

    class _MCPASGIAdapter:
        async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
            mcp_subapp = app.state.mcp_http_app
            await mcp_subapp(scope, receive, send)

    app.router.routes.append(
        Route("/mcp", endpoint=_MCPASGIAdapter(), methods=["GET", "POST", "DELETE"])
    )

    return app
