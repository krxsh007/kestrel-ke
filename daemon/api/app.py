"""FastAPI daemon skeleton for the Kestrel local knowledge engine."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from pydantic import BaseModel

from daemon.api.auth import extract_bearer_token, load_or_create_token, verify_token
from daemon.config import EngineConfig, load_config
from daemon.ingestion.sandbox import PathSandbox
from daemon.storage.db import DatabaseManager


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
        try:
            sandbox = PathSandbox(
                cfg.ingestion.resolved_watched_dirs,
                private_dirs=cfg.ingestion.resolved_private_dirs,
                confidential_dirs=cfg.ingestion.resolved_confidential_dirs,
            )
            api_token = load_or_create_token(cfg.daemon.resolved_token_path)
            app.state.config = cfg
            app.state.db = db
            app.state.sandbox = sandbox
            app.state.api_token = api_token
        except Exception:
            await db.close()
            raise

        try:
            yield
        finally:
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
            "SELECT route_target, cache_hit, est_cost_usd FROM telemetry_runs"
        )

        route_counts: dict[str, int] = {}
        total_runs = 0
        cache_hits = 0
        total_est_cost_usd = 0.0
        for row in _rows_to_dicts(rows):
            route_target = str(row.get("route_target", "unknown"))
            route_counts[route_target] = route_counts.get(route_target, 0) + 1
            total_runs += 1
            cache_hits += int(row.get("cache_hit") or 0)
            total_est_cost_usd += float(row.get("est_cost_usd") or 0.0)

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
        )

    return app
