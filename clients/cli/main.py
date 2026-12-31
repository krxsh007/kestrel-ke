"""Typer CLI entrypoint for Kestrel (``kestrel`` / ``ke``)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import typer
import uvicorn

from daemon.api.app import create_app
from daemon.api.auth import load_or_create_token
from daemon.config import EngineConfig, load_config
from daemon.ingestion.delta import DeltaIngestionEngine
from daemon.ingestion.sandbox import PathSandbox
from daemon.retrieval.embedder import LocalEmbedder
from daemon.storage.db import DatabaseManager

app = typer.Typer(name="kestrel", help="Kestrel: Local-First Hybrid Knowledge Engine CLI")
daemon_app = typer.Typer(help="Manage the Kestrel local daemon")
app.add_typer(daemon_app, name="daemon")


@daemon_app.command("start")
def daemon_start(
    config: Path | None = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to a config.toml file.",
    ),
    host: str | None = typer.Option(
        None,
        "--host",
        help="Bind host (defaults to daemon.host from config).",
    ),
    port: int | None = typer.Option(
        None,
        "--port",
        help="Bind port (defaults to daemon.port from config).",
    ),
) -> None:
    """Start the Kestrel FastAPI daemon."""
    cfg = load_config(config)
    bind_host = host if host is not None else cfg.daemon.host
    bind_port = port if port is not None else cfg.daemon.port
    uvicorn.run(create_app(cfg, start_watcher=True), host=bind_host, port=bind_port)


def _format_value(value: Any) -> str:
    if isinstance(value, dict):
        if not value:
            return "{}"
        return ", ".join(f"{key}={val}" for key, val in value.items())
    if isinstance(value, list):
        return f"{len(value)} item(s)"
    return str(value)


@daemon_app.command("status")
def daemon_status(
    host: str = typer.Option("127.0.0.1", "--host", help="Daemon host."),
    port: int = typer.Option(8765, "--port", help="Daemon port."),
) -> None:
    """Query a running daemon's /health endpoint."""
    url = f"http://{host}:{port}/health"
    try:
        response = httpx.get(url, timeout=2.0)
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:
        typer.echo(f"Kestrel daemon unreachable at {url}: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Kestrel daemon: {payload.get('status', 'unknown')}")
    typer.echo(f"Service: {payload.get('service', 'kestrel-ke')}")
    typer.echo(f"Database: {payload.get('db_status', 'unknown')}")
    typer.echo(f"Vector backend: {payload.get('vector_backend', 'unknown')}")
    typer.echo(f"Corpus epoch: {payload.get('corpus_epoch', 'unknown')}")
    typer.echo(f"Graph epoch: {payload.get('graph_epoch', 'unknown')}")
    typer.echo(f"Local LLM reachable: {payload.get('local_llm_reachable', 'unknown')}")
    typer.echo(f"Counts: {_format_value(payload.get('counts', {}))}")

    errors = payload.get("recent_ingestion_errors", [])
    if errors:
        typer.echo(f"Recent ingestion errors ({len(errors)}):")
        for error in errors:
            if isinstance(error, dict):
                stage = error.get("stage", "unknown")
                path = error.get("file_path", "unknown")
                message = error.get("error_message", "")
                typer.echo(f"  - [{stage}] {path}: {message}")
            else:
                typer.echo(f"  - {error}")
    else:
        typer.echo("Recent ingestion errors: none")


def _auth_headers(cfg: EngineConfig) -> dict[str, str]:
    token = load_or_create_token(cfg.daemon.resolved_token_path)
    return {"Authorization": f"Bearer {token}"}


async def _run_direct_ingest(cfg: EngineConfig, target: str) -> dict[str, Any]:
    db = DatabaseManager(
        cfg.daemon.resolved_db_path,
        embedding_model=cfg.retrieval.embedding_model,
        embedding_dim=cfg.retrieval.embedding_dim,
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
        engine = DeltaIngestionEngine(db, sandbox, embedder, cfg)
        if target.startswith(("http://", "https://")):
            async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
                resp = await client.get(target)
                resp.raise_for_status()
            res = await engine.ingest_web_clip(title=target, content=resp.text, source_url=target)
        else:
            res = await engine.ingest_file(Path(target))
        return {
            "status": res.status,
            "path": res.path,
            "blocks_embedded": res.blocks_embedded,
            "blocks_unchanged": res.blocks_unchanged,
            "corpus_epoch": res.corpus_epoch,
            "elapsed_ms": round(res.elapsed_ms, 2),
        }
    finally:
        await db.close()


async def _run_direct_reindex(cfg: EngineConfig, *, full: bool) -> dict[str, Any]:
    db = DatabaseManager(
        cfg.daemon.resolved_db_path,
        embedding_model=cfg.retrieval.embedding_model,
        embedding_dim=cfg.retrieval.embedding_dim,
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
        engine = DeltaIngestionEngine(db, sandbox, embedder, cfg)
        results = await engine.reindex_all(full=full)
        return {
            "processed": len(results),
            "indexed": sum(1 for r in results if r.status == "indexed"),
            "unchanged": sum(1 for r in results if r.status == "unchanged"),
            "errors": sum(1 for r in results if r.status == "error"),
            "corpus_epoch": await db.get_corpus_epoch(),
        }
    finally:
        await db.close()


@app.command("ingest")
def ingest_cmd(
    target: str = typer.Argument(..., help="Local file path inside watched_dirs or http(s) URL."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
    direct: bool = typer.Option(
        False, "--direct", help="Run directly against SQLite without HTTP."
    ),
) -> None:
    """Ingest a file or web URL into Kestrel."""
    cfg = load_config(config)
    if not direct:
        url = f"http://{cfg.daemon.host}:{cfg.daemon.port}/ingest"
        try:
            body: dict[str, Any]
            if target.startswith(("http://", "https://")):
                fetched = httpx.get(target, timeout=10.0, follow_redirects=True)
                fetched.raise_for_status()
                body = {"title": target, "content": fetched.text, "source_url": target}
            else:
                body = {"file_path": str(Path(target).expanduser().resolve())}
            resp = httpx.post(url, json=body, headers=_auth_headers(cfg), timeout=30.0)
            resp.raise_for_status()
            typer.echo(resp.text)
            return
        except httpx.HTTPError:
            pass
    summary = asyncio.run(_run_direct_ingest(cfg, target))
    typer.echo(str(summary))


@app.command("reindex")
def reindex_cmd(
    full: bool = typer.Option(False, "--full", "--vectors", help="Force re-embedding all blocks."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
    direct: bool = typer.Option(
        False, "--direct", help="Run directly against SQLite without HTTP."
    ),
) -> None:
    """Reindex all watched directories."""
    cfg = load_config(config)
    if not direct:
        url = f"http://{cfg.daemon.host}:{cfg.daemon.port}/reindex"
        try:
            resp = httpx.post(
                url, json={"full": full}, headers=_auth_headers(cfg), timeout=60.0
            )
            resp.raise_for_status()
            typer.echo(resp.text)
            return
        except httpx.HTTPError:
            pass
    summary = asyncio.run(_run_direct_reindex(cfg, full=full))
    typer.echo(str(summary))


if __name__ == "__main__":
    app()
