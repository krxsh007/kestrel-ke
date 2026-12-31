"""Typer CLI entrypoint for Kestrel (``kestrel`` / ``ke``)."""

from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import os
import signal
import threading
from collections.abc import Coroutine
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.util import find_spec
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote

import httpx
import typer
import uvicorn

from daemon.api.app import create_app
from daemon.api.auth import load_or_create_token
from daemon.config import EngineConfig, load_config
from daemon.ingestion.delta import DeltaIngestionEngine
from daemon.ingestion.sandbox import PathSandbox
from daemon.retrieval.embedder import LocalEmbedder
from daemon.retrieval.graph import KnowledgeGraph
from daemon.retrieval.hybrid import HybridRetriever
from daemon.retrieval.pipeline import HybridRetrievalPipeline, RetrievalMode
from daemon.retrieval.reranker import LocalReranker
from daemon.storage.db import DatabaseManager

app = typer.Typer(name="kestrel", help="Kestrel: Local-First Hybrid Knowledge Engine CLI")
daemon_app = typer.Typer(help="Manage the Kestrel local daemon")
diffs_app = typer.Typer(help="Inspect and resolve staged note diffs")
app.add_typer(daemon_app, name="daemon")
app.add_typer(diffs_app, name="diffs")


def _run_sync(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run a coroutine even when called from inside an active event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    outcome: list[Any] = []
    errors: list[BaseException] = []

    def _target() -> None:
        try:
            outcome.append(asyncio.run(coro))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    thread.join()
    if errors:
        raise errors[0]
    return outcome[0]


def _db_dir(cfg: EngineConfig) -> Path:
    return cfg.daemon.resolved_db_path.parent


def _pid_path(cfg: EngineConfig) -> Path:
    return _db_dir(cfg) / "daemon.pid"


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
    no_watcher: bool = typer.Option(
        False,
        "--no-watcher",
        help="Start the daemon without the filesystem watcher.",
    ),
) -> None:
    """Start the Kestrel FastAPI daemon."""
    cfg = load_config(config)
    bind_host = host if host is not None else cfg.daemon.host
    bind_port = port if port is not None else cfg.daemon.port
    pid_path = _pid_path(cfg)
    pid_path.parent.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    pid_path.write_text(f"{pid}\n", encoding="utf-8")
    try:
        uvicorn.run(
            create_app(
                cfg,
                start_watcher=not no_watcher,
                start_extraction_worker=True,
            ),
            host=bind_host,
            port=bind_port,
        )
    finally:
        try:
            if pid_path.exists() and pid_path.read_text(encoding="utf-8").strip() == str(pid):
                pid_path.unlink()
        except OSError:
            pass


@daemon_app.command("stop")
def daemon_stop(
    config: Path | None = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to a config.toml file.",
    ),
) -> None:
    """Stop the Kestrel daemon via its PID file."""
    cfg = load_config(config)
    pid_path = _pid_path(cfg)
    if not pid_path.exists():
        typer.echo(f"Kestrel daemon is not running (no PID file at {pid_path})")
        raise typer.Exit(code=1)

    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError) as exc:
        typer.echo(f"Invalid PID file at {pid_path}: {exc}", err=True)
        pid_path.unlink(missing_ok=True)
        raise typer.Exit(code=1) from exc

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        pid_path.unlink(missing_ok=True)
        typer.echo(f"Kestrel daemon (PID {pid}) is not running; removed stale PID file")
        raise typer.Exit(code=1) from None
    except PermissionError as exc:
        typer.echo(f"Cannot signal Kestrel daemon (PID {pid}): {exc}", err=True)
        raise typer.Exit(code=1) from exc

    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pid_path.unlink(missing_ok=True)
        typer.echo(f"Kestrel daemon (PID {pid}) is not running; removed stale PID file")
        raise typer.Exit(code=1) from None
    except PermissionError as exc:
        typer.echo(f"Cannot stop Kestrel daemon (PID {pid}): {exc}", err=True)
        raise typer.Exit(code=1) from exc

    pid_path.unlink(missing_ok=True)
    typer.echo(f"Stopped Kestrel daemon (PID {pid})")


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


@app.command("mcp")
def mcp_cmd(
    transport: str = typer.Option(
        "stdio",
        "--transport",
        help="MCP transport: 'stdio' or 'http'.",
    ),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
    host: str | None = typer.Option(None, "--host", help="Bind host for HTTP transport."),
    port: int | None = typer.Option(None, "--port", help="Bind port for HTTP transport."),
) -> None:
    """Run the Kestrel MCP server over stdio or Streamable HTTP."""
    cfg = load_config(config)
    normalized = transport.strip().lower()
    if normalized == "stdio":
        from daemon.mcp_server.server import run_stdio_server

        result: Any = run_stdio_server(cfg)
        if inspect.isawaitable(result):
            _run_sync(cast(Coroutine[Any, Any, Any], result))
        return

    if normalized == "http":
        bind_host = host if host is not None else cfg.daemon.host
        bind_port = port if port is not None else cfg.daemon.port
        uvicorn.run(
            create_app(cfg, start_watcher=True, start_extraction_worker=True),
            host=bind_host,
            port=bind_port,
        )
        return

    typer.echo(f"Unsupported MCP transport: {transport!r} (expected 'stdio' or 'http')", err=True)
    raise typer.Exit(code=2)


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
    summary = _run_sync(_run_direct_ingest(cfg, target))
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
    summary = _run_sync(_run_direct_reindex(cfg, full=full))
    typer.echo(str(summary))


def _print_json(payload: Any) -> None:
    typer.echo(json.dumps(payload, indent=2, default=str))


def _content_preview(content: str, *, limit: int = 200) -> str:
    collapsed = " ".join(content.split())
    if len(collapsed) <= limit:
        return collapsed
    return f"{collapsed[: limit - 3]}..."


def _chunk_citation(chunk: dict[str, Any]) -> str:
    citation = chunk.get("citation")
    if isinstance(citation, str) and citation:
        return citation
    file_path = str(chunk.get("file_path", "unknown"))
    heading_path = str(chunk.get("heading_path", ""))
    return f"{file_path}#{heading_path}" if heading_path else file_path


def _print_query_result(payload: dict[str, Any]) -> None:
    chunks = payload.get("chunks")
    chunk_list = chunks if isinstance(chunks, list) else []
    typer.echo(
        f"Query: {payload.get('query', '')} "
        f"(mode={payload.get('mode', 'unknown')}, {len(chunk_list)} chunk(s), "
        f"elapsed_ms={payload.get('elapsed_ms', 'n/a')})"
    )
    if not chunk_list:
        typer.echo("No results.")
        return
    for idx, raw_chunk in enumerate(chunk_list, start=1):
        chunk = raw_chunk if isinstance(raw_chunk, dict) else {}
        score = chunk.get("score")
        score_text = f"{float(score):.4f}" if isinstance(score, (int, float)) else "n/a"
        citation = _chunk_citation(chunk)
        preview = _content_preview(str(chunk.get("content", "")))
        typer.echo(f"{idx}. {citation} (score={score_text})")
        typer.echo(f"   {preview}")


async def _run_direct_query(
    cfg: EngineConfig,
    *,
    text: str,
    mode: RetrievalMode,
    top_k: int,
    max_hops: int,
    as_of: str | None,
) -> dict[str, Any]:
    db = DatabaseManager(
        cfg.daemon.resolved_db_path,
        embedding_model=cfg.retrieval.embedding_model,
        embedding_dim=cfg.retrieval.embedding_dim,
    )
    await db.initialize()
    try:
        embedder = LocalEmbedder(
            model_name=cfg.retrieval.embedding_model,
            embedding_dim=cfg.retrieval.embedding_dim,
            allow_fallback=True,
            prefer_fallback=cfg.daemon.offline_only,
        )
        graph = KnowledgeGraph()
        await graph.load_from_db(db)
        retriever = HybridRetriever(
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
            hybrid_retriever=retriever,
            reranker=reranker,
            graph=graph,
            config=cfg,
        )
        result = await pipeline.search(
            text,
            mode=mode,
            top_k=top_k,
            max_hops=max_hops,
            as_of=as_of,
        )
        return {
            "query": result.query,
            "mode": result.mode,
            "chunks": [asdict(chunk) for chunk in result.chunks],
            "graph_entities": [asdict(entity) for entity in result.graph_entities],
            "graph_edges": [asdict(edge) for edge in result.graph_edges],
            "rrf_entropy": result.rrf_entropy,
            "rerank_margin": result.rerank_margin,
            "graph_hops_used": result.graph_hops_used,
            "contains_local_only": result.contains_local_only,
            "contains_confidential": result.contains_confidential,
            "elapsed_ms": result.elapsed_ms,
        }
    finally:
        await db.close()


@app.command("query")
def query_cmd(
    text: str = typer.Argument(..., help="Natural-language or keyword query."),
    mode: str = typer.Option(
        "hybrid",
        "--mode",
        help="Retrieval mode: hybrid, graph, or lexical.",
    ),
    top_k: int = typer.Option(6, "--top-k", help="Number of top chunks to return."),
    max_hops: int = typer.Option(2, "--max-hops", help="Maximum graph expansion hops."),
    as_of: str | None = typer.Option(
        None, "--as-of", help="Bi-temporal cutoff timestamp (ISO 8601)."
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit raw JSON."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
    direct: bool = typer.Option(
        False, "--direct", help="Run directly against SQLite without HTTP."
    ),
) -> None:
    """Query the knowledge base with hybrid, graph, or lexical retrieval."""
    normalized_mode = mode.strip().lower()
    if normalized_mode not in ("hybrid", "graph", "lexical"):
        typer.echo(
            f"Invalid query mode: {mode!r} (expected 'hybrid', 'graph', or 'lexical')",
            err=True,
        )
        raise typer.Exit(code=2)
    typed_mode = cast(RetrievalMode, normalized_mode)
    cfg = load_config(config)

    payload: dict[str, Any] | None = None
    if not direct:
        url = f"http://{cfg.daemon.host}:{cfg.daemon.port}/query"
        try:
            body: dict[str, Any] = {
                "query": text,
                "mode": typed_mode,
                "top_k": top_k,
                "max_hops": max_hops,
                "as_of": as_of,
            }
            resp = httpx.post(url, json=body, headers=_auth_headers(cfg), timeout=60.0)
            resp.raise_for_status()
            payload = resp.json()
        except httpx.HTTPError:
            payload = None

    if payload is None:
        payload = _run_sync(
            _run_direct_query(
                cfg,
                text=text,
                mode=typed_mode,
                top_k=top_k,
                max_hops=max_hops,
                as_of=as_of,
            )
        )

    if json_output:
        _print_json(payload)
    else:
        _print_query_result(payload)


def _print_impact_result(payload: dict[str, Any]) -> None:
    root_names = payload.get("root_names", [])
    typer.echo(f"Impact roots: {', '.join(str(name) for name in root_names) or '(none)'}")
    impacted_nodes = payload.get("impacted_nodes", [])
    if impacted_nodes:
        typer.echo(f"Impacted nodes ({len(impacted_nodes)}):")
        for raw_node in impacted_nodes:
            node = raw_node if isinstance(raw_node, dict) else {}
            citation = node.get("citation") or "n/a"
            typer.echo(
                f"  - {node.get('canonical_name', 'unknown')} "
                f"[{node.get('entity_type', 'unknown')}] "
                f"hop={node.get('hop_distance', '?')} citation={citation}"
            )
    else:
        typer.echo("Impacted nodes: none")

    chains = payload.get("chains", [])
    if chains:
        typer.echo("Chains:")
        for chain in chains:
            if isinstance(chain, list):
                typer.echo(f"  - {' -> '.join(str(item) for item in chain)}")
            else:
                typer.echo(f"  - {chain}")
    else:
        typer.echo("Chains: none")

    impacted_files = payload.get("impacted_files", [])
    if impacted_files:
        typer.echo("Affected files:")
        for file_path in impacted_files:
            typer.echo(f"  - {file_path}")
    else:
        typer.echo("Affected files: none")

    elapsed_ms = payload.get("elapsed_ms", 0.0)
    llm_calls = payload.get("llm_calls", 0)
    typer.echo(f"elapsed_ms={elapsed_ms} llm_calls={llm_calls}")


async def _run_direct_impact(
    cfg: EngineConfig,
    *,
    entity_or_block_id: str,
    max_hops: int,
    active_only: bool,
) -> dict[str, Any]:
    db = DatabaseManager(
        cfg.daemon.resolved_db_path,
        embedding_model=cfg.retrieval.embedding_model,
        embedding_dim=cfg.retrieval.embedding_dim,
    )
    await db.initialize()
    try:
        graph = KnowledgeGraph()
        await graph.load_from_db(db)
        result = graph.analyze_impact(
            entity_or_block_id,
            max_hops=max_hops,
            active_only=active_only,
        )
        return {
            "root_query": result.root_query,
            "root_entity_ids": result.root_entity_ids,
            "root_names": result.root_names,
            "impacted_nodes": [asdict(node) for node in result.impacted_nodes],
            "impacted_files": result.impacted_files,
            "chains": result.chains,
            "elapsed_ms": result.elapsed_ms,
            "llm_calls": result.llm_calls,
        }
    finally:
        await db.close()


@app.command("impact")
def impact_cmd(
    entity_or_block_id: str = typer.Argument(
        ..., help="Entity name, entity ID, or source block ID to analyze."
    ),
    max_hops: int = typer.Option(3, "--max-hops", help="Maximum dependency traversal hops."),
    all_edges: bool = typer.Option(
        False,
        "--all-edges",
        help="Include inactive/superseded graph edges.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit raw JSON."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
    direct: bool = typer.Option(
        False, "--direct", help="Run directly against SQLite without HTTP."
    ),
) -> None:
    """Trace the deterministic zero-LLM blast radius of an entity or block."""
    cfg = load_config(config)
    active_only = not all_edges
    payload: dict[str, Any] | None = None

    if not direct:
        encoded = quote(entity_or_block_id, safe="")
        url = f"http://{cfg.daemon.host}:{cfg.daemon.port}/graph/impact/{encoded}"
        try:
            resp = httpx.get(
                url,
                params={
                    "max_hops": max_hops,
                    "active_only": "true" if active_only else "false",
                },
                headers=_auth_headers(cfg),
                timeout=30.0,
            )
            resp.raise_for_status()
            payload = resp.json()
        except httpx.HTTPError:
            payload = None

    if payload is None:
        payload = _run_sync(
            _run_direct_impact(
                cfg,
                entity_or_block_id=entity_or_block_id,
                max_hops=max_hops,
                active_only=active_only,
            )
        )

    if json_output:
        _print_json(payload)
    else:
        _print_impact_result(payload)


def _print_diff_list(rows: list[dict[str, Any]]) -> None:
    if not rows:
        typer.echo("No staged diffs found.")
        return
    for row in rows:
        typer.echo(
            f"{row.get('diff_id', 'unknown')} [{row.get('status', 'unknown')}] "
            f"{row.get('file_path', 'unknown')}"
        )
        typer.echo(
            f"  agent={row.get('agent_type', 'unknown')} "
            f"confidence={row.get('confidence', 'n/a')} "
            f"created_at={row.get('created_at', 'n/a')}"
        )
        rationale = str(row.get("rationale", "")).strip()
        if rationale:
            typer.echo(f"  rationale: {rationale}")


def _print_diff_detail(row: dict[str, Any]) -> None:
    typer.echo(f"Diff ID: {row.get('diff_id', 'unknown')}")
    typer.echo(f"Status: {row.get('status', 'unknown')}")
    typer.echo(f"File: {row.get('file_path', 'unknown')}")
    typer.echo(f"Agent: {row.get('agent_type', 'unknown')}")
    typer.echo(f"Confidence: {row.get('confidence', 'n/a')}")
    typer.echo(f"Rationale: {row.get('rationale', '')}")
    typer.echo("Unified diff:")
    typer.echo(str(row.get("unified_diff", "")))


async def _run_direct_diffs_list(cfg: EngineConfig, status: str) -> list[dict[str, Any]]:
    db = DatabaseManager(
        cfg.daemon.resolved_db_path,
        embedding_model=cfg.retrieval.embedding_model,
        embedding_dim=cfg.retrieval.embedding_dim,
    )
    await db.initialize()
    try:
        columns = (
            "diff_id, file_path, agent_type, conflict_class, confidence, rationale, "
            "status, created_at, resolved_at"
        )
        normalized_status = status.strip().upper()
        if normalized_status in ("", "ALL", "*"):
            return await db.fetch_all(
                f"SELECT {columns} FROM staged_diffs ORDER BY created_at DESC"
            )
        return await db.fetch_all(
            f"SELECT {columns} FROM staged_diffs WHERE status = ? ORDER BY created_at DESC",
            (normalized_status,),
        )
    finally:
        await db.close()


@diffs_app.command("list")
def diffs_list_cmd(
    status: str = typer.Option("PENDING", "--status", help="Filter by diff status."),
    json_output: bool = typer.Option(False, "--json", help="Emit raw JSON."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
    direct: bool = typer.Option(
        False, "--direct", help="Run directly against SQLite without HTTP."
    ),
) -> None:
    """List staged diffs, optionally filtered by status."""
    cfg = load_config(config)
    if not direct:
        url = f"http://{cfg.daemon.host}:{cfg.daemon.port}/diffs"
        try:
            resp = httpx.get(
                url,
                params={"status": status},
                headers=_auth_headers(cfg),
                timeout=30.0,
            )
            resp.raise_for_status()
            payload = resp.json()
            if json_output:
                _print_json(payload)
                return
            if isinstance(payload, dict):
                rows = payload.get("diffs", [])
                if not isinstance(rows, list):
                    rows = []
            elif isinstance(payload, list):
                rows = payload
            else:
                rows = []
            _print_diff_list([row for row in rows if isinstance(row, dict)])
            return
        except httpx.HTTPError:
            pass

    rows = _run_sync(_run_direct_diffs_list(cfg, status))
    if json_output:
        _print_json(rows)
    else:
        _print_diff_list(rows)


async def _run_direct_diff_show(cfg: EngineConfig, diff_id: str) -> dict[str, Any] | None:
    db = DatabaseManager(
        cfg.daemon.resolved_db_path,
        embedding_model=cfg.retrieval.embedding_model,
        embedding_dim=cfg.retrieval.embedding_dim,
    )
    await db.initialize()
    try:
        return await db.fetch_one(
            "SELECT diff_id, file_path, base_file_hash, unified_diff, agent_type, "
            "conflict_class, confidence, rationale, status, created_at, resolved_at "
            "FROM staged_diffs WHERE diff_id = ?",
            (diff_id,),
        )
    finally:
        await db.close()


@diffs_app.command("show")
def diffs_show_cmd(
    diff_id: str = typer.Argument(..., help="Staged diff ID."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
    direct: bool = typer.Option(
        False, "--direct", help="Run directly against SQLite without HTTP."
    ),
) -> None:
    """Show a staged diff's rationale, status, file path, and unified diff."""
    cfg = load_config(config)
    row: dict[str, Any] | None = None
    if not direct:
        url = f"http://{cfg.daemon.host}:{cfg.daemon.port}/diffs/{quote(diff_id, safe='')}"
        try:
            resp = httpx.get(url, headers=_auth_headers(cfg), timeout=30.0)
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, dict):
                row = payload
        except httpx.HTTPError:
            row = None

    if row is None:
        row = _run_sync(_run_direct_diff_show(cfg, diff_id))

    if row is None:
        typer.echo(f"Diff not found: {diff_id}", err=True)
        raise typer.Exit(code=1)

    _print_diff_detail(row)


def _call_with_context(fn: Any, cfg: EngineConfig, diff_id: str) -> Any:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(diff_id)

    kwargs: dict[str, Any] = {}
    for name in signature.parameters:
        if name in ("diff_id", "staged_diff_id", "id"):
            kwargs[name] = diff_id
        elif name in ("config", "cfg"):
            kwargs[name] = cfg
    for name, param in signature.parameters.items():
        if (
            name not in kwargs
            and param.default is inspect.Parameter.empty
            and param.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ):
            kwargs[name] = cfg if name == "config" else diff_id
    return fn(**kwargs)


@diffs_app.command("apply")
def diffs_apply_cmd(
    diff_id: str = typer.Argument(..., help="Staged diff ID to apply."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Apply a staged diff through the daemon (sandbox and hash checks enforced)."""
    cfg = load_config(config)
    url = f"http://{cfg.daemon.host}:{cfg.daemon.port}/diffs/{quote(diff_id, safe='')}/apply"
    try:
        resp = httpx.post(url, headers=_auth_headers(cfg), timeout=30.0)
        resp.raise_for_status()
        typer.echo(resp.text)
        return
    except httpx.RequestError:
        pass
    except httpx.HTTPStatusError as exc:
        typer.echo(f"Failed to apply diff {diff_id}: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    try:
        if find_spec("daemon.agents.diff_applier") is None:
            raise ModuleNotFoundError("daemon.agents.diff_applier")
        module = importlib.import_module("daemon.agents.diff_applier")
    except (ImportError, ModuleNotFoundError):
        typer.echo(
            "Could not reach the Kestrel daemon and the direct diff applier is not "
            "installed yet (Phase 5). Start the daemon with `kestrel daemon start` and retry.",
            err=True,
        )
        raise typer.Exit(code=1) from None

    applier: Any = None
    for candidate_name in ("apply_staged_diff", "apply_diff", "apply"):
        candidate = getattr(module, candidate_name, None)
        if callable(candidate):
            applier = candidate
            break
    if applier is None:
        typer.echo(
            "Could not reach the Kestrel daemon and daemon.agents.diff_applier exposes no "
            "callable diff applier. Start the daemon with `kestrel daemon start` and retry.",
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        result = _call_with_context(applier, cfg, diff_id)
        if inspect.isawaitable(result):
            result = _run_sync(cast(Coroutine[Any, Any, Any], result))
    except Exception as exc:
        typer.echo(f"Failed to apply diff {diff_id}: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(str(result) if result is not None else f"Applied diff {diff_id}")


async def _run_direct_diff_reject(cfg: EngineConfig, diff_id: str) -> bool:
    db = DatabaseManager(
        cfg.daemon.resolved_db_path,
        embedding_model=cfg.retrieval.embedding_model,
        embedding_dim=cfg.retrieval.embedding_dim,
    )
    await db.initialize()
    try:
        existing = await db.fetch_one(
            "SELECT diff_id FROM staged_diffs WHERE diff_id = ?",
            (diff_id,),
        )
        if existing is None:
            return False
        resolved_at = datetime.now(UTC).isoformat()
        await db.execute_write(
            "UPDATE staged_diffs SET status = 'REJECTED', resolved_at = ? WHERE diff_id = ?",
            (resolved_at, diff_id),
        )
        return True
    finally:
        await db.close()


@diffs_app.command("reject")
def diffs_reject_cmd(
    diff_id: str = typer.Argument(..., help="Staged diff ID to reject."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
    direct: bool = typer.Option(
        False, "--direct", help="Run directly against SQLite without HTTP."
    ),
) -> None:
    """Reject a staged diff without modifying any source file."""
    cfg = load_config(config)
    if not direct:
        url = f"http://{cfg.daemon.host}:{cfg.daemon.port}/diffs/{quote(diff_id, safe='')}/reject"
        try:
            resp = httpx.post(url, headers=_auth_headers(cfg), timeout=30.0)
            resp.raise_for_status()
            typer.echo(resp.text)
            return
        except httpx.HTTPError:
            pass

    rejected = _run_sync(_run_direct_diff_reject(cfg, diff_id))
    if not rejected:
        typer.echo(f"Diff not found: {diff_id}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"Rejected diff {diff_id}")


def _print_stats(payload: dict[str, Any]) -> None:
    typer.echo(f"Corpus epoch: {payload.get('corpus_epoch', 'unknown')}")
    typer.echo(f"Graph epoch: {payload.get('graph_epoch', 'unknown')}")
    typer.echo(f"Counts: {_format_value(payload.get('counts', {}))}")
    typer.echo(f"Route counts: {_format_value(payload.get('route_counts', {}))}")
    typer.echo(f"Total runs: {payload.get('total_runs', 0)}")
    typer.echo(f"Cache hits: {payload.get('cache_hits', 0)}")
    cache_hit_rate = payload.get("cache_hit_rate", 0.0)
    typer.echo(f"Cache hit rate: {float(cache_hit_rate):.4f}")
    total_cost = payload.get("total_est_cost_usd", 0.0)
    typer.echo(f"Total estimated cost (USD): {float(total_cost):.4f}")


async def _run_direct_stats(cfg: EngineConfig) -> dict[str, Any]:
    db = DatabaseManager(
        cfg.daemon.resolved_db_path,
        embedding_model=cfg.retrieval.embedding_model,
        embedding_dim=cfg.retrieval.embedding_dim,
    )
    await db.initialize()
    try:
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
        for row in rows:
            route_target = str(row.get("route_target", "unknown"))
            route_counts[route_target] = route_counts.get(route_target, 0) + 1
            total_runs += 1
            cache_hits += int(row.get("cache_hit") or 0)
            total_est_cost_usd += float(row.get("est_cost_usd") or 0.0)
        return {
            "corpus_epoch": corpus_epoch,
            "graph_epoch": graph_epoch,
            "counts": counts,
            "route_counts": route_counts,
            "total_runs": total_runs,
            "cache_hits": cache_hits,
            "cache_hit_rate": cache_hits / total_runs if total_runs else 0.0,
            "total_est_cost_usd": total_est_cost_usd,
        }
    finally:
        await db.close()


@app.command("stats")
def stats_cmd(
    json_output: bool = typer.Option(False, "--json", help="Emit raw JSON."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
    direct: bool = typer.Option(
        False, "--direct", help="Run directly against SQLite without HTTP."
    ),
) -> None:
    """Show index counts, epochs, and telemetry routing statistics."""
    cfg = load_config(config)
    payload: dict[str, Any] | None = None
    if not direct:
        url = f"http://{cfg.daemon.host}:{cfg.daemon.port}/stats"
        try:
            resp = httpx.get(url, headers=_auth_headers(cfg), timeout=30.0)
            resp.raise_for_status()
            payload = resp.json()
        except httpx.HTTPError:
            payload = None

    if payload is None:
        payload = _run_sync(_run_direct_stats(cfg))

    if json_output:
        _print_json(payload)
    else:
        _print_stats(payload)


@app.command("eval")
def eval_cmd(
    compare_baseline: bool = typer.Option(
        False,
        "--compare-baseline",
        help="Compare current metrics against the stored baseline.",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        help="Write evaluation results to this path.",
    ),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to config.toml."),
) -> None:
    """Run the Kestrel evaluation harness (Phase 6)."""
    try:
        if find_spec("evals.runner") is None:
            raise ModuleNotFoundError("evals.runner")
        runner_module = importlib.import_module("evals.runner")
    except (ImportError, ModuleNotFoundError):
        typer.echo("Evaluation harness not yet installed (Phase 6)")
        raise typer.Exit(code=1) from None

    cfg = load_config(config)
    entrypoint: Any = None
    for name in ("run_evaluation", "run_eval", "run", "main"):
        candidate = getattr(runner_module, name, None)
        if callable(candidate):
            entrypoint = candidate
            break
    if entrypoint is None:
        typer.echo("Evaluation harness not yet installed (Phase 6)")
        raise typer.Exit(code=1)

    result = _call_eval_entrypoint(entrypoint, cfg, compare_baseline, output)
    if inspect.isawaitable(result):
        result = _run_sync(cast(Coroutine[Any, Any, Any], result))
    if isinstance(result, int) and result != 0:
        raise typer.Exit(code=result)
    if result is not None:
        typer.echo(str(result))


def _call_eval_entrypoint(
    fn: Any,
    cfg: EngineConfig,
    compare_baseline: bool,
    output: Path | None,
) -> Any:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn()
    kwargs: dict[str, Any] = {}
    for name in signature.parameters:
        if name == "compare_baseline":
            kwargs[name] = compare_baseline
        elif name in ("output", "output_path"):
            kwargs[name] = output
        elif name in ("config", "cfg"):
            kwargs[name] = cfg
    return fn(**kwargs)


if __name__ == "__main__":
    app()
