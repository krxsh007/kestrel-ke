"""Typer CLI entrypoint for Kestrel (``kestrel`` / ``ke``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import typer
import uvicorn

from daemon.api.app import create_app
from daemon.config import load_config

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
    uvicorn.run(create_app(cfg), host=bind_host, port=bind_port)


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


if __name__ == "__main__":
    app()
