from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from clients.cli.main import app as cli_app
from daemon.api.app import create_app
from daemon.config import DaemonConfig, EngineConfig, IngestionConfig, RetrievalConfig
from daemon.ingestion.delta import DeltaIngestionEngine
from daemon.ingestion.sandbox import PathSandbox
from daemon.mcp_server.server import KestrelMCPRuntime, create_mcp_server
from daemon.retrieval.embedder import DeterministicHashEmbedder
from daemon.retrieval.graph import KnowledgeGraph
from daemon.retrieval.hybrid import HybridRetriever
from daemon.retrieval.pipeline import HybridRetrievalPipeline
from daemon.retrieval.reranker import LocalReranker
from daemon.storage.db import DatabaseManager


def _extract_tool_json(result: object) -> dict[str, object]:
    """Normalize MCPServer.call_tool return value across tuple / CallToolResult shapes."""
    if isinstance(result, tuple):
        # (content_blocks, structured_dict) in some mcp 2.x helpers
        if len(result) == 2 and isinstance(result[1], dict):
            return result[1]
        blocks = result[0]
    elif hasattr(result, "structuredContent") and isinstance(result.structuredContent, dict):
        return result.structuredContent
    elif hasattr(result, "content"):
        blocks = result.content
    elif isinstance(result, list):
        blocks = result
    elif isinstance(result, dict):
        return result
    else:
        raise AssertionError(f"Unexpected call_tool result type: {type(result)}: {result!r}")

    for item in blocks:
        text = getattr(item, "text", None)
        if isinstance(text, str):
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
    raise AssertionError(f"No JSON text block found in tool result: {result!r}")


def _extract_resource_json(result: object) -> dict[str, object]:
    """Normalize MCPServer.read_resource return value."""
    if isinstance(result, str):
        return json.loads(result)  # type: ignore[no-any-return]
    if hasattr(result, "contents"):
        items = result.contents
    elif isinstance(result, (list, tuple)):
        items = result
    else:
        items = [result]
    for item in items:
        for attr in ("content", "text"):
            val = getattr(item, attr, None)
            if isinstance(val, str):
                return json.loads(val)  # type: ignore[no-any-return]
    raise AssertionError(f"No JSON payload found in resource result: {result!r}")


def _make_config(tmp_path: Path, watched: Path) -> EngineConfig:
    return EngineConfig(
        daemon=DaemonConfig(db_path=tmp_path / "data" / "index.db", offline_only=True),
        ingestion=IngestionConfig(watched_dirs=[watched]),
        retrieval=RetrievalConfig(embedding_dim=16, default_top_k=5),
    )


async def _build_runtime(tmp_path: Path, watched: Path) -> KestrelMCPRuntime:
    cfg = _make_config(tmp_path, watched)
    db = DatabaseManager(cfg.daemon.resolved_db_path, embedding_dim=16)
    await db.initialize()
    sandbox = PathSandbox([watched])
    embedder = DeterministicHashEmbedder(embedding_dim=16)
    engine = DeltaIngestionEngine(db, sandbox, embedder, cfg)
    graph = KnowledgeGraph()
    await graph.load_from_db(db)
    pipeline = HybridRetrievalPipeline(
        db=db,
        embedder=embedder,
        hybrid_retriever=HybridRetriever(db, embedder),
        reranker=LocalReranker(prefer_fallback=True),
        graph=graph,
        config=cfg,
    )
    return KestrelMCPRuntime(
        config=cfg,
        db=db,
        sandbox=sandbox,
        embedder=embedder,
        ingestion_engine=engine,
        graph=graph,
        pipeline=pipeline,
    )


async def test_mcp_all_six_tools_two_resources_and_sandbox_enforcement(tmp_path: Path) -> None:
    watched = tmp_path / "vault"
    outside = tmp_path / "outside"
    watched.mkdir()
    outside.mkdir()

    note = watched / "gateway.md"
    note.write_text("# API Gateway\n\nGateway uses TOKEN_SIGNER_V2 for JWT verification.\n")
    secret_outside = outside / "secret.md"
    secret_outside.write_text("# Top Secret\n\nDo not leak.\n")

    runtime = await _build_runtime(tmp_path, watched)
    try:
        await runtime.ingestion_engine.ingest_file(note)
        blk = await runtime.db.fetch_one("SELECT block_id FROM blocks LIMIT 1")
        assert blk is not None

        now = "2026-01-01T00:00:00Z"

        def _seed_graph(conn, _vs) -> None:  # type: ignore[no-untyped-def]
            conn.execute(
                "INSERT INTO entities (entity_id, canonical_name, entity_type, updated_at) "
                "VALUES ('e_gw', 'API Gateway', 'Project', ?), "
                "('e_ts', 'Token Signer', 'Tool', ?)",
                (now, now),
            )
            conn.execute(
                "INSERT INTO edges (edge_id, src_entity_id, dst_entity_id, relation_type, "
                "source_block_id, ingested_at, created_at) "
                "VALUES ('ed1', 'e_gw', 'e_ts', 'DEPENDS_ON', ?, ?, ?)",
                (blk["block_id"], now, now),
            )

        await runtime.db.run_write(_seed_graph)
        await runtime.graph.load_from_db(runtime.db)

        server = create_mcp_server(runtime)

        # Verify all 6 tools and 2 resources are registered
        tools = await server.list_tools()
        tool_names = {t.name for t in tools}
        assert {
            "search_knowledge",
            "traverse_entity",
            "get_source_block",
            "ingest_content",
            "propose_note_edit",
            "analyze_impact",
        }.issubset(tool_names)

        resources = await server.list_resources()
        resource_uris = {str(r.uri) for r in resources}
        assert "knowledge://graph/summary" in resource_uris
        assert "knowledge://diffs/pending" in resource_uris

        # 1. search_knowledge
        s_out = _extract_tool_json(
            await server.call_tool("search_knowledge", {"query": "TOKEN_SIGNER_V2", "top_k": 3})
        )
        chunks = s_out["chunks"]
        assert isinstance(chunks, list) and len(chunks) >= 1
        assert str(chunks[0]["file_path"]).endswith("gateway.md")

        # 2. traverse_entity
        t_out = _extract_tool_json(
            await server.call_tool("traverse_entity", {"entity_name": "Token Signer", "hops": 1})
        )
        assert isinstance(t_out["root_entity"], dict)
        assert t_out["root_entity"]["canonical_name"] == "Token Signer"

        # 3. analyze_impact (zero-LLM DEPENDS_ON blast radius)
        imp_out = _extract_tool_json(
            await server.call_tool("analyze_impact", {"entity_or_block_id": "Token Signer"})
        )
        assert imp_out["llm_calls"] == 0
        impacted = imp_out["impacted_nodes"]
        assert isinstance(impacted, list) and impacted[0]["canonical_name"] == "API Gateway"

        # 4. get_source_block inside sandbox succeeds; outside sandbox is blocked!
        blk_out = _extract_tool_json(
            await server.call_tool("get_source_block", {"file_path": str(note)})
        )
        assert isinstance(blk_out["blocks"], list) and len(blk_out["blocks"]) == 1

        with pytest.raises(Exception):  # noqa: B017
            await server.call_tool("get_source_block", {"file_path": str(secret_outside)})

        # 5. ingest_content
        ing_out = _extract_tool_json(
            await server.call_tool(
                "ingest_content",
                {"title": "MCP Clip", "content": "# Clip\n\nMCP_INGESTED_OK", "tags": ["mcp"]},
            )
        )
        assert ing_out["status"] == "indexed"

        # 6. propose_note_edit stages diff without modifying file; blocks outside sandbox!
        original_text = note.read_text()
        diff_text = "--- a/gateway.md\n+++ b/gateway.md\n@@ -1 +1 @@\n-# API Gateway\n+# Gateway\n"
        prop_out = _extract_tool_json(
            await server.call_tool(
                "propose_note_edit",
                {
                    "file_path": str(note),
                    "unified_diff": diff_text,
                    "rationale": "Clarify heading",
                },
            )
        )
        assert prop_out["status"] == "PENDING"
        assert note.read_text() == original_text  # source file untouched!

        with pytest.raises(Exception):  # noqa: B017
            await server.call_tool(
                "propose_note_edit",
                {
                    "file_path": str(secret_outside),
                    "unified_diff": diff_text,
                    "rationale": "Escape attempt",
                },
            )

        # Verify both MCP resources return live DB state
        graph_summary = _extract_resource_json(
            await server.read_resource("knowledge://graph/summary")
        )
        assert graph_summary["corpus_epoch"] >= 1
        assert graph_summary["graph_summary"]["node_count"] == 2

        pending_diffs = _extract_resource_json(
            await server.read_resource("knowledge://diffs/pending")
        )
        assert pending_diffs["pending_count"] == 1
    finally:
        await runtime.close()


async def test_streamable_http_mcp_mounted_on_fastapi_and_cli_direct_commands(
    tmp_path: Path,
) -> None:
    watched = tmp_path / "vault"
    watched.mkdir()
    note = watched / "cli_note.md"
    note.write_text("# CLI Verification\n\nUnique token CLI_QUERY_MARKER_42.\n")

    cfg_file = tmp_path / "config.toml"
    db_path = tmp_path / "data" / "index.db"
    cfg_file.write_text(
        f'[daemon]\ndb_path = "{db_path}"\noffline_only = true\n'
        f'[ingestion]\nwatched_dirs = ["{watched}"]\n'
        f'[retrieval]\nembedding_dim = 16\n'
    )

    # Test Typer CLI end-to-end in --direct mode
    runner = CliRunner()
    res_ingest = runner.invoke(
        cli_app, ["ingest", str(note), "--config", str(cfg_file), "--direct"]
    )
    assert res_ingest.exit_code == 0, res_ingest.output

    res_query = runner.invoke(
        cli_app,
        ["query", "CLI_QUERY_MARKER_42", "--config", str(cfg_file), "--direct", "--json"],
    )
    assert res_query.exit_code == 0, res_query.output
    assert "cli_note.md" in res_query.output

    res_stats = runner.invoke(cli_app, ["stats", "--config", str(cfg_file), "--direct", "--json"])
    assert res_stats.exit_code == 0, res_stats.output

    # Verify Streamable HTTP MCP mount responds to JSON-RPC initialize on FastAPI /mcp
    cfg = _make_config(tmp_path, watched)
    app = create_app(cfg, embedder=DeterministicHashEmbedder(embedding_dim=16))
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8765"
        ) as client:
            init_resp = await client.post(
                "/mcp",
                headers={
                    "Accept": "application/json, text/event-stream",
                    "Content-Type": "application/json",
                },
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {},
                        "clientInfo": {"name": "pytest", "version": "1.0"},
                    },
                },
            )
            assert init_resp.status_code == 200
            assert "kestrel-ke" in init_resp.text
