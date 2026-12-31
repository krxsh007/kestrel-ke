from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from daemon.agents.diff_applier import SandboxedDiffApplier, generate_unified_diff
from daemon.agents.scheduler import IdleGardenerScheduler
from daemon.agents.workflows import GardenerWorkflows
from daemon.api.app import create_app
from daemon.api.events import EventBus
from daemon.config import (
    DaemonConfig,
    EngineConfig,
    GardenerConfig,
    IngestionConfig,
    RetrievalConfig,
)
from daemon.ingestion.delta import DeltaIngestionEngine
from daemon.ingestion.sandbox import PathSandbox, SecurityError
from daemon.retrieval.embedder import DeterministicHashEmbedder
from daemon.retrieval.graph import KnowledgeGraph
from daemon.storage.db import DatabaseManager


def _make_config(
    tmp_path: Path,
    watched: Path,
    *,
    idle_minutes: int = 10,
    stale_task_days: int = 14,
) -> EngineConfig:
    return EngineConfig(
        daemon=DaemonConfig(db_path=tmp_path / "data" / "index.db", offline_only=True),
        ingestion=IngestionConfig(watched_dirs=[watched]),
        retrieval=RetrievalConfig(embedding_dim=32),
        gardener=GardenerConfig(
            enabled=True,
            idle_minutes=idle_minutes,
            min_confidence=0.75,
            stale_task_days=stale_task_days,
        ),
    )


async def test_atomic_diff_applier_conflict_detection_backup_and_sandbox_guard(
    tmp_path: Path,
) -> None:
    watched = tmp_path / "vault"
    outside = tmp_path / "outside"
    watched.mkdir()
    outside.mkdir()

    note = watched / "design.md"
    orig = "# Design\n\nUse SQLite WAL.\n"
    note.write_text(orig)

    outside_file = outside / "escape.md"
    outside_file.write_text("# Outside\n")

    cfg = _make_config(tmp_path, watched)
    db = DatabaseManager(cfg.daemon.resolved_db_path, embedding_dim=32)
    await db.initialize()
    try:
        sandbox = PathSandbox([watched])
        backup_dir = tmp_path / "backups"
        applier = SandboxedDiffApplier(db, sandbox, backup_dir=backup_dir)

        # 1. Path escape rejected on staging
        escape_diff = generate_unified_diff(outside_file, "# Outside\n", "# Hacked\n")
        with pytest.raises(SecurityError):
            await applier.stage_diff(
                file_path=outside_file,
                unified_diff=escape_diff,
                agent_type="mcp_client",
                rationale="Escape attempt",
                confidence=0.95,
            )

        # 2. Valid diff applies atomically with .bak backup
        updated = "# Design\n\nUse SQLite WAL with sqlite-vec.\n"
        diff_ok = generate_unified_diff(note, orig, updated)
        staged_ok = await applier.stage_diff(
            file_path=note,
            unified_diff=diff_ok,
            agent_type="link_suggester",
            rationale="Add sqlite-vec detail",
            confidence=0.90,
        )
        assert staged_ok is not None
        res_ok = await applier.apply_diff(staged_ok["diff_id"])
        assert res_ok.status == "APPROVED"
        assert note.read_text() == updated
        assert res_ok.backup_path is not None
        backup_content = await asyncio.to_thread(Path(res_ok.backup_path).read_text)
        assert backup_content == orig

        # 3. Concurrent edit before approval triggers CONFLICT with zero corruption!
        diff_stale = generate_unified_diff(
            note, updated, "# Design\n\nUse SQLite WAL with sqlite-vec and FTS5.\n"
        )
        staged_stale = await applier.stage_diff(
            file_path=note,
            unified_diff=diff_stale,
            agent_type="stale_task",
            rationale="Stale update",
            confidence=0.85,
        )
        assert staged_stale is not None

        # User edits the file concurrently before approving
        user_edit = "# Design\n\nUser manually rewrote this file!\n"
        note.write_text(user_edit)

        res_conflict = await applier.apply_diff(staged_stale["diff_id"])
        assert res_conflict.status == "CONFLICT"
        assert note.read_text() == user_edit  # 0 corrupted writes!

        row = await applier.get_diff(staged_stale["diff_id"])
        assert row is not None and row["status"] == "CONFLICT"

        # 4. Rejected diffs are never re-proposed identically
        diff_rej = generate_unified_diff(
            note, user_edit, user_edit + "\n> Related: [[Other]]\n"
        )
        staged_rej = await applier.stage_diff(
            file_path=note,
            unified_diff=diff_rej,
            agent_type="link_suggester",
            rationale="Link",
            confidence=0.88,
        )
        assert staged_rej is not None
        await applier.reject_diff(staged_rej["diff_id"])
        reproposed = await applier.stage_diff(
            file_path=note,
            unified_diff=diff_rej,
            agent_type="link_suggester",
            rationale="Link again",
            confidence=0.88,
        )
        assert reproposed is None
    finally:
        await db.close()


async def test_bitemporal_supersession_vs_conflict_and_blast_radius_and_stale_tasks(
    tmp_path: Path,
) -> None:
    watched = tmp_path / "vault"
    watched.mkdir()
    cfg = _make_config(tmp_path, watched, stale_task_days=14)
    db = DatabaseManager(cfg.daemon.resolved_db_path, embedding_dim=32)
    await db.initialize()
    try:
        embedder = DeterministicHashEmbedder(embedding_dim=32)
        sandbox = PathSandbox([watched])
        engine = DeltaIngestionEngine(db, sandbox, embedder, cfg)

        # Case A: Chronological Supersession (2025-01-10 -> 2026-01-10, newer >= authority)
        f_old = watched / "cache_2025.md"
        f_old.write_text(
            "---\ntitle: Cache Policy 2025\ndate: 2025-01-10\n---\n\n"
            "# Cache Policy\n\nUse Memcached for session caching.\n\n"
            "- [ ] Benchmark cache eviction thresholds\n"
        )
        f_new = watched / "cache_2026.md"
        f_new.write_text(
            "---\ntitle: Cache Policy 2026\ndate: 2026-01-10\n---\n\n"
            "# Cache Policy\n\nReplace Memcached with Redis instead of Memcached for sessions.\n"
        )

        # Case B: Concurrent Conflict (same date 2026-02-01) + Downstream DEPENDS_ON note
        f_conf_a = watched / "auth_plan_a.md"
        f_conf_a.write_text(
            "---\ntitle: Auth Plan A\ndate: 2026-02-01\n---\n\n"
            "# Auth Strategy\n\nAuth Token must use HS256 symmetric signatures.\n"
        )
        f_conf_b = watched / "auth_plan_b.md"
        f_conf_b.write_text(
            "---\ntitle: Auth Plan B\ndate: 2026-02-01\n---\n\n"
            "# Auth Strategy\n\nDo not use HS256; Auth Token must use Ed25519 instead of HS256.\n"
        )
        f_downstream = watched / "billing_service.md"
        f_downstream.write_text(
            "---\ntitle: Billing Service\ndate: 2026-02-01\n---\n\n"
            "# Billing\n\nBilling Service validates requests using Auth Token.\n"
        )

        for f in (f_old, f_new, f_conf_a, f_conf_b, f_downstream):
            await engine.ingest_file(f)

        blocks = {
            Path(r["path"]).name: r["block_id"]
            for r in await db.fetch_all(
                "SELECT b.block_id, d.path FROM blocks b JOIN documents d ON b.doc_id = d.doc_id"
            )
        }

        now_iso = "2026-02-01T00:00:00Z"

        def _seed(conn, _vs) -> None:  # type: ignore[no-untyped-def]
            ents = [
                ("e_cache", "Session Cache", "Decision"),
                ("e_mem", "Memcached", "Tool"),
                ("e_red", "Redis", "Tool"),
                ("e_auth", "Auth Token", "Decision"),
                ("e_bill", "Billing Service", "Project"),
            ]
            for eid, name, etype in ents:
                conn.execute(
                    "INSERT INTO entities (entity_id, canonical_name, entity_type, updated_at) "
                    "VALUES (?, ?, ?, ?)",
                    (eid, name, etype, now_iso),
                )
            edges = [
                # Cache 2025 vs 2026 (chronological supersession)
                (
                    "ed_cache_old",
                    "e_cache",
                    "e_mem",
                    "DEPENDS_ON",
                    blocks["cache_2025.md"],
                    1.0,
                    "2025-01-10",
                ),
                (
                    "ed_cache_new",
                    "e_cache",
                    "e_red",
                    "DEPENDS_ON",
                    blocks["cache_2026.md"],
                    2.0,
                    "2026-01-10",
                ),
                # Auth Token concurrent conflict on 2026-02-01
                (
                    "ed_auth_a",
                    "e_auth",
                    "e_auth",
                    "REFERENCES",
                    blocks["auth_plan_a.md"],
                    1.0,
                    "2026-02-01",
                ),
                (
                    "ed_auth_b",
                    "e_auth",
                    "e_auth",
                    "CONTRADICTS",
                    blocks["auth_plan_b.md"],
                    1.0,
                    "2026-02-01",
                ),
                # Downstream Billing Service DEPENDS_ON Auth Token
                (
                    "ed_bill_dep",
                    "e_bill",
                    "e_auth",
                    "DEPENDS_ON",
                    blocks["billing_service.md"],
                    1.0,
                    "2026-02-01",
                ),
            ]
            for eid, s, d, rel, bid, aw, vf in edges:
                conn.execute(
                    "INSERT INTO edges (edge_id, src_entity_id, dst_entity_id, relation_type, "
                    "source_block_id, authority_weight, valid_from, ingested_at, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (eid, s, d, rel, bid, aw, vf, now_iso, now_iso),
                )

        await db.run_write(_seed)
        graph = KnowledgeGraph()
        await graph.load_from_db(db)

        bus = EventBus()
        applier = SandboxedDiffApplier(db, sandbox, backup_dir=tmp_path / "bak", event_bus=bus)
        workflows = GardenerWorkflows(db, graph, applier, cfg, event_bus=bus)

        # Run contradiction detector + blast-radius + stale task auditor
        contradiction_diffs = await workflows.run_contradiction_detector()
        stale_diffs = await workflows.run_stale_task_auditor(
            now=datetime(2026, 2, 15, tzinfo=UTC)
        )

        # 1. Newer authoritative cache decision marked older edge SUPERSEDED
        old_edge = await db.fetch_one(
            "SELECT valid_to, superseded_by_edge_id FROM edges WHERE edge_id = 'ed_cache_old'"
        )
        assert old_edge is not None and old_edge["valid_to"] is not None

        classes = {d["conflict_class"] for d in contradiction_diffs}
        assert "SUPERSEDED" in classes
        assert "CONFLICT" in classes
        assert "IMPACTED" in classes

        # Downstream billing_service.md received an IMPACTED diff via zero-LLM DEPENDS_ON!
        impacted_files = {
            Path(d["file_path"]).name
            for d in contradiction_diffs
            if d["conflict_class"] == "IMPACTED"
        }
        assert "billing_service.md" in impacted_files

        # 2. Stale task from 2025-01-10 detected cleanly (> 14 days old)
        assert any(Path(d["file_path"]).name == "cache_2025.md" for d in stale_diffs)

        # 3. Scheduler yields immediately when query_active_event is set!
        q_event = asyncio.Event()
        q_event.set()
        scheduler = IdleGardenerScheduler(
            workflows,
            cfg,
            query_active_event=q_event,
            last_activity_fn=lambda: time.monotonic() - (timedelta(minutes=30).total_seconds()),
        )
        assert await scheduler.run_cycle_if_idle() is None
    finally:
        await db.close()


async def test_phase5_diffs_rest_endpoints_list_apply_and_reject(tmp_path: Path) -> None:
    watched = tmp_path / "vault"
    watched.mkdir()
    note = watched / "note.md"
    orig = "# Note\n\nInitial line.\n"
    note.write_text(orig)

    cfg = _make_config(tmp_path, watched)
    app = create_app(cfg, embedder=DeterministicHashEmbedder(embedding_dim=32))

    async with app.router.lifespan_context(app):
        token = app.state.api_token
        headers = {"Authorization": f"Bearer {token}"}
        applier: SandboxedDiffApplier = app.state.diff_applier

        d1 = await applier.stage_diff(
            file_path=note,
            unified_diff=generate_unified_diff(note, orig, "# Note\n\nPatched line.\n"),
            agent_type="mcp_client",
            rationale="Update line",
            confidence=0.95,
        )
        d2 = await applier.stage_diff(
            file_path=note,
            unified_diff=generate_unified_diff(note, orig, "# Note\n\nRejected line.\n"),
            agent_type="link_suggester",
            rationale="Skip this",
            confidence=0.80,
        )
        assert d1 is not None and d2 is not None

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8765"
        ) as client:
            listed = await client.get("/diffs?status=PENDING", headers=headers)
            assert listed.status_code == 200
            assert len(listed.json()["diffs"]) == 2

            applied = await client.post(f"/diffs/{d1['diff_id']}/apply", headers=headers)
            assert applied.status_code == 200
            assert applied.json()["status"] == "APPROVED"
            assert "Patched line." in note.read_text()

            rejected = await client.post(f"/diffs/{d2['diff_id']}/reject", headers=headers)
            assert rejected.status_code == 200
            assert rejected.json()["status"] == "REJECTED"
