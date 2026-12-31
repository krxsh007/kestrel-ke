from __future__ import annotations

import asyncio
import os
import stat
from pathlib import Path

import httpx
import numpy as np
import pytest

from daemon.api.app import create_app
from daemon.config import DaemonConfig, EngineConfig, IngestionConfig, RetrievalConfig, load_config
from daemon.ingestion.sandbox import PathSandbox, SecurityError
from daemon.storage.db import DatabaseManager


def test_path_sandbox_blocks_traversal_symlinks_and_null_bytes(tmp_path: Path) -> None:
    watched = tmp_path / "vault"
    private = watched / "Private"
    confidential = watched / "Work"
    outside = tmp_path / "outside"
    for d in (watched, private, confidential, outside):
        d.mkdir(parents=True)

    valid_note = watched / "arch.md"
    valid_note.write_text("# Arch\n")
    priv_note = private / "secrets.md"
    priv_note.write_text("# Private\n")
    conf_note = confidential / "roadmap.md"
    conf_note.write_text("# Roadmap\n")
    outside_secret = outside / "passwd.txt"
    outside_secret.write_text("secret")

    # Symlink file and symlink directory escaping the sandbox
    sym_file = watched / "escape.md"
    sym_file.symlink_to(outside_secret)
    sym_dir = watched / "escape_dir"
    sym_dir.symlink_to(outside)

    sandbox = PathSandbox(
        watched_dirs=[watched],
        private_dirs=[private],
        confidential_dirs=[confidential],
    )

    assert sandbox.validate_path(valid_note, must_exist=True) == valid_note.resolve()
    assert sandbox.classify_privacy(valid_note) == "standard"
    assert sandbox.classify_privacy(priv_note) == "local_only"
    assert sandbox.classify_privacy(conf_note) == "confidential"

    # Non-existent file inside watched dir is allowed when must_exist=False
    future_note = watched / "subdir" / "new.md"
    assert sandbox.validate_path(future_note, must_exist=False) == future_note.resolve()

    # Path traversal via ..
    with pytest.raises(SecurityError):
        sandbox.validate_path(watched / ".." / "outside" / "passwd.txt")

    # Symlink file escape
    with pytest.raises(SecurityError):
        sandbox.validate_path(sym_file)

    # Symlink dir escape (including non-existent child inside symlinked dir)
    with pytest.raises(SecurityError):
        sandbox.validate_path(sym_dir / "nonexistent.md")

    # Null byte injection
    with pytest.raises(SecurityError):
        sandbox.validate_path(f"{watched}/arch.md\x00.txt")

    # Empty watched_dirs denies everything
    empty_sandbox = PathSandbox(watched_dirs=[])
    with pytest.raises(SecurityError):
        empty_sandbox.validate_path(valid_note)


async def test_sqlite_wal_fts5_triggers_and_concurrent_writes(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "kestrel.db", embedding_dim=4)
    await db.initialize()
    try:
        journal = await db.fetch_one("PRAGMA journal_mode")
        fk = await db.fetch_one("PRAGMA foreign_keys")
        assert journal is not None and str(next(iter(journal.values()))).lower() == "wal"
        assert fk is not None and int(next(iter(fk.values()))) == 1

        now = "2026-01-01T00:00:00Z"
        await db.execute_write(
            """
            INSERT INTO documents (
                doc_id, path, source_type, file_hash, title, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            ("doc1", "/vault/test.md", "markdown", "h1", "Test", now, now),
        )
        await db.execute_write(
            """
            INSERT INTO blocks (
                block_id, doc_id, heading_path, block_index,
                content, block_hash, token_count, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("blk1", "doc1", "Errors", 0, "Encountered ERR_QUORUM_409 during write", "bh1", 6, now),
        )

        # Insert trigger populated blocks_fts
        hits = await db.fetch_all(
            "SELECT block_id FROM blocks_fts WHERE blocks_fts MATCH ?",
            ("ERR_QUORUM_409",),
        )
        assert [r["block_id"] for r in hits] == ["blk1"]

        # Update trigger replaces old tokens in blocks_fts
        await db.execute_write(
            "UPDATE blocks SET content = ? WHERE block_id = ?",
            ("Resolved via ERR_RAFT_503 leader switch", "blk1"),
        )
        old_hits = await db.fetch_all(
            "SELECT block_id FROM blocks_fts WHERE blocks_fts MATCH ?",
            ("ERR_QUORUM_409",),
        )
        new_hits = await db.fetch_all(
            "SELECT block_id FROM blocks_fts WHERE blocks_fts MATCH ?",
            ("ERR_RAFT_503",),
        )
        assert old_hits == []
        assert [r["block_id"] for r in new_hits] == ["blk1"]

        # Delete trigger cleans up blocks_fts
        await db.execute_write("DELETE FROM blocks WHERE block_id = ?", ("blk1",))
        after_delete = await db.fetch_all(
            "SELECT block_id FROM blocks_fts WHERE blocks_fts MATCH ?",
            ("ERR_RAFT_503",),
        )
        assert after_delete == []

        # 30 concurrent writes through single writer queue without database-is-locked
        epochs = await asyncio.gather(*(db.bump_corpus_epoch() for _ in range(30)))
        assert sorted(epochs) == list(range(1, 31))
        assert await db.get_corpus_epoch() == 30
    finally:
        await db.close()


@pytest.mark.parametrize("force_numpy", [False, True])
async def test_vector_store_cosine_search_and_fallback(tmp_path: Path, force_numpy: bool) -> None:
    db = DatabaseManager(
        tmp_path / f"vec_{force_numpy}.db",
        embedding_dim=4,
        force_numpy_fallback=force_numpy,
    )
    await db.initialize()
    try:
        if force_numpy:
            assert db.vector_backend == "numpy"
        else:
            assert db.vector_backend in ("sqlite-vec", "numpy")

        now = "2026-01-01T00:00:00Z"

        def _seed(conn, vs) -> None:  # type: ignore[no-untyped-def]
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, path, source_type, file_hash, title, created_at, updated_at
                )
                VALUES ('d1', '/v/a.md', 'markdown', 'fh', 'A', ?, ?)
                """,
                (now, now),
            )
            for bid in ("b_match", "b_orth", "b_partial"):
                conn.execute(
                    """
                    INSERT INTO blocks (
                        block_id, doc_id, heading_path, block_index,
                        content, block_hash, token_count, updated_at
                    )
                    VALUES (?, 'd1', 'H', 0, 'c', ?, 1, ?)
                    """,
                    (bid, f"h_{bid}", now),
                )
            vs.upsert_block_vector("b_match", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
            vs.upsert_block_vector("b_orth", np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
            vs.upsert_block_vector("b_partial", np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float32))

        await db.run_write(_seed)

        results = db.vector_store.search_block_vectors([1.0, 0.0, 0.0, 0.0], top_k=3)
        assert [r.item_id for r in results] == ["b_match", "b_partial", "b_orth"]
        assert results[0].score == pytest.approx(1.0, abs=1e-4)
        assert results[1].score == pytest.approx(0.8, abs=1e-4)
        assert results[2].score == pytest.approx(0.0, abs=1e-4)

        # Delete removes vector from search
        await db.run_write(lambda _c, vs: vs.delete_block_vector("b_match"))
        after_del = db.vector_store.search_block_vectors([1.0, 0.0, 0.0, 0.0], top_k=3)
        assert [r.item_id for r in after_del] == ["b_partial", "b_orth"]
    finally:
        await db.close()


async def test_fastapi_health_bearer_auth_and_token_permissions(tmp_path: Path) -> None:
    watched = tmp_path / "vault"
    watched.mkdir()
    db_path = tmp_path / "data" / "index.db"
    token_path = tmp_path / "data" / "api_token"

    cfg = EngineConfig(
        daemon=DaemonConfig(
            db_path=db_path,
            token_path=token_path,
            offline_only=True,
        ),
        ingestion=IngestionConfig(watched_dirs=[watched]),
        retrieval=RetrievalConfig(embedding_dim=4),
    )
    app = create_app(cfg)

    async with app.router.lifespan_context(app):
        assert token_path.exists()
        if os.name == "posix":
            mode = stat.S_IMODE(token_path.stat().st_mode)
            assert mode == 0o600
        token = token_path.read_text().strip()
        assert len(token) == 64  # 256-bit hex

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8765"
        ) as client:
            # /health is unauthenticated
            health = await client.get("/health")
            assert health.status_code == 200
            body = health.json()
            assert body["status"] == "ok"
            assert body["db_status"] == "ok"
            assert body["corpus_epoch"] == 0

            # /stats enforces bearer auth
            assert (await client.get("/stats")).status_code == 401
            assert (
                await client.get("/stats", headers={"Authorization": "Bearer wrong-token"})
            ).status_code == 401

            ok_stats = await client.get("/stats", headers={"Authorization": f"Bearer {token}"})
            assert ok_stats.status_code == 200
            assert ok_stats.json()["corpus_epoch"] == 0


def test_config_hardware_profiles_and_example_toml(tmp_path: Path) -> None:
    example_cfg = load_config(Path("config.example.toml"))
    assert example_cfg.daemon.port == 8765
    assert example_cfg.retrieval.embedding_dim == 384

    high_toml = tmp_path / "high.toml"
    high_toml.write_text('[retrieval]\nhardware_profile = "apple_silicon_high"\n')
    high_cfg = load_config(high_toml)
    assert high_cfg.retrieval.embedding_dim == 768
    assert high_cfg.retrieval.embedding_model == "BAAI/bge-base-en-v1.5"
    assert high_cfg.retrieval.reranker_model == "BAAI/bge-reranker-base"
