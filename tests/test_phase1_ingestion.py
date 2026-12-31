from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path

import httpx
import numpy as np
import pymupdf
import pytest

from daemon.api.app import create_app
from daemon.config import DaemonConfig, EngineConfig, IngestionConfig, RetrievalConfig
from daemon.ingestion.delta import DeltaIngestionEngine
from daemon.ingestion.sandbox import PathSandbox, SecurityError
from daemon.ingestion.watcher import DebouncedVaultWatcher
from daemon.retrieval.embedder import (
    DeterministicHashEmbedder,
    EmbeddingDimensionMismatchError,
    LocalEmbedder,
)
from daemon.storage.db import DatabaseManager


class CountingEmbedder:
    """Wrapper around DeterministicHashEmbedder that tracks exact call counts and batch sizes."""

    def __init__(self, embedding_dim: int = 32) -> None:
        self._inner = DeterministicHashEmbedder(embedding_dim=embedding_dim)
        self.model_name = self._inner.model_name
        self.embedding_dim = embedding_dim
        self.batch_sizes: list[int] = []

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        self.batch_sizes.append(len(texts))
        return self._inner.embed_texts(texts)

    def embed_query(self, query: str) -> np.ndarray:
        return self._inner.embed_query(query)


def _make_config(
    tmp_path: Path,
    watched: Path,
    *,
    private: Path | None = None,
    confidential: Path | None = None,
    embedding_dim: int = 32,
    debounce_ms: int = 100,
) -> EngineConfig:
    return EngineConfig(
        daemon=DaemonConfig(
            db_path=tmp_path / "data" / "index.db",
            offline_only=True,
        ),
        ingestion=IngestionConfig(
            watched_dirs=[watched],
            private_dirs=[private] if private else [],
            confidential_dirs=[confidential] if confidential else [],
            debounce_ms=debounce_ms,
        ),
        retrieval=RetrievalConfig(embedding_dim=embedding_dim),
    )


async def test_delta_edit_1_of_20_sections_reembeds_strictly_1_block_under_500ms(
    tmp_path: Path,
) -> None:
    watched = tmp_path / "vault"
    watched.mkdir()
    cfg = _make_config(tmp_path, watched, embedding_dim=32)

    db = DatabaseManager(cfg.daemon.resolved_db_path, embedding_dim=32)
    await db.initialize()
    try:
        sandbox = PathSandbox(watched_dirs=[watched])
        embedder = CountingEmbedder(embedding_dim=32)
        queue: asyncio.Queue[str] = asyncio.Queue()
        engine = DeltaIngestionEngine(db, sandbox, embedder, cfg, extraction_queue=queue)

        sections = [
            f"## Section {i}\n\nParagraph content for topic {i} with token SEC_{i:02d}.\n"
            for i in range(1, 21)
        ]
        note = watched / "spec.md"
        note.write_text("# Architecture Spec\n\n" + "\n".join(sections))

        r1 = await engine.ingest_file(note)
        assert r1.status == "indexed"
        assert r1.blocks_total == 20
        assert r1.blocks_embedded == 20
        assert r1.corpus_epoch == 1
        assert embedder.batch_sizes == [20]

        before_blocks = await db.fetch_all(
            "SELECT block_id, heading_path, block_hash FROM blocks ORDER BY block_index"
        )
        before_by_heading = {b["heading_path"]: b["block_id"] for b in before_blocks}
        # Drain initial extraction queue
        initial_queued = []
        while not queue.empty():
            initial_queued.append(queue.get_nowait())
        assert len(initial_queued) == 20

        # Edit ONLY Section 13
        sections[12] = "## Section 13\n\nUpdated consensus quorum timeout to 250ms (SEC_13_NEW).\n"
        note.write_text("# Architecture Spec\n\n" + "\n".join(sections))

        r2 = await engine.ingest_file(note)
        assert r2.status == "indexed"
        assert r2.blocks_total == 20
        assert r2.blocks_embedded == 1
        assert r2.blocks_unchanged == 19
        assert r2.blocks_deleted == 1
        assert r2.elapsed_ms < 500.0
        assert r2.corpus_epoch == 2
        assert embedder.batch_sizes == [20, 1]

        # Strictly 1 new block queued for async graph extraction
        delta_queued = []
        while not queue.empty():
            delta_queued.append(queue.get_nowait())
        assert len(delta_queued) == 1

        # Unchanged 19 blocks retained their exact block_ids
        after_blocks = await db.fetch_all(
            "SELECT block_id, heading_path FROM blocks ORDER BY block_index"
        )
        after_by_heading = {b["heading_path"]: b["block_id"] for b in after_blocks}
        unchanged_matches = sum(
            1 for h, bid in before_by_heading.items() if after_by_heading.get(h) == bid
        )
        assert unchanged_matches == 19

        # Re-ingesting without changes embeds 0 blocks and does not bump corpus_epoch
        r3 = await engine.ingest_file(note)
        assert r3.status == "unchanged"
        assert r3.blocks_embedded == 0
        assert r3.corpus_epoch == 2
        assert embedder.batch_sizes == [20, 1]
    finally:
        await db.close()


async def test_delete_file_gc_removes_blocks_fts_vectors_edges_and_orphan_entities(
    tmp_path: Path,
) -> None:
    watched = tmp_path / "vault"
    watched.mkdir()
    cfg = _make_config(tmp_path, watched, embedding_dim=16)

    db = DatabaseManager(cfg.daemon.resolved_db_path, embedding_dim=16)
    await db.initialize()
    try:
        sandbox = PathSandbox(watched_dirs=[watched])
        embedder = CountingEmbedder(embedding_dim=16)
        engine = DeltaIngestionEngine(db, sandbox, embedder, cfg)

        note = watched / "ephemeral.md"
        note.write_text("# Cache\n\nUses UNIQUE_CACHE_TOKEN_991 with Redis.\n")
        res = await engine.ingest_file(note)
        assert res.blocks_embedded == 1

        blk = await db.fetch_one("SELECT block_id FROM blocks LIMIT 1")
        assert blk is not None
        block_id = blk["block_id"]

        # Seed entities + edge pointing to this block
        now = "2026-01-01T00:00:00Z"

        def _seed_graph(conn, _vs) -> None:  # type: ignore[no-untyped-def]
            conn.execute(
                "INSERT INTO entities (entity_id, canonical_name, entity_type, updated_at) "
                "VALUES ('e1', 'cache', 'Concept', ?), ('e2', 'redis', 'Tool', ?)",
                (now, now),
            )
            conn.execute(
                "INSERT INTO edges (edge_id, src_entity_id, dst_entity_id, relation_type, "
                "source_block_id, ingested_at, created_at) "
                "VALUES ('ed1', 'e1', 'e2', 'DEPENDS_ON', ?, ?, ?)",
                (block_id, now, now),
            )

        await db.run_write(_seed_graph)

        # Delete file and verify complete garbage collection
        note.unlink()
        deleted = await engine.delete_file(note)
        assert deleted is True

        counts = await db.get_counts()
        assert counts["documents"] == 0
        assert counts["blocks"] == 0
        assert counts["edges"] == 0
        assert counts["entities"] == 0  # degree-0 orphans purged

        fts_hits = await db.fetch_all(
            "SELECT block_id FROM blocks_fts WHERE blocks_fts MATCH ?",
            ("UNIQUE_CACHE_TOKEN_991",),
        )
        assert fts_hits == []

        vec_hits = db.vector_store.search_block_vectors(
            embedder.embed_query("UNIQUE_CACHE_TOKEN_991"), top_k=5
        )
        assert vec_hits == []
        assert await db.get_graph_epoch() >= 1
    finally:
        await db.close()


async def test_corrupt_pdf_logs_error_and_valid_pdf_indexes(tmp_path: Path) -> None:
    watched = tmp_path / "vault"
    watched.mkdir()
    cfg = _make_config(tmp_path, watched, embedding_dim=16)

    db = DatabaseManager(cfg.daemon.resolved_db_path, embedding_dim=16)
    await db.initialize()
    try:
        sandbox = PathSandbox(watched_dirs=[watched])
        embedder = CountingEmbedder(embedding_dim=16)
        engine = DeltaIngestionEngine(db, sandbox, embedder, cfg)

        # 1. Corrupt PDF logs cleanly to ingestion_errors without raising
        bad_pdf = watched / "corrupt.pdf"
        bad_pdf.write_bytes(b"%PDF-1.4\nTHIS_IS_CORRUPTED_BINARY_GARBAGE")

        bad_res = await engine.ingest_file(bad_pdf)
        assert bad_res.status == "error"
        errors = await db.fetch_all("SELECT file_path, stage FROM ingestion_errors")
        assert len(errors) == 1
        assert errors[0]["stage"] == "parse"
        assert str(bad_pdf.resolve()) == errors[0]["file_path"]

        # 2. Valid 2-page PDF parses and indexes cleanly
        good_pdf = watched / "paper.pdf"
        pdf_doc = pymupdf.open()
        p1 = pdf_doc.new_page()
        p1.insert_text((72, 72), "Bi-Temporal GraphRAG Architecture PDF_MARKER_ALPHA")
        p2 = pdf_doc.new_page()
        p2.insert_text((72, 72), "Split-Trust Pseudonymization PDF_MARKER_BETA")
        pdf_doc.save(str(good_pdf))
        pdf_doc.close()

        good_res = await engine.ingest_file(good_pdf)
        assert good_res.status == "indexed"
        assert good_res.blocks_embedded >= 2
        hits = await db.fetch_all(
            "SELECT block_id FROM blocks_fts WHERE blocks_fts MATCH ?",
            ("PDF_MARKER_BETA",),
        )
        assert len(hits) == 1
    finally:
        await db.close()


async def test_privacy_levels_frontmatter_and_web_clip_and_sandbox_escape(tmp_path: Path) -> None:
    watched = tmp_path / "vault"
    private = watched / "Private"
    conf = watched / "Work"
    outside = tmp_path / "outside"
    for d in (watched, private, conf, outside):
        d.mkdir(parents=True)

    cfg = _make_config(tmp_path, watched, private=private, confidential=conf, embedding_dim=16)
    db = DatabaseManager(cfg.daemon.resolved_db_path, embedding_dim=16)
    await db.initialize()
    try:
        sandbox = PathSandbox([watched], private_dirs=[private], confidential_dirs=[conf])
        embedder = CountingEmbedder(embedding_dim=16)
        engine = DeltaIngestionEngine(db, sandbox, embedder, cfg)

        # Inline #local-only tag overrides standard directory
        tagged_private = watched / "tagged.md"
        tagged_private.write_text(
            "---\ntitle: Secret Decision\ndate: 2026-02-10\ntags: [local-only]\n---\n\n"
            "# Plan\n\nLinks to [[Core Architecture]] and stays #local-only.\n"
        )
        await engine.ingest_file(tagged_private)

        # Confidential folder
        work_note = conf / "roadmap.md"
        work_note.write_text("# Q3 Roadmap\n\nConfidential project metrics.\n")
        await engine.ingest_file(work_note)

        # Web clip strips scripts/HTML
        clip_res = await engine.ingest_web_clip(
            title="RFC Clip",
            content="<html><script>alert(1)</script><body><h1>RFC</h1><p>CLIP_OK_77</p></body></html>",
            source_url="https://example.com/rfc",
            tags=["rfc"],
        )
        assert clip_res.status == "indexed"

        docs = {
            r["path"]: r
            for r in await db.fetch_all(
                "SELECT path, privacy_level, is_local_only, doc_timestamp FROM documents"
            )
        }
        assert docs[str(tagged_private.resolve())]["privacy_level"] == "local_only"
        assert docs[str(tagged_private.resolve())]["is_local_only"] == 1
        assert str(docs[str(tagged_private.resolve())]["doc_timestamp"]).startswith("2026-02-10")
        assert docs[str(work_note.resolve())]["privacy_level"] == "confidential"
        assert docs[str(work_note.resolve())]["is_local_only"] == 0

        clip_hits = await db.fetch_all(
            "SELECT content FROM blocks WHERE doc_id = ?", (clip_res.doc_id,)
        )
        assert any(
            "CLIP_OK_77" in r["content"] and "alert(1)" not in r["content"] for r in clip_hits
        )

        # Outside file rejected by sandbox
        outsider = outside / "leak.md"
        outsider.write_text("# Nope\n")
        with pytest.raises(SecurityError):
            await engine.ingest_file(outsider)
    finally:
        await db.close()


async def test_debounced_watcher_collapses_rapid_writes_and_ignores_git(tmp_path: Path) -> None:
    watched = tmp_path / "vault"
    git_dir = watched / ".git"
    git_dir.mkdir(parents=True)

    cfg = _make_config(tmp_path, watched, embedding_dim=16, debounce_ms=80)
    db = DatabaseManager(cfg.daemon.resolved_db_path, embedding_dim=16)
    await db.initialize()
    try:
        sandbox = PathSandbox([watched])
        embedder = CountingEmbedder(embedding_dim=16)
        engine = DeltaIngestionEngine(db, sandbox, embedder, cfg)
        watcher = DebouncedVaultWatcher(engine, cfg, loop=asyncio.get_running_loop())
        watcher.start()
        try:
            # Rapidly write 4 times within 20ms
            live = watched / "live.md"
            for i in range(4):
                live.write_text(f"# Live\n\nRevision {i} WATCHER_FINAL_TOKEN.\n")
                await asyncio.sleep(0.005)
            # Also write inside .git/ which must be ignored
            (git_dir / "ignored.md").write_text("# Ignored\n\nShould never index.\n")

            # Wait for debounce + indexing
            deadline = asyncio.get_running_loop().time() + 3.0
            while asyncio.get_running_loop().time() < deadline:
                rows = await db.fetch_all("SELECT path FROM documents")
                if rows:
                    break
                await asyncio.sleep(0.05)

            rows = await db.fetch_all("SELECT path FROM documents")
            assert [r["path"] for r in rows] == [str(live.resolve())]
            # Rapid saves collapsed into at most 1-2 sync batches (not 4)
            assert len(embedder.batch_sizes) <= 2
        finally:
            await watcher.stop()
    finally:
        await db.close()


async def test_embedding_dimension_mismatch_detected(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "dim.db", embedding_dim=384)
    await db.initialize()
    try:
        wrong_embedder = LocalEmbedder(
            model_name="BAAI/bge-base-en-v1.5",
            embedding_dim=768,
            prefer_fallback=True,
        )
        with pytest.raises(EmbeddingDimensionMismatchError):
            await wrong_embedder.validate_against_db(db)
    finally:
        await db.close()


async def test_post_ingest_api_enforces_sandbox_and_ingests_clips(tmp_path: Path) -> None:
    watched = tmp_path / "vault"
    outside = tmp_path / "outside"
    watched.mkdir()
    outside.mkdir()
    inside_note = watched / "api.md"
    inside_note.write_text("# API\n\nEndpoint POST /ingest works.\n")
    outside_note = outside / "escape.md"
    outside_note.write_text("# Escape\n")

    cfg = _make_config(tmp_path, watched, embedding_dim=16)
    app = create_app(cfg, embedder=CountingEmbedder(embedding_dim=16))

    async with app.router.lifespan_context(app):
        token = app.state.api_token
        headers = {"Authorization": f"Bearer {token}"}
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8765"
        ) as client:
            ok = await client.post("/ingest", json={"file_path": str(inside_note)}, headers=headers)
            assert ok.status_code == 200
            assert ok.json()["blocks_embedded"] == 1

            blocked = await client.post(
                "/ingest", json={"file_path": str(outside_note)}, headers=headers
            )
            assert blocked.status_code == 403

            clip = await client.post(
                "/ingest",
                json={"title": "Clip", "content": "# Clip\n\nSaved from browser."},
                headers=headers,
            )
            assert clip.status_code == 200
            assert clip.json()["status"] == "indexed"

