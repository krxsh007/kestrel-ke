from __future__ import annotations

from pathlib import Path

import numpy as np

from daemon.agents.diff_applier import SandboxedDiffApplier, generate_unified_diff
from daemon.agents.workflows import GardenerWorkflows
from daemon.config import (
    DaemonConfig,
    EngineConfig,
    GardenerConfig,
    IngestionConfig,
    RetrievalConfig,
)
from daemon.ingestion.delta import DeltaIngestionEngine
from daemon.ingestion.sandbox import PathSandbox
from daemon.retrieval.embedder import DeterministicHashEmbedder
from daemon.retrieval.graph import KnowledgeGraph
from daemon.storage.db import DatabaseManager


async def test_surgical_section_diff_non_overlapping_rebase_and_post_apply_reindex(
    tmp_path: Path,
) -> None:
    watched = tmp_path / "vault"
    watched.mkdir()
    cfg = EngineConfig(
        daemon=DaemonConfig(db_path=tmp_path / "data" / "index.db", offline_only=True),
        ingestion=IngestionConfig(watched_dirs=[watched]),
        retrieval=RetrievalConfig(embedding_dim=24),
        gardener=GardenerConfig(enabled=True, min_confidence=0.75),
    )
    db = DatabaseManager(cfg.daemon.resolved_db_path, embedding_dim=24)
    await db.initialize()
    try:
        embedder = DeterministicHashEmbedder(embedding_dim=24)
        sandbox = PathSandbox([watched])
        graph = KnowledgeGraph()
        engine = DeltaIngestionEngine(db, sandbox, embedder, cfg, graph=graph)

        async def _post_apply_reindex(path: Path) -> None:
            await engine.ingest_file(path)

        applier = SandboxedDiffApplier(
            db,
            sandbox,
            backup_dir=tmp_path / "backups",
            allow_non_overlapping_rebase=True,
            on_file_applied=_post_apply_reindex,
        )

        # Build a multi-section document
        sec1 = "## Section 1: Networking\n\nIngress binds to loopback 127.0.0.1:8765.\n"
        sec2 = "## Section 2: Storage\n\nSQLite uses WAL mode with FTS5 triggers.\n"
        sec3 = "## Section 3: Routing\n\nCascade router enforces daily USD budget caps.\n"
        doc_path = watched / "architecture.md"
        original_text = f"# Architecture\n\n{sec1}\n{sec2}\n{sec3}"
        doc_path.write_text(original_text)
        await engine.ingest_file(doc_path)
        epoch_before = await db.get_corpus_epoch()

        # Stage a diff modifying ONLY Section 3
        updated_sec3 = (
            "## Section 3: Routing\n\n"
            "Cascade router enforces daily USD budget caps with REBASED_TOKEN_OK.\n"
        )
        target_text = f"# Architecture\n\n{sec1}\n{sec2}\n{updated_sec3}"
        diff_sec3 = generate_unified_diff(doc_path, original_text, target_text)
        staged = await applier.stage_diff(
            file_path=doc_path,
            unified_diff=diff_sec3,
            agent_type="mcp_client",
            rationale="Clarify Section 3 routing",
            confidence=0.95,
        )
        assert staged is not None

        # User concurrently edits Section 1 (inserting 3 extra lines at top of file!),
        # leaving Section 3 untouched.
        concurrent_sec1 = (
            "## Section 1: Networking\n\n"
            "Ingress binds to loopback 127.0.0.1:8765.\n"
            "TLS termination is strictly local.\n"
            "Bearer token uses 0600 permissions.\n"
        )
        user_concurrent_text = f"# Architecture\n\n{concurrent_sec1}\n{sec2}\n{sec3}"
        doc_path.write_text(user_concurrent_text)

        # Non-overlapping hunk rebase MUST succeed, preserving BOTH user's Section 1 edit
        # AND the staged Section 3 edit, AND post-apply sync MUST update SQLite immediately!
        apply_res = await applier.apply_diff(staged["diff_id"])
        assert apply_res.status == "APPROVED"
        assert apply_res.rebased is True

        final_disk = doc_path.read_text()
        assert "TLS termination is strictly local." in final_disk
        assert "REBASED_TOKEN_OK" in final_disk

        # Post-apply fast-path reindex updated FTS5 and bumped corpus_epoch automatically!
        assert await db.get_corpus_epoch() > epoch_before
        fts_hits = await db.fetch_all(
            "SELECT block_id FROM blocks_fts WHERE blocks_fts MATCH ?",
            ("REBASED_TOKEN_OK",),
        )
        assert len(fts_hits) == 1

        # Verify surgical section insertion places callout right after Section 1 (BEFORE Section 2)
        sec1_blk = await db.fetch_one(
            "SELECT char_end FROM blocks WHERE heading_path LIKE '%Section 1%'"
        )
        assert sec1_blk is not None
        surgical_diff = GardenerWorkflows._insert_at_block_span_diff(
            doc_path,
            int(sec1_blk["char_end"]),
            "> [IMPACTED]: Review loopback policy",
        )
        staged_surg = await applier.stage_diff(
            file_path=doc_path,
            unified_diff=surgical_diff,
            agent_type="blast_radius",
            rationale="Surgical placement test",
            confidence=0.90,
            conflict_class="IMPACTED",
        )
        assert staged_surg is not None
        res_surg = await applier.apply_diff(staged_surg["diff_id"])
        assert res_surg.status == "APPROVED"
        after_surgical = doc_path.read_text()
        assert after_surgical.index("[IMPACTED]") < after_surgical.index("## Section 2: Storage")
    finally:
        await db.close()


async def test_int8_quantized_vector_prefilter_exact_ranking_parity(tmp_path: Path) -> None:
    db = DatabaseManager(
        tmp_path / "int8.db",
        embedding_dim=32,
        force_numpy_fallback=True,
    )
    await db.initialize()
    try:
        rng = np.random.default_rng(42)
        now = "2026-02-01T00:00:00Z"

        raw_vecs = rng.normal(size=(80, 32)).astype(np.float32)
        raw_vecs /= np.linalg.norm(raw_vecs, axis=1, keepdims=True)

        def _seed(conn, vs) -> None:  # type: ignore[no-untyped-def]
            conn.execute(
                "INSERT INTO documents (doc_id, path, source_type, file_hash, title, "
                "created_at, updated_at) VALUES ('d1', '/v/bulk.md', 'markdown', 'fh', 'B', ?, ?)",
                (now, now),
            )
            for idx in range(80):
                bid = f"blk_{idx:03d}"
                conn.execute(
                    "INSERT INTO blocks (block_id, doc_id, heading_path, block_index, content, "
                    "block_hash, token_count, updated_at) VALUES (?, 'd1', 'H', ?, 'c', ?, 1, ?)",
                    (bid, idx, f"bh_{idx}", now),
                )
                vs.upsert_block_vector(bid, raw_vecs[idx])

        await db.run_write(_seed)

        int8_cnt = await db.fetch_one("SELECT COUNT(*) AS cnt FROM block_vectors_int8")
        assert int8_cnt is not None and int(int8_cnt["cnt"]) == 80

        # Querying with exact vector #17 must rank blk_017 #1 with cosine ~ 1.0
        allowed = {f"blk_{idx:03d}" for idx in range(60)}
        hits = db.vector_store.search_block_vectors(
            raw_vecs[17], top_k=5, allowed_block_ids=allowed
        )
        assert hits[0].item_id == "blk_017"
        assert hits[0].score > 0.999
    finally:
        await db.close()
