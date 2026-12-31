from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

import httpx
import numpy as np

from daemon.api.app import create_app
from daemon.config import DaemonConfig, EngineConfig, IngestionConfig, RetrievalConfig
from daemon.ingestion.delta import DeltaIngestionEngine
from daemon.ingestion.sandbox import PathSandbox
from daemon.retrieval.canonicalizer import VersionSafeCanonicalizer
from daemon.retrieval.embedder import DeterministicHashEmbedder
from daemon.retrieval.extractor import AsyncExtractionWorker, BiTemporalExtractor
from daemon.retrieval.graph import KnowledgeGraph
from daemon.retrieval.hybrid import HybridRetriever
from daemon.retrieval.pipeline import HybridRetrievalPipeline
from daemon.retrieval.reranker import LocalReranker
from daemon.storage.db import DatabaseManager


class ConstantVectorEmbedder:
    """Adversarial embedder returning identical vectors to test version-guard safety."""

    model_name = "constant-test"
    embedding_dim = 8

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        vec = np.ones((len(texts), self.embedding_dim), dtype=np.float32)
        vec /= np.linalg.norm(vec, axis=1, keepdims=True)
        return vec

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]


def _make_config(tmp_path: Path, watched: Path, *, embedding_dim: int = 32) -> EngineConfig:
    return EngineConfig(
        daemon=DaemonConfig(db_path=tmp_path / "data" / "index.db", offline_only=True),
        ingestion=IngestionConfig(watched_dirs=[watched]),
        retrieval=RetrievalConfig(embedding_dim=embedding_dim, default_top_k=5),
    )


async def test_version_safe_entity_canonicalization(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "canon.db", embedding_dim=8)
    await db.initialize()
    try:
        # Even with an adversarial embedder yielding cosine=1.0 for EVERY pair,
        # differing version/numeric tokens MUST NEVER merge!
        canonicalizer = VersionSafeCanonicalizer(db, ConstantVectorEmbedder())

        pg1 = await canonicalizer.resolve_or_create("Postgres", "Tool")
        pg2 = await canonicalizer.resolve_or_create("PostgreSQL", "Tool")
        assert pg1.entity_id == pg2.entity_id
        assert pg2.merged is True

        api_v1 = await canonicalizer.resolve_or_create("API v1", "Project")
        api_v2 = await canonicalizer.resolve_or_create("API v2", "Project")
        assert api_v1.entity_id != api_v2.entity_id
        assert api_v2.merged is False

        pg15 = await canonicalizer.resolve_or_create("Postgres 15", "Tool")
        pg16 = await canonicalizer.resolve_or_create("Postgres 16", "Tool")
        assert pg15.entity_id != pg16.entity_id
        assert pg15.entity_id != pg1.entity_id

        port_5k = await canonicalizer.resolve_or_create("Port 5000", "Concept")
        port_50k = await canonicalizer.resolve_or_create("Port 50000", "Concept")
        assert port_5k.entity_id != port_50k.entity_id
    finally:
        await db.close()


async def test_bitemporal_extractor_retries_and_logs_failures(tmp_path: Path) -> None:
    watched = tmp_path / "vault"
    watched.mkdir()
    cfg = _make_config(tmp_path, watched, embedding_dim=16)
    db = DatabaseManager(cfg.daemon.resolved_db_path, embedding_dim=16)
    await db.initialize()
    try:
        embedder = DeterministicHashEmbedder(embedding_dim=16)
        sandbox = PathSandbox([watched])
        engine = DeltaIngestionEngine(db, sandbox, embedder, cfg)

        note = watched / "decision.md"
        note.write_text("# Decision\n\nAuth Service depends on Redis Cache.\n")
        await engine.ingest_file(note)
        blk = await db.fetch_one("SELECT block_id FROM blocks LIMIT 1")
        assert blk is not None
        block_id = blk["block_id"]

        # Attempt 1 & 2 return garbage, attempt 3 returns valid JSON -> succeeds!
        attempts = {"count": 0}

        async def flaky_llm(_prompt: str) -> str:
            attempts["count"] += 1
            if attempts["count"] < 3:
                return "NOT VALID JSON {"
            return json.dumps(
                {
                    "entities": [
                        {"name": "Auth Service", "entity_type": "Project"},
                        {"name": "Redis Cache", "entity_type": "Tool"},
                    ],
                    "edges": [
                        {
                            "src": "Auth Service",
                            "dst": "Redis Cache",
                            "relation_type": "DEPENDS_ON",
                            "valid_from": "2026-01-15",
                            "authority_weight": 2.0,
                        }
                    ],
                }
            )

        canonicalizer = VersionSafeCanonicalizer(db, embedder)
        extractor = BiTemporalExtractor(cfg, llm_caller=flaky_llm, max_retries=2)
        worker = AsyncExtractionWorker(asyncio.Queue(), db, canonicalizer, extractor)

        persisted = await worker.process_block(block_id)
        assert attempts["count"] == 3
        assert persisted == 1
        assert await db.get_graph_epoch() >= 1

        # Now always-broken LLM logs cleanly to ingestion_errors without crashing
        async def broken_llm(_prompt: str) -> str:
            return "{broken"

        bad_worker = AsyncExtractionWorker(
            asyncio.Queue(),
            db,
            canonicalizer,
            BiTemporalExtractor(cfg, llm_caller=broken_llm, max_retries=2),
        )
        assert await bad_worker.process_block(block_id) == 0
        errs = await db.fetch_all("SELECT stage FROM ingestion_errors WHERE stage = 'extract'")
        assert len(errs) == 1
    finally:
        await db.close()


async def test_multihop_bitemporal_retrieval_and_supersession(tmp_path: Path) -> None:
    watched = tmp_path / "vault"
    watched.mkdir()
    cfg = _make_config(tmp_path, watched, embedding_dim=32)
    db = DatabaseManager(cfg.daemon.resolved_db_path, embedding_dim=32)
    await db.initialize()
    try:
        embedder = DeterministicHashEmbedder(embedding_dim=32)
        sandbox = PathSandbox([watched])
        engine = DeltaIngestionEngine(db, sandbox, embedder, cfg)

        f_auth = watched / "auth.md"
        f_auth.write_text("# Auth Gateway\n\nAuth Gateway delegates token signing to JWT Signer.\n")
        f_signer = watched / "signer.md"
        f_signer.write_text("# JWT Signer\n\nJWT Signer fetches private keys from HSM Keyring.\n")
        f_keyring = watched / "keyring.md"
        f_keyring.write_text(
            "# HSM Keyring\n\nCryptographic material uses ROTATE_90D_POLICY hardware modules.\n"
        )
        f_legacy = watched / "legacy.md"
        f_legacy.write_text("# Legacy Store\n\nDeprecated session table retired in 2025.\n")

        for f in (f_auth, f_signer, f_keyring, f_legacy):
            await engine.ingest_file(f)

        blocks = {
            Path(r["path"]).name: r["block_id"]
            for r in await db.fetch_all(
                "SELECT b.block_id, d.path FROM blocks b JOIN documents d ON b.doc_id = d.doc_id"
            )
        }

        now = "2026-01-01T00:00:00Z"

        def _seed_bitemporal_graph(conn, _vs) -> None:  # type: ignore[no-untyped-def]
            entities = [
                ("e_auth", "Auth Gateway", "Project"),
                ("e_jwt", "JWT Signer", "Tool"),
                ("e_hsm", "HSM Keyring", "Tool"),
                ("e_leg", "Legacy Session Store", "Tool"),
            ]
            for eid, name, etype in entities:
                conn.execute(
                    "INSERT INTO entities (entity_id, canonical_name, entity_type, updated_at) "
                    "VALUES (?, ?, ?, ?)",
                    (eid, name, etype, now),
                )
            edges = [
                # Active 2-hop chain: Auth Gateway -> JWT Signer -> HSM Keyring
                (
                    "ed_1",
                    "e_auth",
                    "e_jwt",
                    "DEPENDS_ON",
                    blocks["auth.md"],
                    2.0,
                    "2025-06-01",
                    None,
                    None,
                ),
                (
                    "ed_2",
                    "e_jwt",
                    "e_hsm",
                    "DEPENDS_ON",
                    blocks["signer.md"],
                    2.0,
                    "2025-06-01",
                    None,
                    None,
                ),
                (
                    "ed_3",
                    "e_hsm",
                    "e_hsm",
                    "REFERENCES",
                    blocks["keyring.md"],
                    1.0,
                    "2025-06-01",
                    None,
                    None,
                ),
                # Superseded historical edge
                (
                    "ed_old",
                    "e_auth",
                    "e_leg",
                    "DEPENDS_ON",
                    blocks["legacy.md"],
                    1.0,
                    "2024-01-01",
                    "2025-06-01",
                    "ed_1",
                ),
            ]
            for eid, s, d, rel, bid, aw, vf, vt, sup in edges:
                conn.execute(
                    "INSERT INTO edges (edge_id, src_entity_id, dst_entity_id, relation_type, "
                    "source_block_id, authority_weight, valid_from, valid_to, ingested_at, "
                    "superseded_by_edge_id, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (eid, s, d, rel, bid, aw, vf, vt, now, sup, now),
                )

        await db.run_write(_seed_bitemporal_graph)

        graph = KnowledgeGraph()
        await graph.load_from_db(db)

        # Active traversal excludes superseded legacy edge
        active_trav = graph.traverse_entity("Auth Gateway", hops=2, active_only=True)
        active_names = {e.canonical_name for e in active_trav.entities}
        assert {"Auth Gateway", "JWT Signer", "HSM Keyring"}.issubset(active_names)
        assert "Legacy Session Store" not in active_names

        # Historical time-travel as_of=2025-03-01 sees Legacy Session Store
        past_trav = graph.traverse_entity(
            "Auth Gateway", hops=1, active_only=True, as_of="2025-03-01"
        )
        assert "Legacy Session Store" in {e.canonical_name for e in past_trav.entities}

        # Non-active traversal returns superseded edge flagged is_superseded=True
        all_trav = graph.traverse_entity("Auth Gateway", hops=1, active_only=False)
        old_edges = [e for e in all_trav.edges if e.edge_id == "ed_old"]
        assert len(old_edges) == 1 and old_edges[0].is_superseded is True

        # End-to-end pipeline retrieves multi-hop keyring.md block with exact file#heading citation
        hybrid = HybridRetriever(db, embedder)
        reranker = LocalReranker(prefer_fallback=True)
        pipeline = HybridRetrievalPipeline(db, embedder, hybrid, reranker, graph, cfg)

        res = await pipeline.search("Auth Gateway token signing policy", mode="hybrid", max_hops=2)
        citations = [c.citation for c in res.chunks]
        assert any(c.endswith("keyring.md#HSM Keyring") for c in citations)
        assert res.elapsed_ms < 400.0
    finally:
        await db.close()


async def test_zero_llm_depends_on_blast_radius_under_20ms_and_cycle_safe(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "blast.db", embedding_dim=16)
    await db.initialize()
    try:
        now = "2026-01-01T00:00:00Z"

        def _seed_chain(conn, _vs) -> None:  # type: ignore[no-untyped-def]
            conn.execute(
                "INSERT INTO documents (doc_id, path, source_type, file_hash, title, "
                "created_at, updated_at) VALUES "
                "('d1', '/vault/auth.md', 'markdown', 'h1', 'Auth', ?, ?),"
                "('d2', '/vault/billing.md', 'markdown', 'h2', 'Billing', ?, ?),"
                "('d3', '/vault/checkout.md', 'markdown', 'h3', 'Checkout', ?, ?)",
                (now, now, now, now, now, now),
            )
            conn.execute(
                "INSERT INTO blocks (block_id, doc_id, heading_path, block_index, content, "
                "block_hash, token_count, updated_at) VALUES "
                "('b1', 'd1', 'Auth API', 0, 'depends on token schema', 'bh1', 4, ?),"
                "('b2', 'd2', 'Billing', 0, 'depends on auth api', 'bh2', 4, ?),"
                "('b3', 'd3', 'Checkout', 0, 'depends on billing', 'bh3', 3, ?)",
                (now, now, now),
            )
            # Core 4-node chain + 40 background nodes for realistic perf measurement
            nodes = [
                ("e_schema", "Token Schema", "Decision"),
                ("e_auth", "Auth API", "Project"),
                ("e_bill", "Billing Service", "Project"),
                ("e_ui", "Checkout UI", "Project"),
            ] + [(f"e_bg_{i}", f"Service {i}", "Project") for i in range(40)]
            for eid, name, etype in nodes:
                conn.execute(
                    "INSERT INTO entities (entity_id, canonical_name, entity_type, updated_at) "
                    "VALUES (?, ?, ?, ?)",
                    (eid, name, etype, now),
                )
            # src DEPENDS_ON dst -> changes to dst impact src!
            deps = [
                ("ed1", "e_auth", "e_schema", "DEPENDS_ON", "b1"),
                ("ed2", "e_bill", "e_auth", "DEPENDS_ON", "b2"),
                ("ed3", "e_ui", "e_bill", "DEPENDS_ON", "b3"),
                # Add a cycle back from schema -> ui? No, test cycle between bill <-> ui
                ("ed_cyc", "e_bill", "e_ui", "DEPENDS_ON", "b2"),
                # Non-DEPENDS_ON edge should NOT propagate blast radius
                ("ed_ref", "e_bg_0", "e_schema", "REFERENCES", "b1"),
            ]
            for eid, s, d, rel, bid in deps:
                conn.execute(
                    "INSERT INTO edges (edge_id, src_entity_id, dst_entity_id, relation_type, "
                    "source_block_id, ingested_at, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (eid, s, d, rel, bid, now, now),
                )

        await db.run_write(_seed_chain)

        graph = KnowledgeGraph()
        await graph.load_from_db(db)

        impact = graph.analyze_impact("Token Schema", max_hops=3)
        assert impact.llm_calls == 0
        assert impact.elapsed_ms < 20.0
        by_name = {n.canonical_name: n.hop_distance for n in impact.impacted_nodes}
        assert by_name == {
            "Auth API": 1,
            "Billing Service": 2,
            "Checkout UI": 3,
        }
        assert set(impact.impacted_files) == {
            "/vault/auth.md",
            "/vault/billing.md",
            "/vault/checkout.md",
        }
        assert ["Token Schema", "Auth API", "Billing Service", "Checkout UI"] in impact.chains
    finally:
        await db.close()


async def test_hybrid_exact_lexical_and_rrf_entropy(tmp_path: Path) -> None:
    watched = tmp_path / "vault"
    watched.mkdir()
    cfg = _make_config(tmp_path, watched, embedding_dim=32)
    db = DatabaseManager(cfg.daemon.resolved_db_path, embedding_dim=32)
    await db.initialize()
    try:
        embedder = DeterministicHashEmbedder(embedding_dim=32)
        sandbox = PathSandbox([watched])
        engine = DeltaIngestionEngine(db, sandbox, embedder, cfg)

        (watched / "wal.md").write_text(
            "# SQLite Errors\n\nError code ERR_WAL_CHECKPOINT_712 indicates busy writer.\n"
        )
        (watched / "notes.md").write_text(
            "# Cooking\n\nBoil pasta in salted water for nine minutes.\n"
        )
        await engine.reindex_all()

        graph = KnowledgeGraph()
        await graph.load_from_db(db)
        pipeline = HybridRetrievalPipeline(
            db,
            embedder,
            HybridRetriever(db, embedder),
            LocalReranker(prefer_fallback=True),
            graph,
            cfg,
        )

        # Query with special characters + exact error code never crashes FTS5 and ranks wal.md #1
        res = await pipeline.search('How to fix "ERR_WAL_CHECKPOINT_712" (SQLite)?', top_k=2)
        assert res.chunks
        assert res.chunks[0].file_path.endswith("wal.md")
        assert 0.0 <= res.rrf_entropy <= 1.0
        assert res.rerank_margin >= 0.0
    finally:
        await db.close()


async def test_phase2_rest_endpoints_query_entity_and_impact(tmp_path: Path) -> None:
    watched = tmp_path / "vault"
    watched.mkdir()
    note = watched / "service.md"
    note.write_text("# Payments\n\nPayments Service relies on Auth Token v2.\n")

    cfg = _make_config(tmp_path, watched, embedding_dim=16)
    app = create_app(cfg, embedder=DeterministicHashEmbedder(embedding_dim=16))

    async with app.router.lifespan_context(app):
        token = app.state.api_token
        headers = {"Authorization": f"Bearer {token}"}
        db: DatabaseManager = app.state.db
        graph: KnowledgeGraph = app.state.graph

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8765"
        ) as client:
            ing = await client.post("/ingest", json={"file_path": str(note)}, headers=headers)
            assert ing.status_code == 200
            blk = await db.fetch_one("SELECT block_id FROM blocks LIMIT 1")
            assert blk is not None

            now = "2026-01-01T00:00:00Z"

            def _seed(conn, _vs) -> None:  # type: ignore[no-untyped-def]
                conn.execute(
                    "INSERT INTO entities (entity_id, canonical_name, entity_type, updated_at) "
                    "VALUES ('e_pay', 'Payments Service', 'Project', ?), "
                    "('e_tok', 'Auth Token v2', 'Decision', ?)",
                    (now, now),
                )
                conn.execute(
                    "INSERT INTO edges (edge_id, src_entity_id, dst_entity_id, relation_type, "
                    "source_block_id, ingested_at, created_at) "
                    "VALUES ('ed_p', 'e_pay', 'e_tok', 'DEPENDS_ON', ?, ?, ?)",
                    (blk["block_id"], now, now),
                )

            await db.run_write(_seed)
            await graph.load_from_db(db)

            q = await client.post(
                "/query",
                json={"query": "Payments Service Auth Token v2", "mode": "hybrid"},
                headers=headers,
            )
            assert q.status_code == 200
            assert q.json()["chunks"][0]["file_path"].endswith("service.md")

            ent = await client.get("/graph/entity/Auth Token v2", headers=headers)
            assert ent.status_code == 200
            assert ent.json()["root_entity"]["canonical_name"] == "Auth Token v2"

            imp = await client.get("/graph/impact/Auth Token v2", headers=headers)
            assert imp.status_code == 200
            imp_body = imp.json()
            assert imp_body["llm_calls"] == 0
            assert [n["canonical_name"] for n in imp_body["impacted_nodes"]] == [
                "Payments Service"
            ]

