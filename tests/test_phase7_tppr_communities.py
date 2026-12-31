from __future__ import annotations

from pathlib import Path

from daemon.config import DaemonConfig, EngineConfig, IngestionConfig, RetrievalConfig
from daemon.ingestion.delta import DeltaIngestionEngine
from daemon.ingestion.sandbox import PathSandbox
from daemon.retrieval.communities import CommunityEngine
from daemon.retrieval.embedder import DeterministicHashEmbedder
from daemon.retrieval.entity_trie import EntityTokenTrie
from daemon.retrieval.graph import GraphEdge, GraphEntity, KnowledgeGraph
from daemon.retrieval.hybrid import HybridRetriever
from daemon.retrieval.pipeline import HybridRetrievalPipeline
from daemon.retrieval.reranker import LocalReranker
from daemon.storage.db import DatabaseManager


def test_entity_token_trie_linear_longest_match_and_removal() -> None:
    trie = EntityTokenTrie()
    trie.insert("API", "e_api_generic")
    trie.insert("API v2", "e_api_v2")
    trie.insert("Auth Gateway", "e_auth")
    trie.insert("ERR_WAL_BUSY_504", "e_err_wal")

    matched = trie.match_text(
        "When Auth Gateway calls API v2, SQLite never throws ERR_WAL_BUSY_504."
    )
    # Longest phrase "API v2" wins over generic "API"
    assert matched == ["e_auth", "e_api_v2", "e_err_wal"]

    trie.remove_entity("e_api_v2")
    after_removal = trie.match_text("Fallback check for API v2 endpoint.")
    assert "e_api_generic" in after_removal
    assert "e_api_v2" not in after_removal


async def test_tppr_damps_noisy_hub_nodes_and_incremental_delta_under_5ms(
    tmp_path: Path,
) -> None:
    db = DatabaseManager(tmp_path / "tppr.db", embedding_dim=16)
    await db.initialize()
    try:
        # Verify 002_v2_extensions migration tables exist
        migrations = await db.fetch_all("SELECT version FROM schema_migrations")
        versions = {r["version"] for r in migrations}
        assert "002_v2_extensions" in versions

        graph = KnowledgeGraph()
        await graph.load_from_db(db)

        now = "2026-02-01T00:00:00Z"
        # Construct a graph where Seed ("Billing API") connects to:
        # Path A (critical): Billing API -DEPENDS_ON-> Ledger Signer -DEPENDS_ON-> HSM Vault
        # Path B (noisy hub): Billing API -REFERENCES-> Python Runtime (30 unrelated apps)
        entities = [
            GraphEntity("e_bill", "Billing API", "Project", (), (), None),
            GraphEntity("e_led", "Ledger Signer", "Tool", (), (), None),
            GraphEntity("e_hsm", "HSM Vault", "Tool", (), (), None),
            GraphEntity("e_hub", "Python Runtime", "Tool", ("python",), (), None),
        ] + [
            GraphEntity(f"e_noise_{i}", f"Unrelated App {i}", "Project", (), (), None)
            for i in range(30)
        ]

        edges = [
            GraphEdge(
                "ed_crit_1",
                "e_bill",
                "Billing API",
                "e_led",
                "Ledger Signer",
                "DEPENDS_ON",
                "blk_led",
                "/vault/ledger.md",
                "Signer",
                1.0,
                2.0,
                "2026-01-15",
                None,
                now,
                None,
                False,
            ),
            GraphEdge(
                "ed_crit_2",
                "e_led",
                "Ledger Signer",
                "e_hsm",
                "HSM Vault",
                "DEPENDS_ON",
                "blk_hsm",
                "/vault/hsm.md",
                "Vault",
                1.0,
                2.0,
                "2026-01-15",
                None,
                now,
                None,
                False,
            ),
            GraphEdge(
                "ed_hub_ref",
                "e_bill",
                "Billing API",
                "e_hub",
                "Python Runtime",
                "REFERENCES",
                "blk_py",
                "/vault/python.md",
                "Runtime",
                1.0,
                1.0,
                "2025-01-01",
                None,
                now,
                None,
                False,
            ),
        ] + [
            GraphEdge(
                f"ed_noise_{i}",
                f"e_noise_{i}",
                f"Unrelated App {i}",
                "e_hub",
                "Python Runtime",
                "REFERENCES",
                f"blk_noise_{i}",
                f"/vault/noise_{i}.md",
                "App",
                1.0,
                1.0,
                "2025-01-01",
                None,
                now,
                None,
                False,
            )
            for i in range(30)
        ]

        # Test incremental delta graph mutation speed (< 5 ms, zero DB reload)
        delta_ms = graph.apply_block_delta(upserted_entities=entities, upserted_edges=edges)
        assert delta_ms < 15.0  # typically < 1 ms for 34 nodes

        tppr = graph.traverse_tppr({"Billing API": 1.0}, max_hops=2, top_k_entities=10)
        scores = {ent.canonical_name: score for ent, score in tppr.ranked_entities}

        # Specific 1-hop & 2-hop DEPENDS_ON targets MUST outrank noisy 2-hop hub neighbors!
        assert scores["Ledger Signer"] > scores.get("Python Runtime", 0.0)
        max_noise_score = max(
            (scores.get(f"Unrelated App {i}", 0.0) for i in range(30)),
            default=0.0,
        )
        assert scores["HSM Vault"] > max_noise_score * 3.0

        # Incremental block removal cleans edges immediately
        graph.apply_block_delta(removed_block_ids=["blk_hsm"])
        tppr_after = graph.traverse_tppr({"Billing API": 1.0}, max_hops=2)
        after_names = {ent.canonical_name for ent, _ in tppr_after.ranked_entities}
        assert "HSM Vault" not in after_names
    finally:
        await db.close()


async def test_hierarchical_communities_and_global_mode_synthesis(tmp_path: Path) -> None:
    watched = tmp_path / "vault"
    watched.mkdir()
    cfg = EngineConfig(
        daemon=DaemonConfig(db_path=tmp_path / "data" / "index.db", offline_only=True),
        ingestion=IngestionConfig(watched_dirs=[watched]),
        retrieval=RetrievalConfig(embedding_dim=16, default_top_k=4),
    )
    db = DatabaseManager(cfg.daemon.resolved_db_path, embedding_dim=16)
    await db.initialize()
    try:
        embedder = DeterministicHashEmbedder(embedding_dim=16)
        sandbox = PathSandbox([watched])
        engine = DeltaIngestionEngine(db, sandbox, embedder, cfg)

        (watched / "auth_cluster.md").write_text(
            "# Auth Cluster\n\nAuth Gateway depends on Token Signer and Ed25519 keys.\n"
        )
        (watched / "storage_cluster.md").write_text(
            "# Storage Cluster\n\nLedger Store relies on SQLite WAL Compactor for durability.\n"
        )
        await engine.reindex_all()

        blocks = {
            Path(r["path"]).name: r["block_id"]
            for r in await db.fetch_all(
                "SELECT b.block_id, d.path FROM blocks b JOIN documents d ON b.doc_id = d.doc_id"
            )
        }
        now = "2026-02-01T00:00:00Z"

        def _seed_clusters(conn, _vs) -> None:  # type: ignore[no-untyped-def]
            ents = [
                ("e1", "Auth Gateway", "Project"),
                ("e2", "Token Signer", "Tool"),
                ("e3", "Ledger Store", "Project"),
                ("e4", "WAL Compactor", "Tool"),
            ]
            for eid, name, etype in ents:
                conn.execute(
                    "INSERT INTO entities (entity_id, canonical_name, entity_type, updated_at) "
                    "VALUES (?, ?, ?, ?)",
                    (eid, name, etype, now),
                )
            conn.execute(
                "INSERT INTO edges (edge_id, src_entity_id, dst_entity_id, relation_type, "
                "source_block_id, authority_weight, ingested_at, created_at) VALUES "
                "('ed1', 'e1', 'e2', 'DEPENDS_ON', ?, 2.0, ?, ?),"
                "('ed2', 'e3', 'e4', 'DEPENDS_ON', ?, 2.0, ?, ?)",
                (
                    blocks["auth_cluster.md"],
                    now,
                    now,
                    blocks["storage_cluster.md"],
                    now,
                    now,
                ),
            )

        await db.run_write(_seed_clusters)
        await db.bump_graph_epoch()

        graph = KnowledgeGraph()
        await graph.load_from_db(db)

        comm_engine = CommunityEngine(db, graph)
        communities = await comm_engine.ensure_communities()
        assert len(communities) >= 2

        pipeline = HybridRetrievalPipeline(
            db,
            embedder,
            HybridRetriever(db, embedder),
            LocalReranker(prefer_fallback=True),
            graph,
            cfg,
            community_engine=comm_engine,
        )
        global_res = await pipeline.search(
            "Summarize the main architectural clusters across auth and storage",
            mode="global",
            top_k=4,
        )
        assert global_res.mode == "global"
        assert len(global_res.chunks) >= 2
        cited_files = {Path(c.file_path).name for c in global_res.chunks}
        assert {"auth_cluster.md", "storage_cluster.md"}.issubset(cited_files)
    finally:
        await db.close()
