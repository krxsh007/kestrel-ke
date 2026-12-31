from __future__ import annotations

from pathlib import Path

from daemon.retrieval.embedder import DeterministicHashEmbedder
from daemon.retrieval.graph import GraphEdge
from daemon.retrieval.pipeline import RetrievedChunk
from daemon.routing.cache import EpochSafeSemanticCache
from daemon.routing.split_trust import SplitTrustProcessor
from daemon.storage.db import DatabaseManager


def _make_chunk(
    content: str,
    *,
    file_path: str = "/vault/Work/incident.md",
    privacy_level: str = "confidential",
) -> RetrievedChunk:
    return RetrievedChunk(
        block_id="b_conf_1",
        doc_id="d_conf_1",
        file_path=file_path,
        heading_path="Incident Notes",
        citation=f"{file_path}#Incident Notes",
        content=content,
        block_hash="bh_conf_1",
        score=0.90,
        source="hybrid",
        privacy_level=privacy_level,
        is_local_only=(privacy_level == "local_only"),
        doc_timestamp="2026-02-15",
    )


async def test_scoped_semantic_cache_prevents_temporal_privacy_and_mode_collisions_with_lru(
    tmp_path: Path,
) -> None:
    db = DatabaseManager(tmp_path / "cache_v2.db", embedding_dim=16)
    await db.initialize()
    try:
        embedder = DeterministicHashEmbedder(embedding_dim=16)
        now = "2026-02-01T00:00:00Z"
        await db.execute_write(
            "INSERT INTO documents (doc_id, path, source_type, file_hash, title, "
            "created_at, updated_at) VALUES ('d1', '/v/a.md', 'markdown', 'fh1', 'A', ?, ?)",
            (now, now),
        )
        await db.execute_write(
            "INSERT INTO blocks (block_id, doc_id, heading_path, block_index, content, "
            "block_hash, token_count, updated_at) VALUES ('b1', 'd1', 'H', 0, 'x', 'bh1', 1, ?)",
            (now,),
        )

        cache = EpochSafeSemanticCache(db, embedder, max_entries=3)
        q = "What is the active session cache backend?"

        # Store a historical as_of=2025-03-01 answer
        await cache.store(
            q,
            {"answer": "Memcached (2025)"},
            cited_block_hashes=["bh1"],
            as_of="2025-03-01",
            mode="hybrid",
        )

        # Current-time lookup (as_of=None) MUST NOT hit the 2025 historical cache entry!
        miss_current = await cache.lookup(q, as_of=None, mode="hybrid")
        assert miss_current.hit is False

        # Historical lookup with matching as_of=2025-03-01 DOES hit!
        hit_2025 = await cache.lookup(q, as_of="2025-03-01", mode="hybrid")
        assert hit_2025.hit is True
        assert hit_2025.response == {"answer": "Memcached (2025)"}

        # Store a #local-only answer under default scope, then verify exclude_local_only misses!
        q_priv = "Where are the emergency recovery keys stored?"
        await cache.store(
            q_priv,
            {"answer": "Hardware safe #local-only"},
            cited_block_hashes=["bh1"],
            privacy_level="local_only",
        )
        blocked_hit = await cache.lookup(
            q_priv,
            filters={"exclude_local_only": True},
            allow_local_only=False,
        )
        assert blocked_hit.hit is False

        # Verify bounded LRU eviction enforces max_entries=3
        for idx in range(5):
            await cache.store(
                f"Distinct LRU test query number {idx} with unique token Q_{idx}",
                {"answer": f"A_{idx}"},
                cited_block_hashes=["bh1"],
            )
        row_count = await db.fetch_one("SELECT COUNT(*) AS cnt FROM semantic_cache")
        assert row_count is not None and int(row_count["cnt"]) <= 3
    finally:
        await db.close()


def test_split_trust_v2_zero_wait_ner_hmac_sessions_and_topology_risk() -> None:
    processor = SplitTrustProcessor()

    # Zero-wait: entities=() (async LLM extraction hasn't run yet!), yet prose contains
    # unextracted codenames, orgs, ticket IDs, internal hosts/IPs, and @handles!
    raw_text = (
        "Project Nightfall with Vektor Labs tracked in ENG-4821 on "
        "auth-db.prod.internal (10.42.8.19) assigned to @krish_dev."
    )
    chunk = _make_chunk(raw_text)

    # Turn 1 in session "sess-alpha"
    b1 = processor.pseudonymize(
        "Status of Project Nightfall and ENG-4821?",
        [chunk],
        entities=(),
        session_id="sess-alpha",
    )
    outbound_1 = b1.outbound_text()
    for secret_term in (
        "Project Nightfall",
        "Vektor Labs",
        "ENG-4821",
        "auth-db.prod.internal",
        "10.42.8.19",
        "@krish_dev",
    ):
        assert secret_term not in outbound_1, f"Leaked unextracted term: {secret_term}"

    gate_ok = processor.evaluate_leakage_gate(b1)
    assert gate_ok.passed is True

    # Turn 2 in the SAME session "sess-alpha" reuses the exact same pseudonym token!
    t1_token = b1.pseudonym_map.original_to_token["project nightfall"]
    b2 = processor.pseudonymize(
        "Did Vektor Labs approve Project Nightfall?",
        [chunk],
        entities=(),
        session_id="sess-alpha",
    )
    assert b2.pseudonym_map.original_to_token["project nightfall"] == t1_token
    assert t1_token in b2.pseudonymized_query

    # Re-hydration restores all zero-wait NER terms accurately
    rehydrated = processor.rehydrate_and_verify(
        f"{t1_token} ticket [TICKET_1] runs on [HOST_1] ([REF_1]).",
        b2,
    )
    assert "Project Nightfall" in rehydrated.answer
    assert "ENG-4821" in rehydrated.answer

    # Extreme star-hub subgraph triggers topological quasi-identifier risk > 0.25
    star_edges = [
        GraphEdge(
            edge_id=f"ed_{i}",
            src_entity_id="e_hub",
            src_name="Secret Hub",
            dst_entity_id=f"e_leaf_{i}",
            dst_name=f"Leaf {i}",
            relation_type="DEPENDS_ON",
            source_block_id="b_conf_1",
            file_path="/vault/Work/incident.md",
            heading_path="Incident Notes",
            weight=1.0,
            authority_weight=1.0,
            valid_from="2026-02-01",
            valid_to=None,
            ingested_at="2026-02-01T00:00:00Z",
            superseded_by_edge_id=None,
            is_superseded=False,
        )
        for i in range(10)
    ]
    gate_topo = processor.evaluate_leakage_gate(b1, max_risk_score=0.25, edges=star_edges)
    assert gate_topo.passed is False
    assert "topological_quasi_identifier_star" in gate_topo.reasons
