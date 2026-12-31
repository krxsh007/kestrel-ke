from __future__ import annotations

from pathlib import Path

from daemon.config import (
    DaemonConfig,
    EngineConfig,
    IngestionConfig,
    RetrievalConfig,
    RoutingConfig,
)
from daemon.ingestion.delta import DeltaIngestionEngine
from daemon.ingestion.sandbox import PathSandbox
from daemon.retrieval.embedder import DeterministicHashEmbedder
from daemon.retrieval.graph import KnowledgeGraph
from daemon.retrieval.hybrid import HybridRetriever
from daemon.retrieval.pipeline import HybridRetrievalPipeline, RetrievalResponse, RetrievedChunk
from daemon.retrieval.planner import QueryPlanner
from daemon.retrieval.reranker import LocalReranker
from daemon.routing.clients import LLMResponse
from daemon.routing.conformal import ConformalCalibrator
from daemon.routing.router import HybridCascadeRouter
from daemon.routing.verifier import ClaimVerifier
from daemon.storage.db import DatabaseManager


class ScriptedLLM:
    def __init__(self, model_name: str, response_text: str, cost: float = 0.0) -> None:
        self.model_name = model_name
        self.response_text = response_text
        self.cost = cost
        self.calls = 0

    async def generate(self, _sys: str, _user: str) -> LLMResponse:
        self.calls += 1
        return LLMResponse(
            text=self.response_text,
            model_name=self.model_name,
            tokens_in=80,
            tokens_out=30,
            est_cost_usd=self.cost,
        )


async def test_crag_planner_decomposes_comparison_and_prevents_side_starvation(
    tmp_path: Path,
) -> None:
    watched = tmp_path / "vault"
    watched.mkdir()
    cfg = EngineConfig(
        daemon=DaemonConfig(db_path=tmp_path / "data" / "index.db", offline_only=True),
        ingestion=IngestionConfig(watched_dirs=[watched]),
        retrieval=RetrievalConfig(embedding_dim=32, default_top_k=4),
    )
    db = DatabaseManager(cfg.daemon.resolved_db_path, embedding_dim=32)
    await db.initialize()
    try:
        embedder = DeterministicHashEmbedder(embedding_dim=32)
        sandbox = PathSandbox([watched])
        engine = DeltaIngestionEngine(db, sandbox, embedder, cfg)

        # Create 3 verbose API v1 notes (which would monopolize top-3 in naive single-query search)
        # and 1 concise API v2 note!
        for i in range(1, 4):
            (watched / f"api_v1_part{i}.md").write_text(
                f"# API v1 Rate Limiting Part {i}\n\n"
                f"API v1 enforces 100 req/s token bucket rate limiting policy (v1 detail {i}).\n"
            )
        (watched / "api_v2.md").write_text(
            "# API v2 Rate Limiting\n\nAPI v2 enforces 5000 req/s adaptive sliding window limits.\n"
        )
        await engine.reindex_all()

        planner = QueryPlanner()
        plan = planner.plan("Compare API v1 vs API v2 rate limiting")
        assert plan.intent == "comparison"
        assert len(plan.sub_queries) >= 2

        graph = KnowledgeGraph()
        await graph.load_from_db(db)
        pipeline = HybridRetrievalPipeline(
            db,
            embedder,
            HybridRetriever(db, embedder),
            LocalReranker(prefer_fallback=True),
            graph,
            cfg,
            planner=planner,
            enable_planner=True,
        )

        res = await pipeline.search("Compare API v1 vs API v2 rate limiting", top_k=2)
        top2_files = {Path(c.file_path).name for c in res.chunks[:2]}
        # Sub-Query Coverage RRF guarantees BOTH API v1 AND API v2 appear in the very top 2 slots!
        assert "api_v2.md" in top2_files
        assert any(name.startswith("api_v1_") for name in top2_files)
    finally:
        await db.close()


async def test_claim_verifier_escalates_hallucinated_local_slm_and_conformal_tightens_threshold(
    tmp_path: Path,
) -> None:
    watched = tmp_path / "vault"
    watched.mkdir()
    cfg = EngineConfig(
        daemon=DaemonConfig(db_path=tmp_path / "data" / "index.db", offline_only=False),
        ingestion=IngestionConfig(watched_dirs=[watched]),
        retrieval=RetrievalConfig(embedding_dim=16),
        routing=RoutingConfig(
            uncertainty_escalation_threshold=0.75,
            daily_budget_usd=2.0,
            monthly_budget_usd=20.0,
        ),
    )
    db = DatabaseManager(cfg.daemon.resolved_db_path, embedding_dim=16)
    await db.initialize()
    try:
        embedder = DeterministicHashEmbedder(embedding_dim=16)
        chunk = RetrievedChunk(
            block_id="b1",
            doc_id="d1",
            file_path="/vault/quorum.md",
            heading_path="Raft Quorum",
            citation="/vault/quorum.md#Raft Quorum",
            content="Raft consensus quorum requires 3 voter replicas and 250ms election timeout.",
            block_hash="bh1",
            score=0.92,
            source="hybrid",
            privacy_level="standard",
            is_local_only=False,
            doc_timestamp="2026-02-01",
        )
        retrieval = RetrievalResponse(
            query="What election timeout and voter count does Raft consensus quorum require?",
            mode="hybrid",
            chunks=[chunk],
            graph_entities=[],
            graph_edges=[],
            rrf_entropy=0.20,
            rerank_margin=0.45,
            graph_hops_used=0,
            contains_local_only=False,
            contains_confidential=False,
            elapsed_ms=2.0,
        )

        # Local SLM hallucinates completely bogus numbers (9999ms, ERR_FAKE_999) & fake citation!
        bad_local = ScriptedLLM(
            "qwen3:8b",
            "Zookeeper uses 9999ms timeout with ERR_FAKE_999 [ghost_file.md#Fake].",
        )
        good_cloud = ScriptedLLM(
            "claude-sonnet-4-5",
            "Raft consensus quorum requires 3 voter replicas and 250ms election timeout "
            "[/vault/quorum.md#Raft Quorum].",
            cost=0.01,
        )

        verifier = ClaimVerifier()
        bad_report = verifier.verify(retrieval.query, bad_local.response_text, [chunk])
        assert bad_report.needs_escalation is True
        assert "ghost_file.md#Fake" in bad_report.stripped_citations

        calibrator = ConformalCalibrator(db, min_samples=6)
        router = HybridCascadeRouter(
            cfg,
            db,
            embedder,
            local_client=bad_local,
            cloud_client=good_cloud,
            claim_verifier=verifier,
            conformal_calibrator=calibrator,
            escalate_on_failed_verification=True,
        )

        # Initial low-uncertainty query tries local first, catches hallucination via ClaimVerifier,
        # and self-corrects by escalating to cloud!
        routed = await router.synthesize(retrieval.query, retrieval, use_cache=False)
        assert bad_local.calls == 1
        assert good_cloud.calls == 1
        assert routed.route_target == "cloud"
        assert routed.fallback_reason == "verifier_escalated"
        assert "250ms" in routed.answer

        # Feed high nonconformity observations -> ConformalCalibrator tightens escalation threshold!
        base_tau = 0.75
        for i in range(8):
            await calibrator.record_sample(
                uncertainty_score=0.25 + 0.03 * i,
                nonconformity_score=0.85,  # high error rate on local SLM
                route_target="local",
            )
        tightened_tau = await calibrator.get_calibrated_threshold(base_tau)
        assert tightened_tau < base_tau
    finally:
        await db.close()
