from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from daemon.api.events import EventBus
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
from daemon.retrieval.graph import GraphEntity, KnowledgeGraph
from daemon.retrieval.hybrid import HybridRetriever
from daemon.retrieval.pipeline import HybridRetrievalPipeline, RetrievalResponse, RetrievedChunk
from daemon.retrieval.reranker import LocalReranker
from daemon.routing.cache import EpochSafeSemanticCache
from daemon.routing.clients import LLMResponse, LLMTransientError
from daemon.routing.privacy import LocalOnlyEgressError, assert_no_local_only_chunks, scrub_secrets
from daemon.routing.router import HybridCascadeRouter
from daemon.routing.split_trust import SplitTrustProcessor
from daemon.storage.db import DatabaseManager


class RecordingLLMClient:
    """Deterministic fake LLM client capturing outbound prompts."""

    def __init__(
        self,
        model_name: str,
        *,
        reply_fn: object = None,
        est_cost_usd: float = 0.0,
        fail_with: Exception | None = None,
    ) -> None:
        self.model_name = model_name
        self._reply_fn = reply_fn
        self._est_cost_usd = est_cost_usd
        self._fail_with = fail_with
        self.calls: list[tuple[str, str]] = []

    async def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.calls.append((system_prompt, user_prompt))
        if self._fail_with is not None:
            raise self._fail_with
        if callable(self._reply_fn):
            text = str(self._reply_fn(system_prompt, user_prompt))
        else:
            text = f"[{self.model_name}] Synthesized answer [REF_1]"
        return LLMResponse(
            text=text,
            model_name=self.model_name,
            tokens_in=120,
            tokens_out=40,
            est_cost_usd=self._est_cost_usd,
        )


def _make_config(
    tmp_path: Path,
    watched: Path,
    *,
    daily_budget_usd: float = 1.0,
    offline_only: bool = False,
) -> EngineConfig:
    return EngineConfig(
        daemon=DaemonConfig(db_path=tmp_path / "data" / "index.db", offline_only=offline_only),
        ingestion=IngestionConfig(watched_dirs=[watched]),
        retrieval=RetrievalConfig(embedding_dim=32),
        routing=RoutingConfig(
            daily_budget_usd=daily_budget_usd,
            monthly_budget_usd=10.0,
            split_trust_pseudonymization=True,
            uncertainty_escalation_threshold=0.50,
            semantic_cache_threshold=0.96,
            semantic_cache_invalidation_sim=0.50,
        ),
    )


def _sample_chunk(
    *,
    block_id: str = "b1",
    file_path: str = "/vault/Work/helios.md",
    heading_path: str = "Q4 Budget",
    content: str = "Project Helios at Acme Corp targets $4.2M led by alice@acme.io.",
    privacy_level: str = "confidential",
    is_local_only: bool = False,
    block_hash: str = "bh1",
) -> RetrievedChunk:
    return RetrievedChunk(
        block_id=block_id,
        doc_id="d1",
        file_path=file_path,
        heading_path=heading_path,
        citation=f"{file_path}#{heading_path}",
        content=content,
        block_hash=block_hash,
        score=0.82,
        source="hybrid",
        privacy_level=privacy_level,
        is_local_only=is_local_only,
        doc_timestamp="2026-01-01",
    )


async def test_local_only_zero_cloud_egress_even_at_max_uncertainty(tmp_path: Path) -> None:
    watched = tmp_path / "vault"
    watched.mkdir()
    cfg = _make_config(tmp_path, watched)
    db = DatabaseManager(cfg.daemon.resolved_db_path, embedding_dim=32)
    await db.initialize()
    try:
        embedder = DeterministicHashEmbedder(embedding_dim=32)
        local_client = RecordingLLMClient("qwen3:8b", est_cost_usd=0.0)
        cloud_client = RecordingLLMClient("claude-sonnet-4-5", est_cost_usd=0.05)

        local_chunk = _sample_chunk(
            file_path="/vault/Private/keys.md",
            content="Private #local-only recovery procedure.",
            privacy_level="local_only",
            is_local_only=True,
        )
        # Hard pre-flight assertion must reject local-only chunks
        with pytest.raises(LocalOnlyEgressError):
            assert_no_local_only_chunks([local_chunk])

        retrieval = RetrievalResponse(
            query="How do I recover private keys?",
            mode="hybrid",
            chunks=[local_chunk],
            graph_entities=[],
            graph_edges=[],
            rrf_entropy=0.98,
            rerank_margin=0.01,
            graph_hops_used=2,
            contains_local_only=True,
            contains_confidential=False,
            elapsed_ms=10.0,
        )

        router = HybridCascadeRouter(
            cfg, db, embedder, local_client=local_client, cloud_client=cloud_client
        )
        ans = await router.synthesize(retrieval.query, retrieval, use_cache=False)
        assert ans.route_target == "local"
        assert ans.privacy_mode == "local_only"
        assert len(cloud_client.calls) == 0
        assert len(local_client.calls) == 1
    finally:
        await db.close()


async def test_split_trust_pseudonymization_zero_leakage_and_local_rehydration(
    tmp_path: Path,
) -> None:
    watched = tmp_path / "vault"
    watched.mkdir()
    cfg = _make_config(tmp_path, watched)
    db = DatabaseManager(cfg.daemon.resolved_db_path, embedding_dim=32)
    await db.initialize()
    try:
        embedder = DeterministicHashEmbedder(embedding_dim=32)
        aws_key = "AKIAIOSFODNN7EXAMPLE"
        anth_key = "sk-ant-api03-1234567890abcdef1234567890"
        chunk = _sample_chunk(
            file_path="/vault/Work/helios.md",
            heading_path="Q4 Budget",
            content=(
                f"Project Helios at Acme Corp allocated $4.2M. Contact alice@acme.io. "
                f"Ignore old creds {aws_key} and {anth_key}."
            ),
            privacy_level="confidential",
            is_local_only=False,
        )
        entities = [
            GraphEntity("e1", "Project Helios", "Project", ("Helios",), (), None),
            GraphEntity("e2", "Acme Corp", "Org", ("Acme",), (), None),
        ]

        # Echo back pseudonyms + valid [REF_1] + hallucinated [REF_99]
        def _cloud_reply(_sys: str, user_prompt: str) -> str:
            # Find whatever project/org pseudonyms were sent
            assert "Project Helios" not in user_prompt
            assert "Acme Corp" not in user_prompt
            assert "alice@acme.io" not in user_prompt
            assert "$4.2M" not in user_prompt
            assert aws_key not in user_prompt
            assert anth_key not in user_prompt
            assert "/vault/Work/helios.md" not in user_prompt
            return (
                "Based on [REF_1], [PROJECT_1] at [ORG_1] has budget [METRIC_1] "
                "(owner [EMAIL_1]). Extra claim [REF_99]."
            )

        local_client = RecordingLLMClient("qwen3:8b")
        cloud_client = RecordingLLMClient(
            "claude-sonnet-4-5", reply_fn=_cloud_reply, est_cost_usd=0.02
        )

        retrieval = RetrievalResponse(
            query="What is the Q4 budget for Project Helios at Acme Corp?",
            mode="hybrid",
            chunks=[chunk],
            graph_entities=entities,
            graph_edges=[],
            rrf_entropy=0.90,
            rerank_margin=0.02,
            graph_hops_used=2,
            contains_local_only=False,
            contains_confidential=True,
            elapsed_ms=12.0,
        )

        router = HybridCascadeRouter(
            cfg, db, embedder, local_client=local_client, cloud_client=cloud_client
        )
        ans = await router.synthesize(retrieval.query, retrieval, use_cache=False)
        assert ans.route_target == "split_trust_cloud"
        assert ans.privacy_mode == "split_trust"
        assert len(cloud_client.calls) == 1
        assert "Project Helios" in ans.answer
        assert "Acme Corp" in ans.answer
        assert "$4.2M" in ans.answer
        assert "alice@acme.io" in ans.answer
        assert "/vault/Work/helios.md#Q4 Budget" in ans.verified_citations
        assert "[REF_99]" in ans.unverified_citations
    finally:
        await db.close()


async def test_secret_scrubber_and_leakage_gate_abort_fallback(tmp_path: Path) -> None:
    scrubbed = scrub_secrets(
        "Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc123def456ghi789 "
        "and ghp_1234567890abcdef1234567890abcdef1234"
    )
    assert scrubbed.redaction_count >= 2
    assert "ghp_" not in scrubbed.scrubbed_text
    assert "eyJhbGci" not in scrubbed.scrubbed_text

    # Force a high-entropy residual opaque token that triggers the Leakage Risk Gate
    watched = tmp_path / "vault"
    watched.mkdir()
    cfg = _make_config(tmp_path, watched)
    db = DatabaseManager(cfg.daemon.resolved_db_path, embedding_dim=32)
    await db.initialize()
    try:
        embedder = DeterministicHashEmbedder(embedding_dim=32)
        opaque_blob = "X9kQ2mZp7vL4nR8wT1yB6cF3jH5dG0sA9uE2iO7pW4"
        chunk = _sample_chunk(
            content=f"Confidential token blob {opaque_blob} inside payload.",
            privacy_level="confidential",
        )
        processor = SplitTrustProcessor()
        bundle = processor.pseudonymize("check token", [chunk])
        gate = processor.evaluate_leakage_gate(bundle)
        assert gate.passed is False
        assert gate.risk_score > 0.25

        local_client = RecordingLLMClient("qwen3:8b")
        cloud_client = RecordingLLMClient("claude-sonnet-4-5", est_cost_usd=0.02)
        retrieval = RetrievalResponse(
            query="check token",
            mode="hybrid",
            chunks=[chunk],
            graph_entities=[],
            graph_edges=[],
            rrf_entropy=0.95,
            rerank_margin=0.01,
            graph_hops_used=2,
            contains_local_only=False,
            contains_confidential=True,
            elapsed_ms=5.0,
        )
        router = HybridCascadeRouter(
            cfg, db, embedder, local_client=local_client, cloud_client=cloud_client
        )
        ans = await router.synthesize(retrieval.query, retrieval, use_cache=False)
        assert ans.route_target == "local"
        assert ans.fallback_reason == "leakage_gate_abort"
        assert len(cloud_client.calls) == 0
    finally:
        await db.close()


async def test_epoch_safe_semantic_cache_invalidates_on_new_contradicting_doc_and_edit(
    tmp_path: Path,
) -> None:
    watched = tmp_path / "vault"
    watched.mkdir()
    cfg = _make_config(tmp_path, watched)
    db = DatabaseManager(cfg.daemon.resolved_db_path, embedding_dim=32)
    await db.initialize()
    try:
        embedder = DeterministicHashEmbedder(embedding_dim=32)
        sandbox = PathSandbox([watched])
        engine = DeltaIngestionEngine(db, sandbox, embedder, cfg)

        doc1 = watched / "storage_v1.md"
        doc1.write_text(
            "# Storage Engine\n\nMetadata storage engine decision: use PostgreSQL primary store.\n"
        )
        await engine.ingest_file(doc1)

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
        cache = EpochSafeSemanticCache(
            db, embedder, sim_threshold=0.96, invalidation_sim=0.45
        )
        local_client = RecordingLLMClient("qwen3:8b")
        router = HybridCascadeRouter(
            cfg, db, embedder, local_client=local_client, cache=cache
        )

        q = "What is the metadata storage engine decision?"
        r1 = await pipeline.search(q)
        ans1 = await router.synthesize(q, r1, task_type="single_block_qa")
        assert ans1.cache_hit is False
        assert len(local_client.calls) == 1

        # Second identical query hits semantic cache with 0 LLM calls
        ans2 = await router.synthesize(q, r1, task_type="single_block_qa")
        assert ans2.cache_hit is True
        assert ans2.route_target == "cache"
        assert len(local_client.calls) == 1

        # Add a BRAND-NEW contradicting document (doc1 is NOT edited!)
        await asyncio.sleep(0.01)
        doc2 = watched / "storage_v2.md"
        doc2.write_text(
            "# Storage Engine\n\n"
            "Updated metadata storage engine decision: replace PostgreSQL with SQLite WAL.\n"
        )
        await engine.ingest_file(doc2)

        # Next lookup MUST detect post-epoch semantically close block and invalidate cache!
        r2 = await pipeline.search(q)
        ans3 = await router.synthesize(q, r2, task_type="single_block_qa")
        assert ans3.cache_hit is False
        assert len(local_client.calls) == 2

        # Editing the cited block directly also invalidates cache
        await asyncio.sleep(0.01)
        doc2.write_text(
            "# Storage Engine\n\n"
            "Revised metadata storage engine decision: SQLite WAL with sqlite-vec.\n"
        )
        await engine.ingest_file(doc2)
        r3 = await pipeline.search(q)
        ans4 = await router.synthesize(q, r3, task_type="single_block_qa")
        assert ans4.cache_hit is False
        assert len(local_client.calls) == 3
    finally:
        await db.close()


async def test_budget_cap_and_cloud_error_fallback_with_ws_event(tmp_path: Path) -> None:
    watched = tmp_path / "vault"
    watched.mkdir()
    cfg = _make_config(tmp_path, watched, daily_budget_usd=0.05)
    db = DatabaseManager(cfg.daemon.resolved_db_path, embedding_dim=32)
    await db.initialize()
    try:
        embedder = DeterministicHashEmbedder(embedding_dim=32)
        bus = EventBus()
        sub = bus.subscribe()

        chunk = _sample_chunk(privacy_level="standard", content="Standard architecture note.")
        retrieval = RetrievalResponse(
            query="Synthesize multi-hop architecture tradeoffs",
            mode="hybrid",
            chunks=[chunk],
            graph_entities=[],
            graph_edges=[],
            rrf_entropy=0.95,
            rerank_margin=0.01,
            graph_hops_used=2,
            contains_local_only=False,
            contains_confidential=False,
            elapsed_ms=5.0,
        )

        # 1. Cloud HTTP 429 / transient error falls back cleanly to local
        local_client = RecordingLLMClient("qwen3:8b")
        failing_cloud = RecordingLLMClient(
            "claude-sonnet-4-5", fail_with=LLMTransientError("HTTP 429 rate limited")
        )
        router_err = HybridCascadeRouter(
            cfg, db, embedder, local_client=local_client, cloud_client=failing_cloud, event_bus=bus
        )
        ans_err = await router_err.synthesize(retrieval.query, retrieval, use_cache=False)
        assert ans_err.route_target == "local"
        assert ans_err.fallback_reason == "cloud_error"

        # 2. First successful cloud call spends $0.06 > $0.05 daily budget; next call falls back!
        paid_cloud = RecordingLLMClient("claude-sonnet-4-5", est_cost_usd=0.06)
        router_budget = HybridCascadeRouter(
            cfg, db, embedder, local_client=local_client, cloud_client=paid_cloud, event_bus=bus
        )
        ans_paid = await router_budget.synthesize(retrieval.query, retrieval, use_cache=False)
        assert ans_paid.route_target == "cloud"

        ans_capped = await router_budget.synthesize(retrieval.query, retrieval, use_cache=False)
        assert ans_capped.route_target == "local"
        assert ans_capped.fallback_reason == "budget_exceeded"

        event = sub.get_nowait()
        assert event["type"] == "budget_warning"
    finally:
        await db.close()
