"""Uncertainty- and budget-calibrated hybrid local/cloud cascade router."""

from __future__ import annotations

import inspect
import logging
import re
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

import httpx

from daemon.api.events import EventBus
from daemon.config import EngineConfig
from daemon.retrieval.embedder import BaseEmbedder
from daemon.retrieval.pipeline import RetrievalResponse, RetrievedChunk
from daemon.routing.cache import EpochSafeSemanticCache
from daemon.routing.clients import (
    BaseLLMClient,
    CloudLLMClient,
    LLMResponse,
    LLMTransientError,
    OpenAICompatibleLocalClient,
)
from daemon.routing.conformal import ConformalCalibrator
from daemon.routing.privacy import (
    LeakageGateAbortError,
    LocalOnlyEgressError,
    assert_no_local_only_chunks,
    scrub_secrets,
)
from daemon.routing.split_trust import SplitTrustProcessor
from daemon.storage.db import DatabaseManager

if TYPE_CHECKING:
    from daemon.routing.verifier import ClaimVerifier

logger = logging.getLogger(__name__)

RouteTarget = Literal["local", "cloud", "split_trust_cloud", "cache"]
PrivacyMode = Literal["local_only", "split_trust", "standard"]
TaskType = Literal["single_block_qa", "synthesis", "contradiction"]

_CITATION_BRACKET_RE = re.compile(r"\[([^\[\]\n]+)\]")
_NON_CITATION_TAGS: frozenset[str] = frozenset(
    {"SUPERSEDED", "NOTE", "INFO", "WARNING", "TODO", "REF"}
)
_FILE_EXT_RE = re.compile(r"\.(md|markdown|txt|pdf|py|rst|json|ya?ml|toml|csv|org)$", re.IGNORECASE)

_LOCAL_SYSTEM_PROMPT = (
    "You are Kestrel, a local-first knowledge synthesis assistant. "
    "Answer concisely using only the provided context. "
    "Cite every claim with its exact [source] marker from the context. "
    "Flag any [SUPERSEDED] content clearly."
)

_CLOUD_SYSTEM_PROMPT = (
    "You are Kestrel, a grounded knowledge synthesis assistant. "
    "Synthesize an accurate answer using only the provided context. "
    "Cite every factual claim with its exact [source] marker from the context. "
    "Explicitly note contradictions or [SUPERSEDED] content when present."
)

_SPLIT_TRUST_SYSTEM_PROMPT = (
    "You are Kestrel, a grounded knowledge synthesis assistant. "
    "The query and context use privacy-preserving placeholder tokens. "
    "Keep every placeholder token verbatim in your response and cite every "
    "factual claim using the exact [ref] markers shown in the context."
)


def compute_uncertainty_score(
    *,
    rrf_entropy: float,
    rerank_margin: float,
    graph_hops_used: int,
    chunk_count: int,
) -> float:
    """Compute a calibrated deterministic uncertainty score in ``[0.0, 1.0]``."""
    entropy_term = max(0.0, min(1.0, rrf_entropy))
    margin_uncertainty = 1.0 - max(0.0, min(1.0, rerank_margin * 2.5))
    hop_term = min(1.0, max(0, graph_hops_used) / 2.0)
    multi_doc_term = 1.0 if chunk_count >= 3 else (0.5 if chunk_count == 2 else 0.0)
    score = (
        0.35 * entropy_term
        + 0.35 * margin_uncertainty
        + 0.20 * hop_term
        + 0.10 * multi_doc_term
    )
    return max(0.0, min(1.0, score))


@dataclass(frozen=True)
class RoutedAnswer:
    """Final routed synthesis answer with provenance, cost, and privacy metadata."""

    answer: str
    route_target: RouteTarget
    model_name: str
    privacy_mode: PrivacyMode
    uncertainty_score: float
    cache_hit: bool
    est_cost_usd: float
    verified_citations: list[str]
    unverified_citations: list[str]
    fallback_reason: str | None = None
    total_latency_ms: float = 0.0
    claim_support_ratio: float = 1.0
    effective_threshold: float | None = None


def _build_local_user_prompt(query: str, chunks: Sequence[RetrievedChunk]) -> str:
    if not chunks:
        return f"Question: {query}\n\nContext:\n(no retrieved context chunks)"
    parts = [f"[{chunk.citation}]\n{chunk.content}" for chunk in chunks]
    return f"Question: {query}\n\nContext:\n" + "\n\n".join(parts)


def _build_scrubbed_cloud_user_prompt(
    scrubbed_query: str,
    chunks: Sequence[RetrievedChunk],
) -> str:
    if not chunks:
        return f"Question: {scrubbed_query}\n\nContext:\n(no retrieved context chunks)"
    parts: list[str] = []
    for chunk in chunks:
        clean_citation = scrub_secrets(chunk.citation).scrubbed_text
        clean_content = scrub_secrets(chunk.content).scrubbed_text
        parts.append(f"[{clean_citation}]\n{clean_content}")
    return f"Question: {scrubbed_query}\n\nContext:\n" + "\n\n".join(parts)


def _verify_citations(
    answer: str,
    chunks: Sequence[RetrievedChunk],
) -> tuple[list[str], list[str]]:
    """Verify bracketed citations in an answer against retrieved chunk citations."""
    known_citations = {chunk.citation for chunk in chunks}
    verified: list[str] = []
    unverified: list[str] = []
    seen: set[str] = set()

    for match in _CITATION_BRACKET_RE.finditer(answer):
        candidate = match.group(1).strip()
        if not candidate or candidate in seen:
            continue
        if candidate.upper() in _NON_CITATION_TAGS:
            continue
        seen.add(candidate)

        if candidate in known_citations:
            verified.append(candidate)
        elif "#" in candidate or "/" in candidate or _FILE_EXT_RE.search(candidate):
            unverified.append(candidate)

    return verified, unverified


def _normalize_privacy_mode(value: Any, *, default: PrivacyMode) -> PrivacyMode:
    if value == "local_only":
        return "local_only"
    if value == "split_trust":
        return "split_trust"
    if value == "standard":
        return "standard"
    return default


def _supported_kwargs(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()):
        return kwargs
    return {key: value for key, value in kwargs.items() if key in sig.parameters}


class HybridCascadeRouter:
    """Routes synthesis requests across cache, local LLM, and split-trust cloud LLM."""

    def __init__(
        self,
        config: EngineConfig,
        db: DatabaseManager,
        embedder: BaseEmbedder,
        *,
        local_client: BaseLLMClient | None = None,
        cloud_client: BaseLLMClient | None = None,
        cache: EpochSafeSemanticCache | None = None,
        split_trust: SplitTrustProcessor | None = None,
        event_bus: EventBus | None = None,
        claim_verifier: ClaimVerifier | None = None,
        conformal_calibrator: ConformalCalibrator | None = None,
        escalate_on_failed_verification: bool = False,
    ) -> None:
        self.config = config
        self.db = db
        self.embedder = embedder
        self.local_client: BaseLLMClient = (
            local_client
            if local_client is not None
            else OpenAICompatibleLocalClient(
                base_url=config.routing.local_base_url,
                model_name=config.routing.local_model,
            )
        )
        self.cloud_client: BaseLLMClient = (
            cloud_client
            if cloud_client is not None
            else CloudLLMClient(
                provider=config.routing.cloud_provider,
                model_name=config.routing.cloud_model,
            )
        )
        self.cache = cache
        self.split_trust = split_trust if split_trust is not None else SplitTrustProcessor()
        self.event_bus = event_bus
        self.claim_verifier = claim_verifier
        self.conformal_calibrator = conformal_calibrator
        self.escalate_on_failed_verification = escalate_on_failed_verification

    async def get_spend(self) -> tuple[float, float]:
        """Return ``(daily_spend_usd, monthly_spend_usd)`` for the current UTC period."""
        now_utc = datetime.now(UTC)
        day_prefix = now_utc.strftime("%Y-%m-%d")
        month_prefix = now_utc.strftime("%Y-%m")
        row = await self.db.fetch_one(
            "SELECT "
            "COALESCE(SUM(CASE WHEN substr(created_at, 1, 10) = ? THEN est_cost_usd ELSE 0.0 END), "
            "0.0) AS daily_spend, "
            "COALESCE(SUM(CASE WHEN substr(created_at, 1, 7) = ? THEN est_cost_usd ELSE 0.0 END), "
            "0.0) AS monthly_spend "
            "FROM telemetry_runs "
            "WHERE substr(created_at, 1, 7) = ?",
            (day_prefix, month_prefix, month_prefix),
        )
        if row is None:
            return (0.0, 0.0)
        return (float(row["daily_spend"] or 0.0), float(row["monthly_spend"] or 0.0))

    async def record_telemetry(
        self,
        *,
        operation: str = "synthesize",
        route_target: str,
        model_name: str | None = None,
        uncertainty_score: float | None = None,
        privacy_mode: str | None = None,
        cache_hit: bool | int = False,
        ttft_ms: float | None = None,
        total_latency_ms: float = 0.0,
        tokens_in: int = 0,
        tokens_out: int = 0,
        est_cost_usd: float = 0.0,
        trace_id: str | None = None,
        created_at: str | None = None,
    ) -> None:
        """Persist a routing telemetry row in ``telemetry_runs``."""
        run_id = str(uuid.uuid4())
        timestamp = created_at or datetime.now(UTC).isoformat()
        await self.db.execute_write(
            "INSERT INTO telemetry_runs("
            "run_id, trace_id, operation, route_target, model_name, uncertainty_score, "
            "privacy_mode, cache_hit, ttft_ms, total_latency_ms, tokens_in, tokens_out, "
            "est_cost_usd, created_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run_id,
                trace_id,
                operation,
                route_target,
                model_name,
                uncertainty_score,
                privacy_mode,
                1 if cache_hit else 0,
                ttft_ms,
                total_latency_ms,
                tokens_in,
                tokens_out,
                est_cost_usd,
                timestamp,
            ),
        )

    async def _run_local(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
    ) -> tuple[LLMResponse, list[str], list[str]]:
        prompt = _build_local_user_prompt(query, chunks)
        resp = await self.local_client.generate(_LOCAL_SYSTEM_PROMPT, prompt)
        verified, unverified = _verify_citations(resp.text, chunks)
        return resp, verified, unverified

    async def _try_cloud_escalation(
        self,
        query: str,
        retrieval: RetrievalResponse,
        *,
        extra_sensitive_terms: Sequence[str],
        max_leakage_risk: float,
        session_id: str | None,
    ) -> tuple[RouteTarget, PrivacyMode, LLMResponse, str, list[str], list[str]] | str:
        """Attempt split-trust or standard cloud synthesis.

        Returns a result tuple on cloud success, or a fallback reason string
        (``"leakage_gate_abort"`` / ``"cloud_error"``) when the caller must stay local.
        """
        if retrieval.contains_confidential and self.config.routing.split_trust_pseudonymization:
            bundle = self.split_trust.pseudonymize(
                query,
                retrieval.chunks,
                retrieval.graph_entities,
                extra_sensitive_terms=extra_sensitive_terms,
                session_id=session_id,
            )
            gate = self.split_trust.evaluate_leakage_gate(
                bundle,
                max_risk_score=max_leakage_risk,
                edges=retrieval.graph_edges,
            )
            if not gate.passed:
                logger.warning(
                    "Leakage gate aborted cloud escalation (risk=%.3f > %.3f, reasons=%s)",
                    gate.risk_score,
                    max_leakage_risk,
                    gate.reasons,
                )
                return "leakage_gate_abort"

            outbound = bundle.outbound_text()
            if bundle.pseudonymized_query in outbound:
                pseudonymized_prompt = outbound
            else:
                pseudonymized_prompt = (
                    f"Question: {bundle.pseudonymized_query}\n\nContext:\n{outbound}"
                )
            try:
                llm_resp = await self.cloud_client.generate(
                    _SPLIT_TRUST_SYSTEM_PROMPT,
                    pseudonymized_prompt,
                )
            except (LocalOnlyEgressError, LeakageGateAbortError):
                raise
            except (LLMTransientError, httpx.HTTPError, RuntimeError) as exc:
                logger.warning(
                    "Split-trust cloud call failed (%s); falling back to local client",
                    exc,
                )
                return "cloud_error"

            rehydrated = self.split_trust.rehydrate_and_verify(llm_resp.text, bundle)
            return (
                "split_trust_cloud",
                "split_trust",
                llm_resp,
                rehydrated.answer,
                list(rehydrated.verified_citations),
                list(rehydrated.unverified_citations),
            )

        # Standard cloud escalation: hard local-only assertion + secret scrubbing.
        assert_no_local_only_chunks(retrieval.chunks)
        scrubbed_query = scrub_secrets(query).scrubbed_text
        cloud_user_prompt = _build_scrubbed_cloud_user_prompt(
            scrubbed_query,
            retrieval.chunks,
        )
        try:
            llm_resp = await self.cloud_client.generate(
                _CLOUD_SYSTEM_PROMPT,
                cloud_user_prompt,
            )
        except (LocalOnlyEgressError, LeakageGateAbortError):
            raise
        except (LLMTransientError, httpx.HTTPError, RuntimeError) as exc:
            logger.warning(
                "Cloud synthesis failed (%s); falling back to local client",
                exc,
            )
            return "cloud_error"

        answer_text = llm_resp.text
        verified_citations, unverified_citations = _verify_citations(
            answer_text,
            retrieval.chunks,
        )
        return (
            "cloud",
            "standard",
            llm_resp,
            answer_text,
            verified_citations,
            unverified_citations,
        )

    async def synthesize(
        self,
        query: str,
        retrieval: RetrievalResponse,
        *,
        task_type: TaskType = "synthesis",
        extra_sensitive_terms: Sequence[str] = (),
        use_cache: bool = True,
        max_leakage_risk: float = 0.25,
        session_id: str | None = None,
        filters: dict[str, Any] | None = None,
        as_of: str | None = None,
        escalate_on_failed_verification: bool | None = None,
    ) -> RoutedAnswer:
        """Synthesize a cited answer via cache, local LLM, or privacy-gated cloud LLM."""
        start_ns = time.perf_counter_ns()
        allow_local_only = not bool((filters or {}).get("exclude_local_only", False))

        # 1. Epoch-safe semantic cache check.
        if use_cache and self.cache is not None:
            lookup_kwargs = _supported_kwargs(
                self.cache.lookup,
                {
                    "filters": filters,
                    "as_of": as_of,
                    "allow_local_only": allow_local_only,
                    "mode": retrieval.mode,
                },
            )
            cached = await self.cache.lookup(query, **lookup_kwargs)
            if cached.hit and cached.response is not None:
                elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
                payload = cached.response
                default_privacy: PrivacyMode = (
                    "local_only" if retrieval.contains_local_only else "standard"
                )
                cached_privacy_mode = _normalize_privacy_mode(
                    payload.get("privacy_mode"),
                    default=default_privacy,
                )
                model_name = str(payload.get("model_name", "cache"))
                cached_uncertainty = float(payload.get("uncertainty_score", 0.0))
                verified = [str(item) for item in payload.get("verified_citations", [])]
                unverified = [str(item) for item in payload.get("unverified_citations", [])]
                raw_fallback = payload.get("fallback_reason")
                cached_fallback_reason = str(raw_fallback) if raw_fallback is not None else None
                cached_support_ratio = float(payload.get("claim_support_ratio", 1.0))
                raw_eff_threshold = payload.get("effective_threshold")
                cached_effective_threshold = (
                    float(raw_eff_threshold) if raw_eff_threshold is not None else None
                )

                await self.record_telemetry(
                    operation="synthesize",
                    route_target="cache",
                    model_name=model_name,
                    uncertainty_score=cached_uncertainty,
                    privacy_mode=cached_privacy_mode,
                    cache_hit=1,
                    ttft_ms=elapsed_ms,
                    total_latency_ms=elapsed_ms,
                    tokens_in=0,
                    tokens_out=0,
                    est_cost_usd=0.0,
                )

                return RoutedAnswer(
                    answer=str(payload.get("answer", "")),
                    route_target="cache",
                    model_name=model_name,
                    privacy_mode=cached_privacy_mode,
                    uncertainty_score=cached_uncertainty,
                    cache_hit=True,
                    est_cost_usd=0.0,
                    verified_citations=verified,
                    unverified_citations=unverified,
                    fallback_reason=cached_fallback_reason,
                    total_latency_ms=elapsed_ms,
                    claim_support_ratio=cached_support_ratio,
                    effective_threshold=cached_effective_threshold,
                )

        # 2. Calibrated uncertainty score and conformal escalation threshold.
        uncertainty = compute_uncertainty_score(
            rrf_entropy=retrieval.rrf_entropy,
            rerank_margin=retrieval.rerank_margin,
            graph_hops_used=retrieval.graph_hops_used,
            chunk_count=len(retrieval.chunks),
        )
        base_threshold = self.config.routing.uncertainty_escalation_threshold
        if self.conformal_calibrator is not None:
            effective_threshold = await self.conformal_calibrator.get_calibrated_threshold(
                base_threshold
            )
        else:
            effective_threshold = base_threshold

        # 3. Route selection and synthesis execution.
        route_target: RouteTarget = "local"
        privacy_mode: PrivacyMode = "standard"
        fallback_reason: str | None = None
        claim_support_ratio = 1.0
        llm_resp: LLMResponse
        answer_text: str
        verified_citations: list[str]
        unverified_citations: list[str]

        must_stay_local = (
            retrieval.contains_local_only
            or self.config.daemon.offline_only
            or task_type == "single_block_qa"
        )
        low_uncertainty_local = (
            uncertainty <= effective_threshold
            and retrieval.graph_hops_used < 2
            and task_type != "contradiction"
        )

        if must_stay_local:
            route_target = "local"
            privacy_mode = "local_only" if retrieval.contains_local_only else "standard"
            llm_resp, verified_citations, unverified_citations = await self._run_local(
                query,
                retrieval.chunks,
            )
            answer_text = llm_resp.text
        elif low_uncertainty_local:
            route_target = "local"
            privacy_mode = "standard"
            llm_resp, verified_citations, unverified_citations = await self._run_local(
                query,
                retrieval.chunks,
            )
            answer_text = llm_resp.text
        else:
            # Cloud escalation candidate: enforce daily/monthly budget caps first.
            daily_spend, monthly_spend = await self.get_spend()
            if (
                daily_spend >= self.config.routing.daily_budget_usd
                or monthly_spend >= self.config.routing.monthly_budget_usd
            ):
                if self.event_bus is not None:
                    await self.event_bus.publish(
                        "budget_warning",
                        {
                            "daily_spend_usd": daily_spend,
                            "daily_budget_usd": self.config.routing.daily_budget_usd,
                            "monthly_spend_usd": monthly_spend,
                            "monthly_budget_usd": self.config.routing.monthly_budget_usd,
                            "query": query,
                        },
                    )
                route_target = "local"
                privacy_mode = "standard"
                fallback_reason = "budget_exceeded"
                llm_resp, verified_citations, unverified_citations = await self._run_local(
                    query,
                    retrieval.chunks,
                )
                answer_text = llm_resp.text
            else:
                cloud_result = await self._try_cloud_escalation(
                    query,
                    retrieval,
                    extra_sensitive_terms=extra_sensitive_terms,
                    max_leakage_risk=max_leakage_risk,
                    session_id=session_id,
                )
                if isinstance(cloud_result, str):
                    fallback_reason = cloud_result
                    route_target = "local"
                    if fallback_reason == "leakage_gate_abort":
                        privacy_mode = "local_only"
                    elif retrieval.contains_confidential and (
                        self.config.routing.split_trust_pseudonymization
                    ):
                        privacy_mode = "split_trust"
                    else:
                        privacy_mode = "standard"
                    llm_resp, verified_citations, unverified_citations = await self._run_local(
                        query,
                        retrieval.chunks,
                    )
                    answer_text = llm_resp.text
                else:
                    (
                        route_target,
                        privacy_mode,
                        llm_resp,
                        answer_text,
                        verified_citations,
                        unverified_citations,
                    ) = cloud_result

        # 3b. Verify local answers, record conformal calibration samples, and self-correct.
        if route_target == "local" and self.claim_verifier is not None:
            report = self.claim_verifier.verify(query, answer_text, retrieval.chunks)
            claim_support_ratio = report.claim_support_ratio
            if self.conformal_calibrator is not None:
                await self.conformal_calibrator.record_sample(
                    uncertainty_score=uncertainty,
                    nonconformity_score=report.nonconformity_score,
                    route_target="local",
                )

            escalate_flag = (
                escalate_on_failed_verification
                if escalate_on_failed_verification is not None
                else self.escalate_on_failed_verification
            )
            can_escalate = (
                escalate_flag
                and report.needs_escalation
                and not retrieval.contains_local_only
                and not self.config.daemon.offline_only
                and fallback_reason is None
            )
            escalated = False
            if can_escalate:
                daily_spend, monthly_spend = await self.get_spend()
                within_budget = (
                    daily_spend < self.config.routing.daily_budget_usd
                    and monthly_spend < self.config.routing.monthly_budget_usd
                )
                if within_budget:
                    cloud_result = await self._try_cloud_escalation(
                        query,
                        retrieval,
                        extra_sensitive_terms=extra_sensitive_terms,
                        max_leakage_risk=max_leakage_risk,
                        session_id=session_id,
                    )
                    if not isinstance(cloud_result, str):
                        (
                            route_target,
                            privacy_mode,
                            llm_resp,
                            escalated_answer,
                            esc_verified,
                            esc_unverified,
                        ) = cloud_result
                        fallback_reason = "verifier_escalated"
                        esc_report = self.claim_verifier.verify(
                            query,
                            escalated_answer,
                            retrieval.chunks,
                        )
                        claim_support_ratio = esc_report.claim_support_ratio
                        answer_text = esc_report.cleaned_answer
                        verified_citations = list(
                            dict.fromkeys([*esc_verified, *esc_report.verified_citations])
                        )
                        unverified_citations = list(
                            dict.fromkeys([*esc_unverified, *esc_report.stripped_citations])
                        )
                        escalated = True
                    elif cloud_result == "leakage_gate_abort":
                        privacy_mode = "local_only"
                        fallback_reason = cloud_result
                    else:
                        fallback_reason = cloud_result

            if not escalated:
                answer_text = report.cleaned_answer
                verified_citations = list(report.verified_citations)
                unverified_citations = list(
                    dict.fromkeys([*unverified_citations, *report.stripped_citations])
                )

        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        est_cost = 0.0 if route_target == "local" else llm_resp.est_cost_usd

        # 4. Record telemetry.
        await self.record_telemetry(
            operation="synthesize",
            route_target=route_target,
            model_name=llm_resp.model_name,
            uncertainty_score=uncertainty,
            privacy_mode=privacy_mode,
            cache_hit=0,
            ttft_ms=llm_resp.ttft_ms,
            total_latency_ms=elapsed_ms,
            tokens_in=llm_resp.tokens_in,
            tokens_out=llm_resp.tokens_out,
            est_cost_usd=est_cost,
        )

        routed = RoutedAnswer(
            answer=answer_text,
            route_target=route_target,
            model_name=llm_resp.model_name,
            privacy_mode=privacy_mode,
            uncertainty_score=uncertainty,
            cache_hit=False,
            est_cost_usd=est_cost,
            verified_citations=verified_citations,
            unverified_citations=unverified_citations,
            fallback_reason=fallback_reason,
            total_latency_ms=elapsed_ms,
            claim_support_ratio=claim_support_ratio,
            effective_threshold=effective_threshold,
        )

        # 5. Store in epoch-safe semantic cache.
        if use_cache and self.cache is not None and retrieval.chunks:
            response_payload: dict[str, Any] = {
                "answer": routed.answer,
                "route_target": routed.route_target,
                "model_name": routed.model_name,
                "privacy_mode": routed.privacy_mode,
                "uncertainty_score": routed.uncertainty_score,
                "verified_citations": routed.verified_citations,
                "unverified_citations": routed.unverified_citations,
                "fallback_reason": routed.fallback_reason,
                "claim_support_ratio": routed.claim_support_ratio,
                "effective_threshold": routed.effective_threshold,
            }
            privacy_level = (
                "local_only"
                if retrieval.contains_local_only
                else ("confidential" if retrieval.contains_confidential else "standard")
            )
            store_kwargs = _supported_kwargs(
                self.cache.store,
                {
                    "filters": filters,
                    "as_of": as_of,
                    "allow_local_only": allow_local_only,
                    "mode": retrieval.mode,
                    "privacy_level": privacy_level,
                },
            )
            await self.cache.store(
                query,
                response_payload,
                cited_block_hashes=[chunk.block_hash for chunk in retrieval.chunks],
                cited_entity_ids=[entity.entity_id for entity in retrieval.graph_entities],
                **store_kwargs,
            )

        return routed
