"""Local quantized ONNX Cross-Encoder reranker with deterministic offline fallback."""

from __future__ import annotations

import asyncio
import logging
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from daemon.retrieval.hybrid import HybridCandidate

logger = logging.getLogger(__name__)

RerankBackend = Literal["fastembed", "fallback"]

_TOKEN_RE = re.compile(r"[^\W_]+(?:[._\-][^\W_]+)*", re.UNICODE)
_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*")


@dataclass(frozen=True)
class RerankedCandidate:
    """A candidate paired with its cross-encoder/fallback relevance score."""

    candidate: HybridCandidate
    rerank_score: float


@dataclass(frozen=True)
class RerankResult:
    """Result of reranking a candidate list."""

    candidates: list[RerankedCandidate]
    top1_top2_margin: float
    backend: RerankBackend


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN_RE.findall(text)]


def _identifier_tokens(query: str) -> list[str]:
    """Extract technical-looking tokens (error codes, uppercase, symbols)."""
    identifiers: list[str] = []
    seen: set[str] = set()
    for raw in _IDENTIFIER_RE.findall(query):
        token = raw.strip("._-")
        if not token or len(token) < 2:
            continue
        has_digit = any(ch.isdigit() for ch in token)
        has_sep = any(ch in "_.-" for ch in token)
        is_upper = token.isupper() and any(ch.isalpha() for ch in token)
        if not (has_digit or has_sep or is_upper):
            continue
        lowered = token.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        identifiers.append(lowered)
    return identifiers


def _token_weight(token: str) -> float:
    """IDF-like static weight favoring rarer/longer technical tokens."""
    weight = 1.0 + min(len(token), 24) * 0.15
    if any(ch.isdigit() for ch in token):
        weight *= 1.35
    if any(ch in "_.-" for ch in token):
        weight *= 1.25
    if token.isupper() and len(token) >= 2:
        weight *= 1.25
    return weight


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


class LocalReranker:
    """Lazily loaded quantized ONNX cross-encoder with deterministic fallback."""

    def __init__(
        self,
        model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2",
        *,
        allow_fallback: bool = True,
        prefer_fallback: bool = False,
    ) -> None:
        self.model_name = model_name
        self._allow_fallback = allow_fallback
        self._prefer_fallback = prefer_fallback

        self._lock = threading.Lock()
        self._backend: RerankBackend | None = None
        self._model: Any | None = None

        if prefer_fallback:
            self._backend = "fallback"

    @property
    def backend_name(self) -> RerankBackend | None:
        """Return active backend (``None`` until lazily loaded)."""
        return self._backend

    def _ensure_loaded_locked(self) -> None:
        """Load the cross-encoder once. Caller must hold ``self._lock``."""
        if self._backend is not None:
            return

        if self._prefer_fallback:
            self._backend = "fallback"
            return

        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            model = TextCrossEncoder(model_name=self.model_name)
        except Exception as exc:
            if not self._allow_fallback:
                raise
            logger.warning(
                "Failed to initialize fastembed cross-encoder %r (%s); falling back to "
                "deterministic lexical reranker",
                self.model_name,
                exc,
            )
            self._model = None
            self._backend = "fallback"
            return

        self._model = model
        self._backend = "fastembed"

    def _fallback_score(
        self,
        query: str,
        candidate: HybridCandidate,
        *,
        query_tokens: list[str],
        query_identifiers: list[str],
        query_bigrams: list[tuple[str, str]],
        max_rrf: float,
    ) -> float:
        content = candidate.content or ""
        heading = candidate.heading_path or ""
        content_lower = content.lower()
        heading_lower = heading.lower()
        text_lower = f"{heading_lower}\n{content_lower}"

        candidate_tokens = _tokens(f"{heading}\n{content}")
        candidate_token_set = set(candidate_tokens)
        candidate_bigrams = set(zip(candidate_tokens, candidate_tokens[1:], strict=False))

        # 1. Exact query substring and technical identifier boosts.
        exact_hit = 1.0 if query.strip() and query.strip().lower() in text_lower else 0.0
        identifier_hits = 0.0
        if query_identifiers:
            matched = 0
            for ident in query_identifiers:
                if ident in text_lower:
                    matched += 1
            identifier_hits = matched / len(query_identifiers)
        exact_component = _clamp01(0.55 * exact_hit + 0.45 * identifier_hits)

        # 2. IDF-like weighted query token coverage.
        total_weight = 0.0
        matched_weight = 0.0
        for token in query_tokens:
            weight = _token_weight(token)
            total_weight += weight
            if token in candidate_token_set:
                matched_weight += weight
        coverage = matched_weight / total_weight if total_weight > 0.0 else 0.0

        # 3. Heading match component.
        if query_tokens:
            heading_tokens = set(_tokens(heading))
            heading_hits = sum(1 for token in query_tokens if token in heading_tokens)
            heading_component = heading_hits / len(query_tokens)
            if query.strip() and query.strip().lower() in heading_lower:
                heading_component = max(heading_component, 0.85)
        else:
            heading_component = 0.0

        # 4. Ordered bigram overlap.
        if query_bigrams:
            bigram_hits = sum(1 for bg in query_bigrams if bg in candidate_bigrams)
            bigram_component = bigram_hits / len(query_bigrams)
        else:
            bigram_component = 0.0

        # 5. Normalized RRF prior.
        rrf_component = (
            _clamp01(candidate.rrf_score / max_rrf) if max_rrf > 0.0 else 0.0
        )

        score = (
            0.34 * exact_component
            + 0.26 * coverage
            + 0.14 * heading_component
            + 0.14 * bigram_component
            + 0.12 * rrf_component
        )
        return _clamp01(score)

    def _rerank_fallback(
        self,
        query: str,
        candidates: Sequence[HybridCandidate],
        top_k: int,
    ) -> RerankResult:
        query_tokens = _tokens(query)
        query_identifiers = _identifier_tokens(query)
        query_bigrams = list(zip(query_tokens, query_tokens[1:], strict=False))
        max_rrf = max((c.rrf_score for c in candidates), default=0.0)

        scored = [
            (
                candidate,
                self._fallback_score(
                    query,
                    candidate,
                    query_tokens=query_tokens,
                    query_identifiers=query_identifiers,
                    query_bigrams=query_bigrams,
                    max_rrf=max_rrf,
                ),
            )
            for candidate in candidates
        ]
        scored.sort(key=lambda item: (-item[1], item[0].block_id))
        return self._build_result(scored, top_k, "fallback")

    @staticmethod
    def _build_result(
        scored: list[tuple[HybridCandidate, float]],
        top_k: int,
        backend: RerankBackend,
    ) -> RerankResult:
        limited = scored[: max(0, top_k)]
        reranked = [
            RerankedCandidate(candidate=candidate, rerank_score=float(score))
            for candidate, score in limited
        ]
        if len(reranked) >= 2:
            margin = max(0.0, reranked[0].rerank_score - reranked[1].rerank_score)
        elif len(reranked) == 1:
            margin = 1.0
        else:
            margin = 0.0
        return RerankResult(candidates=reranked, top1_top2_margin=margin, backend=backend)

    def rerank(
        self,
        query: str,
        candidates: Sequence[HybridCandidate],
        *,
        top_k: int = 6,
    ) -> RerankResult:
        """Rerank candidates with the local cross-encoder or deterministic fallback."""
        candidate_list = list(candidates)
        if not candidate_list or top_k <= 0:
            backend: RerankBackend = self._backend or (
                "fallback" if self._prefer_fallback else "fallback"
            )
            return RerankResult(candidates=[], top1_top2_margin=0.0, backend=backend)

        with self._lock:
            self._ensure_loaded_locked()
            backend = self._backend or "fallback"
            model = self._model

        if backend == "fastembed" and model is not None:
            texts = [
                f"{candidate.heading_path}\n{candidate.content}".strip()
                for candidate in candidate_list
            ]
            try:
                raw_scores = model.rerank(query, texts)
                scores = [float(score) for score in raw_scores]
                if len(scores) != len(candidate_list):
                    raise ValueError(
                        f"Cross-encoder returned {len(scores)} scores for "
                        f"{len(candidate_list)} candidates"
                    )
            except Exception as exc:
                if not self._allow_fallback:
                    raise
                logger.warning(
                    "fastembed cross-encoder %r failed during rerank (%s); falling back to "
                    "deterministic lexical reranker",
                    self.model_name,
                    exc,
                )
                with self._lock:
                    self._model = None
                    self._backend = "fallback"
                return self._rerank_fallback(query, candidate_list, top_k)

            scored = list(zip(candidate_list, scores, strict=True))
            scored.sort(key=lambda item: (-item[1], item[0].block_id))
            return self._build_result(scored, top_k, "fastembed")

        return self._rerank_fallback(query, candidate_list, top_k)

    async def arerank(
        self,
        query: str,
        candidates: Sequence[HybridCandidate],
        *,
        top_k: int = 6,
    ) -> RerankResult:
        """Async wrapper running :meth:`rerank` in a worker thread."""
        return await asyncio.to_thread(self.rerank, query, candidates, top_k=top_k)
