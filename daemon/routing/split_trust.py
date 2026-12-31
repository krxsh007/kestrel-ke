"""Split-trust pseudonymized subgraph routing and local re-hydration."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from daemon.routing.privacy import (
    assert_no_local_only_chunks,
    detect_residual_secrets,
    scrub_secrets,
)

if TYPE_CHECKING:
    from daemon.retrieval.graph import GraphEdge, GraphEntity
    from daemon.retrieval.pipeline import RetrievedChunk

ENTITY_TYPE_PREFIX: dict[str, str] = {
    "Concept": "CONCEPT",
    "Person": "PERSON",
    "Project": "PROJECT",
    "Decision": "DECISION",
    "Tool": "TOOL",
    "Document": "DOC",
    "Org": "ORG",
}

_ALLOWED_DIRECT_PREFIXES: frozenset[str] = frozenset(
    {
        "EMAIL",
        "METRIC",
        "ENTITY",
        "TICKET",
        "HOST",
        "HANDLE",
        *ENTITY_TYPE_PREFIX.values(),
    }
)

_PLACEHOLDER_TOKEN_RE = re.compile(r"\[[A-Z0-9_]+\]")
_REF_TOKEN_RE = re.compile(r"\[REF_\d+\]")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_METRIC_RE = re.compile(
    r"(?i)(?:\$\d+(?:,\d{3})*(?:\.\d+)?[KMB]?\b"
    r"|\b\d+(?:\.\d+)?%"
    r"|\b\d{4,}\s*(?:USD|EUR|INR|users|req/s)\b)"
)

_CODENAME_RE = re.compile(
    r"\b(?:Project|Operation|Initiative|Codename)\s+[A-Z][A-Za-z0-9_-]{2,24}\b"
)
_ORG_PHRASE_RE = re.compile(
    r"\b[A-Z][A-Za-z0-9&_-]{1,24}"
    r"(?:\s+[A-Z][A-Za-z0-9&_-]{1,24}){0,2}"
    r"\s+(?:Corp|Corporation|Inc|LLC|Ltd|Labs|Holdings|Partners|Ventures)\b"
)
_ORG_LEADING_STOPWORD_RE = re.compile(
    r"^(?:The|At|In|For|From|With|On|By|To|Of|And|Or|But|As|Via|Per)\s+"
)
_TICKET_RE = re.compile(
    r"\b(?!RFC-|ISO-|UTF-|SHA-|AES-|RSA-|CVE-|ERR-|HTTP-|TLS-|API-|PEP-|IEEE-)"
    r"[A-Z]{2,8}-\d{2,6}\b"
)
_PRIVATE_HOST_RE = re.compile(
    r"(?<!\d)(?<!\d\.)(?:"
    r"10(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}"
    r"|192\.168(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){2}"
    r"|172\.(?:1[6-9]|2\d|3[01])(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){2}"
    r")(?!\d|\.\d)"
    r"|\b(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
    r"(?:svc\.cluster\.local|internal|corp|local|lan|priv)\b"
)
_HANDLE_RE = re.compile(r"(?<![A-Za-z0-9._%+-])@[A-Za-z][A-Za-z0-9_.-]{1,30}\b")

_HEURISTIC_NER_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (_CODENAME_RE, "Project"),
    (_ORG_PHRASE_RE, "Org"),
    (_TICKET_RE, "TICKET"),
    (_PRIVATE_HOST_RE, "HOST"),
    (_HANDLE_RE, "HANDLE"),
)

_TOPO_MIN_EDGES = 8
_TOPO_HUB_CONCENTRATION_THRESHOLD = 0.85
_TOPO_STAR_RISK = 0.30


def detect_unindexed_sensitive_spans(text: str) -> list[tuple[str, str]]:
    """Detect sensitive spans in prose before async graph extraction finishes."""
    if not text:
        return []
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    for pattern, category in _HEURISTIC_NER_PATTERNS:
        for match in pattern.finditer(text):
            span = match.group(0).strip()
            if category == "Org":
                trimmed = _ORG_LEADING_STOPWORD_RE.sub("", span)
                if trimmed != span and _ORG_PHRASE_RE.fullmatch(trimmed):
                    span = trimmed
            if not span or (span.startswith("[") and span.endswith("]")):
                continue
            key = span.lower()
            if key in seen:
                continue
            seen.add(key)
            found.append((span, category))
    return found


def _compute_topological_risk(edges: Sequence[GraphEdge]) -> tuple[float, tuple[str, ...]]:
    """Score extreme hub/star topology that could act as a quasi-identifier."""
    total_edges = len(edges)
    if total_edges < _TOPO_MIN_EDGES:
        return 0.0, ()

    degree_by_node: dict[str, int] = {}
    for edge in edges:
        src = edge.src_entity_id or edge.src_name
        dst = edge.dst_entity_id or edge.dst_name
        if src:
            degree_by_node[src] = degree_by_node.get(src, 0) + 1
        if dst and dst != src:
            degree_by_node[dst] = degree_by_node.get(dst, 0) + 1

    if not degree_by_node:
        return 0.0, ()

    max_degree = max(degree_by_node.values())
    if (max_degree / total_edges) >= _TOPO_HUB_CONCENTRATION_THRESHOLD:
        return _TOPO_STAR_RISK, ("topological_quasi_identifier_star",)
    return 0.0, ()


def _resolve_prefix(category: str) -> str:
    if category in ENTITY_TYPE_PREFIX:
        return ENTITY_TYPE_PREFIX[category]
    stripped = category.strip()
    upper = stripped.upper()
    if upper in _ALLOWED_DIRECT_PREFIXES:
        return upper
    lowered = stripped.lower()
    for key, prefix in ENTITY_TYPE_PREFIX.items():
        if key.lower() == lowered:
            return prefix
    return "ENTITY"


def _format_citation(chunk: RetrievedChunk) -> str:
    if chunk.heading_path:
        return f"{chunk.file_path}#{chunk.heading_path}"
    return chunk.file_path


def _compile_term_boundary_pattern(terms: Sequence[str]) -> re.Pattern[str] | None:
    unique_sorted = sorted(
        {term for term in terms if term},
        key=lambda item: (-len(item), item.lower()),
    )
    if not unique_sorted:
        return None
    alternatives = "|".join(re.escape(term) for term in unique_sorted)
    return re.compile(
        rf"(?P<placeholder>\[[A-Z0-9_]+\])"
        rf"|(?<![A-Za-z0-9_])(?P<term>{alternatives})(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )


class PseudonymMap:
    """Bidirectional case-insensitive map between sensitive originals and typed tokens."""

    def __init__(self) -> None:
        self.original_to_token: dict[str, str] = {}
        self.token_to_original: dict[str, str] = {}
        self._counters: dict[str, int] = {}

    def get_or_create(self, original: str, category: str) -> str:
        """Return an existing token for ``original`` or allocate a new typed token."""
        cleaned = original.strip()
        key = cleaned.lower()
        existing = self.original_to_token.get(key)
        if existing is not None:
            return existing

        prefix = _resolve_prefix(category)
        next_index = self._counters.get(prefix, 0) + 1
        self._counters[prefix] = next_index
        token = f"[{prefix}_{next_index}]"

        self.original_to_token[key] = token
        self.token_to_original[token] = cleaned
        return token

    def register_alias(self, alias: str, token: str) -> None:
        """Map an alias to an existing ``token`` while preserving canonical casing."""
        key = alias.strip().lower()
        if not key or key in self.original_to_token:
            return
        self.original_to_token[key] = token

    def originals(self) -> list[str]:
        """Return canonical original strings in insertion order."""
        return list(self.token_to_original.values())

    def tokens(self) -> list[str]:
        """Return allocated pseudonym tokens in insertion order."""
        return list(self.token_to_original.keys())


@dataclass(frozen=True)
class PseudonymizedChunk:
    """A single chunk with opaque reference ID and pseudonymized content."""

    ref_id: str
    original_citation: str
    block_id: str
    block_hash: str
    pseudonymized_content: str


@dataclass(frozen=True)
class PseudonymizedBundle:
    """Outbound split-trust payload alongside the local-only re-hydration map."""

    pseudonymized_query: str
    chunks: list[PseudonymizedChunk]
    pseudonym_map: PseudonymMap
    ref_to_citation: dict[str, str]
    redacted_secrets_count: int

    def outbound_text(self) -> str:
        """Concatenate query and pseudonymized chunk texts for inspection or egress."""
        parts = [
            self.pseudonymized_query,
            *(chunk.pseudonymized_content for chunk in self.chunks),
        ]
        return "\n\n".join(parts)


@dataclass(frozen=True)
class LeakageGateResult:
    """Outcome of the pre-egress leakage gate check."""

    passed: bool
    risk_score: float
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class RehydratedResponse:
    """Cloud answer re-hydrated locally with verified and unverified citations."""

    answer: str
    verified_citations: list[str]
    unverified_citations: list[str]


class SplitTrustProcessor:
    """Pseudonymizes queries/chunks, checks leakage gates, and re-hydrates cloud answers."""

    def __init__(
        self,
        session_secret: bytes | None = None,
        max_sessions: int = 128,
    ) -> None:
        self._secret: bytes = (
            session_secret if session_secret is not None else secrets.token_bytes(32)
        )
        self._max_sessions = max(1, max_sessions)
        self._sessions: OrderedDict[str, PseudonymMap] = OrderedDict()

    def _get_pseudonym_map(self, session_id: str | None) -> PseudonymMap:
        if session_id is None:
            return PseudonymMap()
        session_key = hmac.new(
            self._secret,
            session_id.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        existing = self._sessions.get(session_key)
        if existing is not None:
            self._sessions.move_to_end(session_key)
            return existing
        mapping = PseudonymMap()
        self._sessions[session_key] = mapping
        while len(self._sessions) > self._max_sessions:
            self._sessions.popitem(last=False)
        return mapping

    def _pseudonymize_text(
        self,
        text: str,
        pseudonym_map: PseudonymMap,
        term_pattern: re.Pattern[str] | None,
        path_to_ref: dict[str, str],
        path_pattern: re.Pattern[str] | None,
    ) -> str:
        # 1. Replace raw chunk file paths with opaque [REF_N] identifiers.
        if path_pattern is not None:

            def _sub_path(match: re.Match[str]) -> str:
                placeholder = match.group("placeholder")
                if placeholder is not None:
                    return placeholder
                matched_path = match.group("term")
                return path_to_ref.get(matched_path.lower(), matched_path)

            text = path_pattern.sub(_sub_path, text)

        # 2. Replace email addresses before entity names so domains never leak.
        text = _EMAIL_RE.sub(
            lambda m: pseudonym_map.get_or_create(m.group(0), "EMAIL"),
            text,
        )

        # 3. Replace registered entities, aliases, and extra sensitive terms longest-first.
        if term_pattern is not None:

            def _sub_term(match: re.Match[str]) -> str:
                placeholder = match.group("placeholder")
                if placeholder is not None:
                    return placeholder
                matched_term = match.group("term")
                token = pseudonym_map.original_to_token.get(matched_term.lower())
                return token if token is not None else matched_term

            text = term_pattern.sub(_sub_term, text)

        # 4. Replace financial and percentage metrics with [METRIC_N].
        text = _METRIC_RE.sub(
            lambda m: pseudonym_map.get_or_create(m.group(0), "METRIC"),
            text,
        )
        return text

    def pseudonymize(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        entities: Sequence[GraphEntity] = (),
        *,
        extra_sensitive_terms: Sequence[str] = (),
        extra_secret_patterns: Sequence[str] = (),
        session_id: str | None = None,
        enable_heuristic_ner: bool = True,
    ) -> PseudonymizedBundle:
        """Build a pseudonymized outbound bundle after enforcing local-only isolation."""
        # Step 1: Hard zero-egress barrier must run before any processing.
        assert_no_local_only_chunks(chunks)

        # Step 2: Scrub credentials/secrets from query, chunk content, and heading paths.
        redacted_secrets_count = 0
        query_scrub = scrub_secrets(query, extra_patterns=extra_secret_patterns)
        redacted_secrets_count += query_scrub.redaction_count
        scrubbed_query = query_scrub.scrubbed_text

        scrubbed_contents: list[str] = []
        for chunk in chunks:
            content_scrub = scrub_secrets(
                chunk.content,
                extra_patterns=extra_secret_patterns,
            )
            heading_scrub = scrub_secrets(
                chunk.heading_path,
                extra_patterns=extra_secret_patterns,
            )
            redacted_secrets_count += content_scrub.redaction_count
            redacted_secrets_count += heading_scrub.redaction_count
            scrubbed_contents.append(content_scrub.scrubbed_text)

        # Step 3: Build/reuse bidirectional pseudonym map with canonical/alias collapsing.
        pseudonym_map = self._get_pseudonym_map(session_id)
        for entity in entities:
            token = pseudonym_map.get_or_create(
                entity.canonical_name,
                entity.entity_type,
            )
            for alias in entity.aliases:
                pseudonym_map.register_alias(alias, token)

        for term in extra_sensitive_terms:
            if term.strip():
                pseudonym_map.get_or_create(term, "ORG")

        if enable_heuristic_ner:
            for span, category in detect_unindexed_sensitive_spans(scrubbed_query):
                pseudonym_map.get_or_create(span, category)
            for scrubbed_content in scrubbed_contents:
                for span, category in detect_unindexed_sensitive_spans(scrubbed_content):
                    pseudonym_map.get_or_create(span, category)

        ref_to_citation: dict[str, str] = {}
        path_to_ref: dict[str, str] = {}
        raw_paths: list[str] = []
        ref_ids: list[str] = []
        for index, chunk in enumerate(chunks, start=1):
            ref_id = f"[REF_{index}]"
            ref_ids.append(ref_id)
            ref_to_citation[ref_id] = _format_citation(chunk)
            if chunk.file_path:
                lowered_path = chunk.file_path.lower()
                if lowered_path not in path_to_ref:
                    path_to_ref[lowered_path] = ref_id
                    raw_paths.append(chunk.file_path)

        path_pattern = _compile_term_boundary_pattern(raw_paths)
        term_pattern = _compile_term_boundary_pattern(
            list(pseudonym_map.original_to_token.keys())
        )

        pseudonymized_query = self._pseudonymize_text(
            scrubbed_query,
            pseudonym_map,
            term_pattern,
            path_to_ref,
            path_pattern,
        )

        pseudo_chunks: list[PseudonymizedChunk] = []
        for chunk, ref_id, scrubbed_content in zip(
            chunks,
            ref_ids,
            scrubbed_contents,
            strict=True,
        ):
            pseudo_content = self._pseudonymize_text(
                scrubbed_content,
                pseudonym_map,
                term_pattern,
                path_to_ref,
                path_pattern,
            )
            pseudo_chunks.append(
                PseudonymizedChunk(
                    ref_id=ref_id,
                    original_citation=ref_to_citation[ref_id],
                    block_id=chunk.block_id,
                    block_hash=chunk.block_hash,
                    pseudonymized_content=pseudo_content,
                )
            )

        return PseudonymizedBundle(
            pseudonymized_query=pseudonymized_query,
            chunks=pseudo_chunks,
            pseudonym_map=pseudonym_map,
            ref_to_citation=ref_to_citation,
            redacted_secrets_count=redacted_secrets_count,
        )

    def evaluate_leakage_gate(
        self,
        bundle: PseudonymizedBundle,
        *,
        max_risk_score: float = 0.25,
        edges: Sequence[GraphEdge] = (),
    ) -> LeakageGateResult:
        """Inspect outbound bundle text and graph topology for leakage risks."""
        outbound = bundle.outbound_text()
        reasons: list[str] = []
        risk_score = 0.0

        # 1. Residual secrets / high-entropy tokens.
        for secret_reason in detect_residual_secrets(outbound):
            reasons.append(f"residual_secret:{secret_reason}")
            risk_score = 1.0

        # 2. Verbatim mapped sensitive terms (length >= 3, case-insensitive boundary match).
        for term in sorted(
            bundle.pseudonym_map.original_to_token.keys(),
            key=lambda item: (-len(item), item),
        ):
            if len(term) < 3:
                continue
            pattern = re.compile(
                rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])",
                re.IGNORECASE,
            )
            if pattern.search(outbound) is not None:
                reasons.append(f"unmasked_term:{term}")
                risk_score = 1.0

        # 3. Raw file paths from ref_to_citation still present in outbound text.
        outbound_lower = outbound.lower()
        seen_paths: set[str] = set()
        for citation in bundle.ref_to_citation.values():
            file_path = citation.split("#", 1)[0]
            if not file_path:
                continue
            lowered = file_path.lower()
            if lowered in seen_paths:
                continue
            seen_paths.add(lowered)
            if lowered in outbound_lower:
                reasons.append(f"raw_file_path:{file_path}")
                risk_score = 1.0

        # 4. Topological quasi-identifier hub/star risk.
        topo_risk, topo_reasons = _compute_topological_risk(edges)
        if topo_reasons:
            reasons.extend(topo_reasons)
            risk_score = max(risk_score, topo_risk)

        return LeakageGateResult(
            passed=risk_score <= max_risk_score,
            risk_score=risk_score,
            reasons=tuple(reasons),
        )

    def rehydrate_and_verify(
        self,
        cloud_answer: str,
        bundle: PseudonymizedBundle,
    ) -> RehydratedResponse:
        """Re-hydrate pseudonym tokens and verify ``[REF_N]`` citations against the bundle."""
        verified_citations: list[str] = []
        verified_seen: set[str] = set()
        unverified_citations: list[str] = []
        unverified_seen: set[str] = set()

        # Verify citations first so restored original text cannot be mis-read as [REF_N].
        def _replace_ref(match: re.Match[str]) -> str:
            ref_token = match.group(0)
            citation = bundle.ref_to_citation.get(ref_token)
            if citation is not None:
                if citation not in verified_seen:
                    verified_seen.add(citation)
                    verified_citations.append(citation)
                return f"[{citation}]"
            if ref_token not in unverified_seen:
                unverified_seen.add(ref_token)
                unverified_citations.append(ref_token)
            return "[UNVERIFIED_CITATION]"

        answer = _REF_TOKEN_RE.sub(_replace_ref, cloud_answer)

        # Single-pass re-hydration avoids cascading substitution.
        token_to_original = bundle.pseudonym_map.token_to_original
        if token_to_original:

            def _replace_token(match: re.Match[str]) -> str:
                token = match.group(0)
                original = token_to_original.get(token)
                return original if original is not None else token

            answer = _PLACEHOLDER_TOKEN_RE.sub(_replace_token, answer)

        return RehydratedResponse(
            answer=answer,
            verified_citations=verified_citations,
            unverified_citations=unverified_citations,
        )
