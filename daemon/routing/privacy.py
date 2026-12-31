"""Phase 4 privacy enforcement and credential scrubbing for Kestrel.

Privacy Scope (PRD FR-3.3 — Honest Threat Model):
    Regex and Shannon-entropy scrubbing in this module specifically target
    structured credentials, API keys, tokens, private keys, and high-entropy
    secrets prior to outbound transmission. They are NOT a general-purpose
    natural-language PII detector. Sensitive prose, domain context, and
    confidential named entities are protected by two complementary layers:

    1. ``#local-only`` hard isolation via :func:`assert_no_local_only_chunks`,
       which unconditionally aborts any cloud egress containing local-only blocks.
    2. Split-trust pseudonymization (see :mod:`daemon.routing.split_trust`),
       which replaces confidential entities, emails, metrics, and source paths
       with opaque typed pseudonyms before synthesis and re-hydrates locally.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from daemon.retrieval.pipeline import RetrievedChunk


class LocalOnlyEgressError(RuntimeError):
    """Raised when a ``#local-only`` chunk attempts to enter a cloud egress path."""


class LeakageGateAbortError(RuntimeError):
    """Raised when a pseudonymized payload fails the pre-egress leakage gate."""


@dataclass(frozen=True)
class SecretScrubResult:
    """Result of deterministic credential scrubbing on a text payload."""

    scrubbed_text: str
    redaction_count: int
    matched_categories: tuple[str, ...]


_PLACEHOLDER_RE = re.compile(r"^\[[A-Z0-9_]+\]$")
_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_TRAILING_PUNCT = ".,:;!?)]}>\"'"
_LEADING_PUNCT = "([<{ \"'"

_PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_AWS_KEY_RE = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
_ANTHROPIC_KEY_RE = re.compile(r"\bsk-ant-[A-Za-z0-9_-]{16,}\b")
_OPENAI_KEY_RE = re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{16,}\b")
_GITHUB_TOKEN_RE = re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")
_BEARER_TOKEN_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{16,}")
_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(api[_-]?key|secret[_-]?key|access[_-]?token|password|passwd|private[_-]?token)"
    r"\s*([:=])\s*[\"']?([^\s\"']{12,})[\"']?"
)

_HIGH_ENTROPY_MIN_LEN = 28
_HIGH_ENTROPY_THRESHOLD = 4.2


def assert_no_local_only_chunks(chunks: Sequence[RetrievedChunk]) -> None:
    """Abort if any chunk is marked ``#local-only``.

    Raises:
        LocalOnlyEgressError: Naming every violating file path and block ID.
    """
    violations: list[str] = []
    for chunk in chunks:
        if chunk.is_local_only or chunk.privacy_level == "local_only":
            violations.append(f"{chunk.file_path} (block_id={chunk.block_id})")
    if violations:
        details = ", ".join(violations)
        raise LocalOnlyEgressError(
            f"Refusing cloud egress: #local-only chunk(s) detected: {details}"
        )


def shannon_entropy(text: str) -> float:
    """Compute standard base-2 Shannon entropy over characters in ``text``."""
    if not text:
        return 0.0
    length = len(text)
    counts = Counter(text)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def _is_placeholder(token: str) -> bool:
    return _PLACEHOLDER_RE.fullmatch(token) is not None


def _is_url(token: str) -> bool:
    return _URL_SCHEME_RE.match(token) is not None or "://" in token


def _has_mixed_char_classes(token: str) -> bool:
    has_digit = any(ch.isdigit() for ch in token)
    has_upper = any(ch.isupper() for ch in token)
    has_lower = any(ch.islower() for ch in token)
    return has_digit and has_upper and has_lower


def _replace_with_count(
    pattern: re.Pattern[str],
    replacement: str,
    text: str,
) -> tuple[str, int]:
    return pattern.subn(replacement, text)


def _replace_assignment(text: str) -> tuple[str, int]:
    count = 0

    def _sub(match: re.Match[str]) -> str:
        nonlocal count
        key = match.group(1)
        sep = match.group(2)
        value = match.group(3)
        if _is_placeholder(value):
            return match.group(0)
        count += 1
        return f"{key}{sep} [REDACTED_SECRET]"

    return _SECRET_ASSIGNMENT_RE.sub(_sub, text), count


def scrub_secrets(
    text: str,
    *,
    extra_patterns: Sequence[str] = (),
) -> SecretScrubResult:
    """Deterministically redact known secret formats and custom patterns from ``text``."""
    scrubbed = text
    total_count = 0
    categories: list[str] = []
    seen_categories: set[str] = set()

    def _record(category: str, count: int) -> None:
        nonlocal total_count
        if count > 0:
            total_count += count
            if category not in seen_categories:
                seen_categories.add(category)
                categories.append(category)

    static_rules: tuple[tuple[str, re.Pattern[str], str], ...] = (
        ("private_key", _PEM_PRIVATE_KEY_RE, "[REDACTED_PRIVATE_KEY]"),
        ("aws_key", _AWS_KEY_RE, "[REDACTED_AWS_KEY]"),
        ("api_key", _ANTHROPIC_KEY_RE, "[REDACTED_API_KEY]"),
        ("api_key", _OPENAI_KEY_RE, "[REDACTED_API_KEY]"),
        ("github_token", _GITHUB_TOKEN_RE, "[REDACTED_GITHUB_TOKEN]"),
        ("jwt", _JWT_RE, "[REDACTED_JWT]"),
        ("bearer_token", _BEARER_TOKEN_RE, "Bearer [REDACTED_TOKEN]"),
    )

    for category, pattern, replacement in static_rules:
        scrubbed, count = _replace_with_count(pattern, replacement, scrubbed)
        _record(category, count)

    scrubbed, assign_count = _replace_assignment(scrubbed)
    _record("secret_assignment", assign_count)

    for raw_pattern in extra_patterns:
        if not raw_pattern:
            continue
        compiled = re.compile(raw_pattern)
        scrubbed, count = _replace_with_count(compiled, "[REDACTED_CUSTOM]", scrubbed)
        _record("custom", count)

    return SecretScrubResult(
        scrubbed_text=scrubbed,
        redaction_count=total_count,
        matched_categories=tuple(categories),
    )


def _iter_entropy_candidates(text: str) -> list[str]:
    candidates: list[str] = []
    for raw in text.split():
        token = raw.lstrip(_LEADING_PUNCT).rstrip(_TRAILING_PUNCT)
        if not token or _is_url(token) or _is_placeholder(token):
            continue
        candidates.append(token)
        # Also inspect the RHS of key=value / key:value when not already stripped.
        for sep in ("=", ":"):
            if sep in token:
                lhs, rhs = token.split(sep, 1)
                rhs_clean = rhs.lstrip("\"'").rstrip("\"'")
                if (
                    lhs
                    and rhs_clean
                    and not _is_url(rhs_clean)
                    and not _is_placeholder(rhs_clean)
                ):
                    candidates.append(rhs_clean)
    return candidates


def detect_residual_secrets(text: str) -> list[str]:
    """Detect any unredacted credentials or high-entropy secret-like tokens in ``text``."""
    reasons: list[str] = []

    static_checks: tuple[tuple[str, re.Pattern[str]], ...] = (
        ("private_key", _PEM_PRIVATE_KEY_RE),
        ("aws_key", _AWS_KEY_RE),
        ("api_key", _ANTHROPIC_KEY_RE),
        ("api_key", _OPENAI_KEY_RE),
        ("github_token", _GITHUB_TOKEN_RE),
        ("jwt", _JWT_RE),
        ("bearer_token", _BEARER_TOKEN_RE),
    )
    seen_categories: set[str] = set()
    for category, pattern in static_checks:
        if pattern.search(text) is not None and category not in seen_categories:
            seen_categories.add(category)
            reasons.append(f"matched_{category}")

    for match in _SECRET_ASSIGNMENT_RE.finditer(text):
        if not _is_placeholder(match.group(3)):
            if "secret_assignment" not in seen_categories:
                seen_categories.add("secret_assignment")
                reasons.append("matched_secret_assignment")
            break

    flagged_tokens: set[str] = set()
    for candidate in _iter_entropy_candidates(text):
        if len(candidate) < _HIGH_ENTROPY_MIN_LEN:
            continue
        if candidate in flagged_tokens:
            continue
        if not _has_mixed_char_classes(candidate):
            continue
        entropy = shannon_entropy(candidate)
        if entropy >= _HIGH_ENTROPY_THRESHOLD:
            flagged_tokens.add(candidate)
            preview = candidate[:6]
            reasons.append(
                f"high_entropy_token(prefix={preview}...,len={len(candidate)},entropy={entropy:.2f})"
            )

    return reasons
