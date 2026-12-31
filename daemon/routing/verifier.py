"""Sentence-level claim support and citation entailment verification."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from daemon.retrieval.pipeline import RetrievedChunk

_CITATION_RE = re.compile(
    r"\[([^[\]]+#[^[\]]+|REF_\d+|[^[\]\s]+\.(?:md|pdf|txt|py|ts|js|sql))\]"
)
_PLACEHOLDER_RE = re.compile(r"\x00(\d+)\x00")
_UNVERIFIED_MARKER = "[UNVERIFIED_CITATION]"
_LITERAL_UNVERIFIED_RE = re.compile(r"\[UNVERIFIED_CITATION\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_./-])(\d+(?:,\d{3})*(?:\.\d+)?)(?:[A-Za-z%]+)?")
_CODE_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])(err_[a-z0-9_]+|rfc-\d+|v\d+(?:\.\d+)*)",
    re.IGNORECASE,
)

_REFUSAL_PHRASES: tuple[str, ...] = (
    "insufficient evidence",
    "not found in local knowledge base",
    "not in the local knowledge base",
    "no relevant information",
    "no supporting evidence",
    "unable to find",
    "cannot find",
    "not enough information",
    "do not have enough information",
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "aren",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "cannot",
        "could",
        "couldn",
        "did",
        "didn",
        "do",
        "does",
        "doesn",
        "doing",
        "don",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "hadn",
        "has",
        "hasn",
        "have",
        "haven",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "isn",
        "it",
        "its",
        "itself",
        "just",
        "ll",
        "me",
        "more",
        "most",
        "must",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "re",
        "s",
        "same",
        "she",
        "should",
        "shouldn",
        "so",
        "some",
        "such",
        "t",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "use",
        "used",
        "uses",
        "using",
        "ve",
        "very",
        "was",
        "wasn",
        "we",
        "were",
        "weren",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "won",
        "would",
        "wouldn",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)


@dataclass(frozen=True)
class ClaimVerification:
    """Verification outcome for a single substantive answer sentence."""

    sentence: str
    supported: bool
    support_score: float
    best_citation: str | None
    invalid_citations: tuple[str, ...]


@dataclass(frozen=True)
class VerificationReport:
    """Aggregate verification report for a generated answer."""

    cleaned_answer: str
    claim_support_ratio: float
    nonconformity_score: float
    verified_citations: list[str]
    stripped_citations: list[str]
    needs_escalation: bool
    claims: list[ClaimVerification]


def _content_tokens(text: str) -> list[str]:
    return [
        token
        for token in _TOKEN_RE.findall(text.lower())
        if len(token) >= 3 and token not in _STOPWORDS
    ]


def _extract_identifiers(text: str) -> set[str]:
    identifiers: set[str] = set()
    for match in _CODE_ID_RE.finditer(text):
        identifiers.add(match.group(1).lower())
    for match in _NUMBER_RE.finditer(text):
        identifiers.add(match.group(1).replace(",", ""))
    return identifiers


def _strip_markers(text: str) -> str:
    text = _PLACEHOLDER_RE.sub(" ", text)
    text = _CITATION_RE.sub(" ", text)
    return _LITERAL_UNVERIFIED_RE.sub(" ", text)


class ClaimVerifier:
    """Verify sentence support and citations against retrieved chunks."""

    def __init__(
        self,
        *,
        min_sentence_support: float = 0.35,
        min_overall_support: float = 0.65,
    ) -> None:
        self.min_sentence_support = min_sentence_support
        self.min_overall_support = min_overall_support

    def _build_valid_citation_map(
        self, chunks: Sequence[RetrievedChunk]
    ) -> dict[str, str]:
        valid: dict[str, str] = {}
        for idx, chunk in enumerate(chunks, start=1):
            canonical = chunk.citation
            valid.setdefault(f"REF_{idx}", canonical)
            basename = Path(chunk.file_path).name
            for candidate in (
                chunk.citation,
                chunk.file_path,
                basename,
                f"{basename}#{chunk.heading_path}",
            ):
                if candidate:
                    valid.setdefault(candidate, canonical)
        return valid

    def _clean_citations(
        self, answer: str, valid_map: dict[str, str]
    ) -> tuple[str, list[str], list[str]]:
        verified: list[str] = []
        verified_seen: set[str] = set()
        stripped: list[str] = []
        stripped_index: dict[str, int] = {}

        def _replace(match: re.Match[str]) -> str:
            inner = match.group(1)
            canonical = valid_map.get(inner)
            if canonical is not None:
                if canonical not in verified_seen:
                    verified_seen.add(canonical)
                    verified.append(canonical)
                return match.group(0)
            idx = stripped_index.get(inner)
            if idx is None:
                idx = len(stripped)
                stripped_index[inner] = idx
                stripped.append(inner)
            return f"\x00{idx}\x00"

        cleaned = _CITATION_RE.sub(_replace, answer)
        return cleaned, verified, stripped

    def verify(
        self,
        query: str,
        answer: str,
        chunks: Sequence[RetrievedChunk],
    ) -> VerificationReport:
        lowered_answer = answer.casefold()
        if any(phrase in lowered_answer for phrase in _REFUSAL_PHRASES):
            return VerificationReport(
                cleaned_answer=answer,
                claim_support_ratio=1.0,
                nonconformity_score=0.0,
                verified_citations=[],
                stripped_citations=[],
                needs_escalation=False,
                claims=[],
            )

        valid_map = self._build_valid_citation_map(chunks)
        temp_cleaned, verified_citations, stripped_citations = self._clean_citations(
            answer, valid_map
        )
        cleaned_answer = _PLACEHOLDER_RE.sub(_UNVERIFIED_MARKER, temp_cleaned)

        if not chunks:
            return VerificationReport(
                cleaned_answer=cleaned_answer,
                claim_support_ratio=0.0,
                nonconformity_score=1.0,
                verified_citations=[],
                stripped_citations=stripped_citations,
                needs_escalation=True,
                claims=[],
            )

        query_tokens = set(_content_tokens(query))
        query_identifiers = _extract_identifiers(query)
        chunk_tokens: list[set[str]] = []
        reference_identifiers: set[str] = set(query_identifiers)
        for chunk in chunks:
            chunk_text = f"{chunk.heading_path} {chunk.content}"
            chunk_tokens.append(set(_content_tokens(chunk_text)) | query_tokens)
            reference_identifiers.update(_extract_identifiers(chunk_text))

        claims: list[ClaimVerification] = []
        for raw_sentence in _SENTENCE_SPLIT_RE.split(temp_cleaned):
            if not raw_sentence.strip():
                continue

            invalid_citations = tuple(
                dict.fromkeys(
                    stripped_citations[int(match.group(1))]
                    for match in _PLACEHOLDER_RE.finditer(raw_sentence)
                    if int(match.group(1)) < len(stripped_citations)
                )
            )
            sentence_display = _PLACEHOLDER_RE.sub(
                _UNVERIFIED_MARKER, raw_sentence
            ).strip()
            token_source = _strip_markers(raw_sentence)
            content_tokens = _content_tokens(token_source)
            if len(content_tokens) < 3:
                continue

            sentence_token_set = set(content_tokens)
            best_overlap = 0.0
            best_chunk: RetrievedChunk | None = None
            for chunk, tokens in zip(chunks, chunk_tokens, strict=True):
                overlap = len(sentence_token_set & tokens) / len(sentence_token_set)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_chunk = chunk

            sentence_identifiers = _extract_identifiers(token_source)
            if sentence_identifiers - reference_identifiers:
                support_score = best_overlap * 0.25
            else:
                support_score = best_overlap
            support_score = round(max(0.0, min(1.0, support_score)), 6)

            supported = (
                support_score >= self.min_sentence_support
                and len(invalid_citations) == 0
            )
            best_citation = (
                best_chunk.citation
                if best_chunk is not None and best_overlap > 0.0
                else None
            )
            claims.append(
                ClaimVerification(
                    sentence=sentence_display,
                    supported=supported,
                    support_score=support_score,
                    best_citation=best_citation,
                    invalid_citations=invalid_citations,
                )
            )

        if claims:
            supported_count = sum(1 for claim in claims if claim.supported)
            claim_support_ratio = supported_count / len(claims)
        elif stripped_citations:
            claim_support_ratio = 0.0
        else:
            claim_support_ratio = 1.0

        nonconformity_score = round(
            max(0.0, min(1.0, 1.0 - claim_support_ratio)), 6
        )
        needs_escalation = (
            claim_support_ratio < self.min_overall_support
            or len(stripped_citations) > 0
        )
        return VerificationReport(
            cleaned_answer=cleaned_answer,
            claim_support_ratio=claim_support_ratio,
            nonconformity_score=nonconformity_score,
            verified_citations=verified_citations,
            stripped_citations=stripped_citations,
            needs_escalation=needs_escalation,
            claims=claims,
        )
