"""Phase 10 Corrective Multi-Query Decomposition Planner and Coverage RRF."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from daemon.retrieval.pipeline import RetrievedChunk

QueryIntent = Literal["single", "comparison", "multi_entity", "temporal_evolution"]

_COMPARISON_PREFIX_RE = re.compile(
    r"(?:compare|difference(?:s)?\s+between)\s+(.+?)\s+(?:and|vs\.?|versus)\s+"
    r"(.+?)(?:[?.!]|$|\s+(?:in|for|regarding|on|across)\s+(.+))",
    re.IGNORECASE,
)
_COMPARISON_INFIX_RE = re.compile(
    r"(.+?)\s+(?:vs\.?|versus|compared\s+to)\s+(.+?)(?:[?.!]|$)",
    re.IGNORECASE,
)
_TRAILING_TOPIC_RE = re.compile(
    r"^(.+?)\s+(?:in|for|regarding|on|across)\s+(.+)$",
    re.IGNORECASE,
)
_COMPARISON_CUE_RE = re.compile(
    r"\b(?:compare|compared|differ|difference|differences|vs\.?|versus|between)\b",
    re.IGNORECASE,
)
_MULTI_CLAUSE_SPLIT_RE = re.compile(
    r"\s*(?:;|\band\s+also\b|\bas\s+well\s+as\b|,\s*and\s+how\b|,\s*and\s+which\b)\s*",
    re.IGNORECASE,
)
_TEMPORAL_CUE_RE = re.compile(
    r"\b(?:evolved|history\s+of|changed\s+from|superseded|before\s+and\s+after)\b",
    re.IGNORECASE,
)
_LEADING_INTERROGATIVE_RE = re.compile(
    r"^(?:how\s+(?:has|have|did|does|do)|what\s+(?:is|are|was|were)(?:\s+the)?|"
    r"please\s+|explain\s+(?:the\s+)?|describe\s+(?:the\s+)?)\s*",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_VERSION_TOKEN_RE = re.compile(r"^v?\d+(?:\.\d+)*$", re.IGNORECASE)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "are",
        "but",
        "not",
        "you",
        "all",
        "can",
        "had",
        "her",
        "was",
        "one",
        "our",
        "out",
        "has",
        "have",
        "been",
        "were",
        "their",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "how",
        "why",
        "with",
        "this",
        "that",
        "these",
        "those",
        "from",
        "into",
        "about",
        "over",
        "under",
        "between",
        "through",
        "during",
        "above",
        "below",
        "does",
        "did",
        "will",
        "would",
        "could",
        "should",
        "may",
        "might",
        "must",
        "shall",
        "also",
        "more",
        "most",
        "some",
        "such",
        "than",
        "then",
        "them",
        "they",
        "its",
        "very",
        "just",
        "only",
        "other",
        "each",
        "both",
        "same",
        "differ",
        "different",
        "compare",
        "compared",
        "comparison",
        "difference",
        "differences",
        "versus",
        "terms",
        "regarding",
        "across",
        "please",
        "explain",
        "describe",
    }
)


@dataclass(frozen=True)
class QueryPlan:
    """Structured decomposition plan emitted by :class:`QueryPlanner`."""

    original_query: str
    intent: QueryIntent
    sub_queries: tuple[str, ...]
    compared_targets: tuple[str, ...] = ()


def _clean_fragment(text: str) -> str:
    return text.strip(" \t\r\n?.!,;:")


def _dedupe_preserve_order(items: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        cleaned = _clean_fragment(item)
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
    return tuple(out)


def _extract_content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in _TOKEN_RE.findall(text.lower())
        if len(tok) >= 3 and tok not in _STOPWORDS
    }


def _strip_leading_terms_of(topic: str) -> str:
    cleaned = _clean_fragment(topic)
    return re.sub(r"^terms\s+of\s+", "", cleaned, flags=re.IGNORECASE).strip()


def _split_target_and_topic(
    lhs: str,
    rhs: str,
    explicit_topic: str | None,
    matched_entity_names: Sequence[str],
) -> tuple[str, str, str]:
    target1 = _clean_fragment(lhs)
    target2 = _clean_fragment(rhs)
    topic = _strip_leading_terms_of(explicit_topic) if explicit_topic else ""

    if not topic:
        trailing = _TRAILING_TOPIC_RE.match(target2)
        if trailing:
            target2 = _clean_fragment(trailing.group(1))
            topic = _strip_leading_terms_of(trailing.group(2))

    if not topic and matched_entity_names:
        rhs_lower = target2.lower()
        for name in sorted(matched_entity_names, key=len, reverse=True):
            name_clean = _clean_fragment(name)
            name_lower = name_clean.lower()
            if (
                name_clean
                and rhs_lower.startswith(name_lower)
                and len(target2) > len(name_clean)
                and target2[len(name_clean)].isspace()
            ):
                target2 = target2[: len(name_clean)].strip()
                topic = _clean_fragment(rhs[len(name_clean) :])
                break

    if not topic:
        lhs_words = target1.split()
        rhs_words = target2.split()
        if len(lhs_words) >= 2 and len(rhs_words) > len(lhs_words):
            lhs_prefix = [w.lower() for w in lhs_words[:-1]]
            rhs_prefix = [w.lower() for w in rhs_words[: len(lhs_words) - 1]]
            parallel_versions = bool(
                _VERSION_TOKEN_RE.match(lhs_words[-1])
                and _VERSION_TOKEN_RE.match(rhs_words[len(lhs_words) - 1])
            )
            if lhs_prefix == rhs_prefix or parallel_versions:
                target2 = " ".join(rhs_words[: len(lhs_words)])
                topic = " ".join(rhs_words[len(lhs_words) :])

    return target1, target2, _clean_fragment(topic)


def _extract_shared_topic(query: str, entity_names: Sequence[str]) -> str:
    entity_tokens: set[str] = set()
    for name in entity_names:
        for tok in _TOKEN_RE.findall(name.lower()):
            entity_tokens.add(tok)

    kept: list[str] = []
    seen: set[str] = set()
    for tok in _TOKEN_RE.findall(query.lower()):
        if len(tok) < 3 or tok in _STOPWORDS or tok in entity_tokens:
            continue
        if tok in seen:
            continue
        seen.add(tok)
        kept.append(tok)
    return " ".join(kept)


class QueryPlanner:
    """Decomposes complex queries into balanced, focused sub-queries."""

    def plan(
        self,
        query: str,
        *,
        matched_entity_names: Sequence[str] = (),
    ) -> QueryPlan:
        """Analyze ``query`` and return a :class:`QueryPlan`."""
        cleaned = query.strip()
        if not cleaned:
            return QueryPlan(
                original_query=query,
                intent="single",
                sub_queries=(query,),
            )

        unique_entities = _dedupe_preserve_order(matched_entity_names)

        # 1. Explicit comparison patterns.
        prefix_match = _COMPARISON_PREFIX_RE.search(cleaned)
        if prefix_match is not None:
            t1, t2, topic = _split_target_and_topic(
                prefix_match.group(1),
                prefix_match.group(2),
                prefix_match.group(3),
                unique_entities,
            )
            if t1 and t2 and t1.lower() != t2.lower():
                sub_queries = _dedupe_preserve_order(
                    [f"{t1} {topic}".strip(), f"{t2} {topic}".strip()]
                )
                return QueryPlan(
                    original_query=query,
                    intent="comparison",
                    sub_queries=sub_queries,
                    compared_targets=(t1, t2),
                )

        infix_match = _COMPARISON_INFIX_RE.search(cleaned)
        if infix_match is not None:
            lhs = _LEADING_INTERROGATIVE_RE.sub("", infix_match.group(1))
            t1, t2, topic = _split_target_and_topic(
                lhs,
                infix_match.group(2),
                None,
                unique_entities,
            )
            if t1 and t2 and t1.lower() != t2.lower():
                sub_queries = _dedupe_preserve_order(
                    [f"{t1} {topic}".strip(), f"{t2} {topic}".strip()]
                )
                return QueryPlan(
                    original_query=query,
                    intent="comparison",
                    sub_queries=sub_queries,
                    compared_targets=(t1, t2),
                )

        # Entity-backed comparison detection.
        if len(unique_entities) >= 2 and _COMPARISON_CUE_RE.search(cleaned) is not None:
            targets = unique_entities[:4]
            shared_topic = _extract_shared_topic(cleaned, targets)
            sub_queries = _dedupe_preserve_order(
                [f"{ent} {shared_topic}".strip() for ent in targets]
            )
            if len(sub_queries) >= 2:
                return QueryPlan(
                    original_query=query,
                    intent="comparison",
                    sub_queries=sub_queries,
                    compared_targets=targets,
                )

        # 2. Multi-clause or multi-entity decomposition.
        raw_clauses = [
            _clean_fragment(re.sub(r"^and\s+", "", part, flags=re.IGNORECASE))
            for part in _MULTI_CLAUSE_SPLIT_RE.split(cleaned)
        ]
        clauses = _dedupe_preserve_order([c for c in raw_clauses if len(c) >= 3])
        if len(clauses) >= 2:
            return QueryPlan(
                original_query=query,
                intent="multi_entity",
                sub_queries=clauses[:3],
            )

        if len(unique_entities) >= 3:
            targets = unique_entities[:3]
            shared_topic = _extract_shared_topic(cleaned, targets)
            sub_queries = _dedupe_preserve_order(
                [f"{ent} {shared_topic}".strip() for ent in targets]
            )
            if len(sub_queries) >= 2:
                return QueryPlan(
                    original_query=query,
                    intent="multi_entity",
                    sub_queries=sub_queries[:3],
                    compared_targets=targets,
                )

        # 3. Temporal evolution detection.
        if _TEMPORAL_CUE_RE.search(cleaned) is not None:
            core = _TEMPORAL_CUE_RE.sub(" ", cleaned)
            core = _LEADING_INTERROGATIVE_RE.sub("", core)
            core = _clean_fragment(re.sub(r"\s+", " ", core))
            if not core:
                core = cleaned
            sub_queries = _dedupe_preserve_order(
                [cleaned, f"{core} previous historical decision"]
            )
            return QueryPlan(
                original_query=query,
                intent="temporal_evolution",
                sub_queries=sub_queries[:2],
            )

        # 4. Default single-pass query.
        return QueryPlan(
            original_query=query,
            intent="single",
            sub_queries=(query,),
        )


def fuse_subquery_chunks(
    sub_chunk_lists: Sequence[Sequence[RetrievedChunk]],
    *,
    top_k: int,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Fuse sub-query chunk lists using Sub-Query Coverage RRF.

    Guarantees balanced representation by first selecting the #1 highest-scoring
    non-duplicate chunk from each non-empty sub-query list in round-robin order
    (up to ``top_k``), then filling remaining slots with standard Reciprocal
    Rank Fusion deduplicated by ``block_id``.
    """
    if top_k <= 0 or not sub_chunk_lists:
        return []

    non_empty = [lst for lst in sub_chunk_lists if lst]
    if not non_empty:
        return []

    selected: list[RetrievedChunk] = []
    selected_ids: set[str] = set()

    # Step 1: Balanced top-1 pick from each non-empty sub-query list.
    for chunks in non_empty:
        if len(selected) >= top_k:
            break
        candidates = [c for c in chunks if c.block_id not in selected_ids]
        if not candidates:
            continue
        best = max(candidates, key=lambda c: c.score)
        selected.append(best)
        selected_ids.add(best.block_id)

    if len(selected) >= top_k:
        return selected

    # Step 2: Fill remaining slots using Reciprocal Rank Fusion.
    rrf_scores: dict[str, float] = {}
    best_by_id: dict[str, RetrievedChunk] = {}

    for chunks in non_empty:
        seen_in_list: set[str] = set()
        rank = 0
        for chunk in chunks:
            if chunk.block_id in seen_in_list:
                continue
            seen_in_list.add(chunk.block_id)
            rank += 1
            if chunk.block_id in selected_ids:
                continue
            rrf_scores[chunk.block_id] = rrf_scores.get(chunk.block_id, 0.0) + (
                1.0 / float(rrf_k + rank)
            )
            prev = best_by_id.get(chunk.block_id)
            if prev is None or chunk.score > prev.score:
                best_by_id[chunk.block_id] = chunk

    ranked_ids = sorted(
        rrf_scores.keys(),
        key=lambda bid: (-rrf_scores[bid], -best_by_id[bid].score, bid),
    )
    for bid in ranked_ids:
        if len(selected) >= top_k:
            break
        selected.append(best_by_id[bid])
        selected_ids.add(bid)

    return selected


def compute_retrieval_coverage(
    query: str,
    chunks: Sequence[RetrievedChunk],
) -> float:
    """Return fraction ``[0.0, 1.0]`` of query content tokens covered by ``chunks``."""
    query_tokens = _extract_content_tokens(query)
    if not query_tokens:
        return 1.0
    if not chunks:
        return 0.0

    doc_tokens: set[str] = set()
    for chunk in chunks:
        text = f"{chunk.heading_path} {chunk.content}".lower()
        doc_tokens.update(_TOKEN_RE.findall(text))

    return len(query_tokens & doc_tokens) / float(len(query_tokens))
