"""Heading-scoped SHA-256 block chunker for parsed documents."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from daemon.ingestion.parsers import ParsedDocument

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_TRAILING_SPACES_RE = re.compile(r"[ \t]+(?=\n|\Z)")


@dataclass(frozen=True)
class BlockCandidate:
    """A content-addressed chunk ready for indexing."""

    heading_path: str
    block_index: int
    content: str
    block_hash: str
    token_count: int
    char_start: int
    char_end: int


def normalize_content(text: str) -> str:
    """Normalize line endings and strip trailing/outer whitespace."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _TRAILING_SPACES_RE.sub("", normalized)
    return normalized.strip()


def compute_block_hash(heading_path: str, content: str) -> str:
    """Compute a stable SHA-256 digest for a heading-scoped block."""
    payload = f"{heading_path}\n{normalize_content(content)}".encode()
    return hashlib.sha256(payload).hexdigest()


def count_tokens(text: str) -> int:
    """Return a fast deterministic token count for text."""
    return len(_TOKEN_RE.findall(text))


def chunk_document(
    doc: ParsedDocument,
    *,
    max_block_tokens: int = 512,
    overlap_tokens: int = 64,
) -> list[BlockCandidate]:
    """Split a ParsedDocument into heading-scoped, content-addressed blocks."""
    if max_block_tokens < 1:
        raise ValueError(f"max_block_tokens must be >= 1, got {max_block_tokens}")
    if overlap_tokens < 0:
        raise ValueError(f"overlap_tokens must be >= 0, got {overlap_tokens}")

    stride = max(1, max_block_tokens - overlap_tokens)
    blocks: list[BlockCandidate] = []
    block_index = 0

    for section in doc.sections:
        if not section.content.strip():
            continue

        matches = list(_TOKEN_RE.finditer(section.content))
        total_tokens = len(matches)
        if total_tokens == 0:
            continue

        if total_tokens <= max_block_tokens:
            blocks.append(
                BlockCandidate(
                    heading_path=section.heading_path,
                    block_index=block_index,
                    content=section.content,
                    block_hash=compute_block_hash(section.heading_path, section.content),
                    token_count=total_tokens,
                    char_start=section.char_start,
                    char_end=section.char_end,
                )
            )
            block_index += 1
            continue

        part_num = 1
        start_tok = 0
        while start_tok < total_tokens:
            end_tok = min(start_tok + max_block_tokens, total_tokens)
            local_start = matches[start_tok].start()
            local_end = matches[end_tok - 1].end()
            chunk_content = section.content[local_start:local_end]
            part_heading = f"{section.heading_path} [part {part_num}]"

            blocks.append(
                BlockCandidate(
                    heading_path=part_heading,
                    block_index=block_index,
                    content=chunk_content,
                    block_hash=compute_block_hash(part_heading, chunk_content),
                    token_count=end_tok - start_tok,
                    char_start=section.char_start + local_start,
                    char_end=section.char_start + local_end,
                )
            )
            block_index += 1
            part_num += 1

            if end_tok == total_tokens:
                break
            start_tok += stride

    return blocks
