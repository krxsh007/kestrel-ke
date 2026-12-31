"""Document parsers for Markdown, PDF, plain text, and web clips."""

from __future__ import annotations

import datetime as dt
import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Literal

import pymupdf
import yaml
from markdown_it import MarkdownIt

from daemon.config import PrivacyLevel
from daemon.ingestion.code_ast import (
    CODE_EXTENSIONS,
    ExtractedCodeSymbol,
    parse_code_symbols,
)

SourceType = Literal["markdown", "pdf", "txt", "web_clip", "code"]

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".md", ".markdown", ".pdf", ".txt", ".py", ".ts", ".tsx", ".js", ".jsx", ".sql"}
)

_PRIVACY_RANK: dict[PrivacyLevel, int] = {
    "standard": 0,
    "confidential": 1,
    "local_only": 2,
}

_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
_EMPTY_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n---[ \t]*(?:\r?\n|\Z)")
_LINE_BREAK_RE = re.compile(r"\r\n|\r|\n")
_INLINE_TAG_RE = re.compile(r"(?:(?<=^)|(?<=[\s(\[,;:]))#([A-Za-z][A-Za-z0-9_/-]*)")
_WIKILINK_RE = re.compile(r"\[\[([^\[\]|]+?)(?:\|[^\[\]]*)?\]\]")
_INLINE_CODE_RE = re.compile(r"(`+)(?!`)(.*?)(?<!`)\1(?!`)", re.DOTALL)
_FENCE_OPEN_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")
_HTML_DETECT_RE = re.compile(
    r"<\s*(?:html|head|body|div|p|article|section|h[1-6]|br|ul|ol|li|script|style)\b[^>]*>",
    re.IGNORECASE,
)
_PDF_DATE_RE = re.compile(
    r"^(?:D:)?(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?(Z|[+-]\d{2}'?\d{2}'?)?"
)
_MULTI_BLANK_RE = re.compile(r"\n{3,}")
_TIMESTAMP_KEYS: tuple[str, ...] = ("doc_timestamp", "updated", "date", "created")
_MAX_HEADING_LEVEL = 4

_MD = MarkdownIt("commonmark")


class ParseError(Exception):
    """Raised when a document cannot be read or parsed."""


@dataclass(frozen=True)
class ParsedSection:
    """A heading-scoped (or page-scoped) section extracted from a document."""

    heading_path: str
    content: str
    char_start: int
    char_end: int


@dataclass(frozen=True)
class ParsedDocument:
    """Normalized representation of a parsed source document."""

    path: str
    source_type: SourceType
    title: str
    raw_text: str
    file_hash: str
    sections: list[ParsedSection]
    frontmatter: dict[str, Any]
    wikilinks: list[str]
    tags: list[str]
    doc_timestamp: str | None
    privacy_level: PrivacyLevel
    code_symbols: tuple[ExtractedCodeSymbol, ...] = ()


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _strip_code_fences_and_inline(text: str) -> str:
    """Remove fenced code blocks and inline code spans before tag/link scanning."""
    kept_lines: list[str] = []
    active_fence_char: str | None = None
    active_fence_len = 0

    for line in text.splitlines(keepends=True):
        match = _FENCE_OPEN_RE.match(line)
        if active_fence_char is None:
            if match:
                fence = match.group(1)
                active_fence_char = fence[0]
                active_fence_len = len(fence)
                continue
            kept_lines.append(line)
        else:
            if match:
                fence = match.group(1)
                rest = line[match.end() :].strip()
                if fence[0] == active_fence_char and len(fence) >= active_fence_len and not rest:
                    active_fence_char = None
                    active_fence_len = 0

    without_fences = "".join(kept_lines)
    return _INLINE_CODE_RE.sub(" ", without_fences)


def _extract_inline_tags(text: str) -> list[str]:
    cleaned = _strip_code_fences_and_inline(text)
    raw_tags = [m.group(1).lower() for m in _INLINE_TAG_RE.finditer(cleaned)]
    return _dedupe_preserve_order(raw_tags)


def _extract_wikilinks(text: str) -> list[str]:
    cleaned = _strip_code_fences_and_inline(text)
    targets = [m.group(1).strip() for m in _WIKILINK_RE.finditer(cleaned)]
    return _dedupe_preserve_order(targets)


def _normalize_tag(tag: Any) -> list[str]:
    if tag is None:
        return []
    text = str(tag).strip()
    if not text:
        return []
    if "," in text:
        parts = [p.strip().lstrip("#").lower() for p in text.split(",")]
        return [p for p in parts if p]
    return [text.lstrip("#").lower()]


def _extract_frontmatter_tags(frontmatter: dict[str, Any]) -> list[str]:
    raw_tags = frontmatter.get("tags")
    if raw_tags is None:
        return []
    collected: list[str] = []
    if isinstance(raw_tags, (list, tuple, set)):
        for item in raw_tags:
            collected.extend(_normalize_tag(item))
    elif isinstance(raw_tags, str):
        # Support either comma-separated or whitespace-separated tag lists.
        if "," in raw_tags:
            collected.extend(_normalize_tag(raw_tags))
        else:
            for part in raw_tags.split():
                collected.extend(_normalize_tag(part))
    else:
        collected.extend(_normalize_tag(raw_tags))
    return _dedupe_preserve_order(collected)


def _normalize_privacy_token(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().lstrip("#").lower().replace("-", "_")


def _classify_privacy(
    tags: Sequence[str], frontmatter: dict[str, Any] | None = None
) -> PrivacyLevel:
    normalized_tags = {_normalize_privacy_token(t) for t in tags}
    fm_values: set[str] = set()
    if frontmatter:
        for key in ("privacy", "privacy_level"):
            if key in frontmatter:
                fm_values.add(_normalize_privacy_token(frontmatter[key]))

    indicators = normalized_tags | fm_values
    if "local_only" in indicators:
        return "local_only"
    if "confidential" in indicators:
        return "confidential"
    return "standard"


def _strictest_privacy(*levels: PrivacyLevel) -> PrivacyLevel:
    return max(levels, key=lambda lvl: _PRIVACY_RANK[lvl])


def _normalize_timestamp(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, dt.datetime):
        return value.isoformat()
    if isinstance(value, dt.date):
        return value.isoformat()
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return str(value).strip() or None


def _extract_frontmatter_timestamp(frontmatter: dict[str, Any]) -> str | None:
    for key in _TIMESTAMP_KEYS:
        if key in frontmatter:
            ts = _normalize_timestamp(frontmatter[key])
            if ts is not None:
                return ts
    return None


def _parse_pdf_date(raw_date: Any) -> str | None:
    if not isinstance(raw_date, str):
        return None
    text = raw_date.strip()
    if not text:
        return None
    match = _PDF_DATE_RE.match(text)
    if not match:
        return None
    year_s, month_s, day_s, hour_s, min_s, sec_s, tz_s = match.groups()
    year = int(year_s)
    month = int(month_s) if month_s else 1
    day = int(day_s) if day_s else 1
    hour = int(hour_s) if hour_s else 0
    minute = int(min_s) if min_s else 0
    second = int(sec_s) if sec_s else 0

    tzinfo: dt.tzinfo | None = None
    if tz_s:
        if tz_s == "Z":
            tzinfo = dt.UTC
        else:
            sign = 1 if tz_s[0] == "+" else -1
            digits = tz_s[1:].replace("'", "")
            tz_h = int(digits[:2])
            tz_m = int(digits[2:4]) if len(digits) >= 4 else 0
            tzinfo = dt.timezone(dt.timedelta(hours=sign * tz_h, minutes=sign * tz_m))

    try:
        if hour_s or min_s or sec_s or tzinfo is not None:
            return dt.datetime(year, month, day, hour, minute, second, tzinfo=tzinfo).isoformat()
        return dt.date(year, month, day).isoformat()
    except ValueError:
        return None


def _extract_frontmatter(text: str) -> tuple[dict[str, Any], str, int]:
    """Parse leading YAML frontmatter, returning (metadata, body, body_char_offset)."""
    empty_match = _EMPTY_FRONTMATTER_RE.match(text)
    if empty_match:
        return {}, text[empty_match.end() :], empty_match.end()

    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text, 0

    yaml_block = match.group(1)
    try:
        loaded = yaml.safe_load(yaml_block)
    except yaml.YAMLError:
        loaded = None

    frontmatter = loaded if isinstance(loaded, dict) else {}
    return frontmatter, text[match.end() :], match.end()


def _build_line_starts(text: str) -> list[int]:
    """Compute character offsets matching markdown-it-py line numbering."""
    starts = [0]
    for match in _LINE_BREAK_RE.finditer(text):
        starts.append(match.end())
    return starts


def _line_to_offset(line_starts: list[int], line_idx: int, text_len: int) -> int:
    if line_idx <= 0:
        return 0
    if line_idx >= len(line_starts):
        return text_len
    return line_starts[line_idx]


def _heading_text(inline_token: Any) -> str:
    children = getattr(inline_token, "children", None)
    if children:
        parts: list[str] = []
        for child in children:
            if child.type in ("text", "code_inline"):
                parts.append(child.content)
            elif child.type in ("softbreak", "hardbreak"):
                parts.append(" ")
        joined = "".join(parts).strip()
        if joined:
            return joined
    return str(getattr(inline_token, "content", "")).strip()


def _make_section(
    raw_text: str, heading_path: str, raw_start: int, raw_end: int
) -> ParsedSection | None:
    slice_text = raw_text[raw_start:raw_end]
    stripped = slice_text.strip()
    if not stripped:
        return None
    leading_ws = len(slice_text) - len(slice_text.lstrip())
    trailing_ws = len(slice_text) - len(slice_text.rstrip())
    char_start = raw_start + leading_ws
    char_end = raw_end - trailing_ws
    return ParsedSection(
        heading_path=heading_path,
        content=raw_text[char_start:char_end],
        char_start=char_start,
        char_end=char_end,
    )


def parse_markdown(
    text: str, path: str, *, raw_bytes: bytes | None = None
) -> ParsedDocument:
    """Parse a Markdown document into heading-scoped sections and metadata."""
    digest_bytes = raw_bytes if raw_bytes is not None else text.encode("utf-8")
    file_hash = _sha256_hex(digest_bytes)

    frontmatter, body, body_offset = _extract_frontmatter(text)
    fm_tags = _extract_frontmatter_tags(frontmatter)
    inline_tags = _extract_inline_tags(body)
    tags = _dedupe_preserve_order([*fm_tags, *inline_tags])
    wikilinks = _extract_wikilinks(body)
    doc_timestamp = _extract_frontmatter_timestamp(frontmatter)
    privacy_level = _classify_privacy(tags, frontmatter)

    fm_title_raw = frontmatter.get("title")
    fm_title = str(fm_title_raw).strip() if isinstance(fm_title_raw, str) else ""
    fallback_title = Path(path).stem or path

    tokens = _MD.parse(body)
    line_starts = _build_line_starts(body)
    body_len = len(body)

    headings: list[tuple[int, str, int, int]] = []
    first_h1: str | None = None

    for idx, token in enumerate(tokens):
        if token.type != "heading_open":
            continue
        level = int(token.tag[1])
        if level > _MAX_HEADING_LEVEL:
            continue
        token_map = token.map
        if token_map is None:
            continue
        start_line, end_line = token_map
        heading_title = (
            _heading_text(tokens[idx + 1])
            if idx + 1 < len(tokens) and tokens[idx + 1].type == "inline"
            else ""
        )
        if level == 1 and first_h1 is None and heading_title:
            first_h1 = heading_title
        h_start = body_offset + _line_to_offset(line_starts, start_line, body_len)
        h_end = body_offset + _line_to_offset(line_starts, end_line, body_len)
        headings.append((level, heading_title, h_start, h_end))

    doc_title = fm_title or first_h1 or fallback_title
    sections: list[ParsedSection] = []

    if not headings:
        single = _make_section(text, doc_title, body_offset, len(text))
        if single is not None:
            sections.append(single)
    else:
        preamble_heading = fm_title or "Overview"
        preamble = _make_section(text, preamble_heading, body_offset, headings[0][2])
        if preamble is not None:
            sections.append(preamble)

        heading_stack: list[tuple[int, str]] = []
        for idx, (level, h_title, _h_start, h_body_start) in enumerate(headings):
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, h_title or f"Section {idx + 1}"))
            heading_path = " > ".join(name for _, name in heading_stack)
            section_end = headings[idx + 1][2] if idx + 1 < len(headings) else len(text)
            section = _make_section(text, heading_path, h_body_start, section_end)
            if section is not None:
                sections.append(section)

    return ParsedDocument(
        path=path,
        source_type="markdown",
        title=doc_title,
        raw_text=text,
        file_hash=file_hash,
        sections=sections,
        frontmatter=frontmatter,
        wikilinks=wikilinks,
        tags=tags,
        doc_timestamp=doc_timestamp,
        privacy_level=privacy_level,
    )


def parse_pdf(path: Path) -> ParsedDocument:
    """Parse a PDF document into page-scoped sections using PyMuPDF."""
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise ParseError(f"Failed to parse PDF {path}: {exc}") from exc

    file_hash = _sha256_hex(raw_bytes)

    try:
        with pymupdf.open(stream=raw_bytes, filetype="pdf") as pdf_doc:
            if pdf_doc.is_encrypted and not pdf_doc.authenticate(""):
                raise ValueError("PDF is encrypted")
            if pdf_doc.page_count == 0:
                raise ValueError("PDF contains 0 pages")

            metadata = pdf_doc.metadata or {}
            page_texts: list[str] = []
            for page in pdf_doc:
                page_texts.append(page.get_text("text") or "")
    except ParseError:
        raise
    except Exception as exc:
        raise ParseError(f"Failed to parse PDF {path}: {exc}") from exc

    raw_parts: list[str] = []
    sections: list[ParsedSection] = []
    cursor = 0
    for page_num, page_text in enumerate(page_texts, start=1):
        if raw_parts:
            raw_parts.append("\n\n")
            cursor += 2
        part_start = cursor
        raw_parts.append(page_text)
        cursor += len(page_text)
        section = _make_section("".join(raw_parts), f"Page {page_num}", part_start, cursor)
        if section is not None:
            sections.append(section)

    raw_text = "".join(raw_parts)
    meta_title = metadata.get("title")
    title = (
        meta_title.strip()
        if isinstance(meta_title, str) and meta_title.strip()
        else (path.stem or str(path))
    )
    doc_timestamp = _parse_pdf_date(metadata.get("modDate")) or _parse_pdf_date(
        metadata.get("creationDate")
    )
    tags = _extract_inline_tags(raw_text)
    wikilinks = _extract_wikilinks(raw_text)
    privacy_level = _classify_privacy(tags)

    frontmatter: dict[str, Any] = {
        k: v for k, v in metadata.items() if isinstance(v, str) and v.strip()
    }

    return ParsedDocument(
        path=str(path),
        source_type="pdf",
        title=title,
        raw_text=raw_text,
        file_hash=file_hash,
        sections=sections,
        frontmatter=frontmatter,
        wikilinks=wikilinks,
        tags=tags,
        doc_timestamp=doc_timestamp,
        privacy_level=privacy_level,
    )


def parse_text(
    text: str, path: str, *, raw_bytes: bytes | None = None
) -> ParsedDocument:
    """Parse a plain text document into a single section."""
    digest_bytes = raw_bytes if raw_bytes is not None else text.encode("utf-8")
    file_hash = _sha256_hex(digest_bytes)
    title = Path(path).stem or path
    tags = _extract_inline_tags(text)
    wikilinks = _extract_wikilinks(text)
    privacy_level = _classify_privacy(tags)

    sections: list[ParsedSection] = []
    single = _make_section(text, title, 0, len(text))
    if single is not None:
        sections.append(single)

    return ParsedDocument(
        path=path,
        source_type="txt",
        title=title,
        raw_text=text,
        file_hash=file_hash,
        sections=sections,
        frontmatter={},
        wikilinks=wikilinks,
        tags=tags,
        doc_timestamp=None,
        privacy_level=privacy_level,
    )


def parse_code_file(
    text: str, path: str, *, raw_bytes: bytes | None = None
) -> ParsedDocument:
    """Parse a source code or config file into symbol-scoped sections."""
    digest_bytes = raw_bytes if raw_bytes is not None else text.encode("utf-8")
    file_hash = _sha256_hex(digest_bytes)
    suffix = Path(path).suffix.lower()
    language = CODE_EXTENSIONS.get(suffix, "")
    title = Path(path).stem or path

    symbols = parse_code_symbols(text, path)
    sections = [
        ParsedSection(
            heading_path=sym.qualified_name,
            content=sym.content,
            char_start=sym.char_start,
            char_end=sym.char_end,
        )
        for sym in symbols
        if sym.content.strip()
    ]

    # Scan raw source text so triple-backtick examples in docstrings do not hide markers.
    raw_tags = [m.group(1).lower() for m in _INLINE_TAG_RE.finditer(text)]
    tags = _dedupe_preserve_order(raw_tags)
    wikilinks = _dedupe_preserve_order([m.group(1).strip() for m in _WIKILINK_RE.finditer(text)])
    privacy_level = _classify_privacy(tags)
    frontmatter: dict[str, Any] = {"language": language} if language else {}

    return ParsedDocument(
        path=path,
        source_type="code",
        title=title,
        raw_text=text,
        file_hash=file_hash,
        sections=sections,
        frontmatter=frontmatter,
        wikilinks=wikilinks,
        tags=tags,
        doc_timestamp=None,
        privacy_level=privacy_level,
        code_symbols=tuple(symbols),
    )


def parse_file(path: Path) -> ParsedDocument:
    """Dispatch parsing based on file extension."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS and suffix not in CODE_EXTENSIONS:
        raise ParseError(f"Unsupported file extension {suffix!r} for {path}")

    if suffix == ".pdf":
        return parse_pdf(path)

    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise ParseError(f"Failed to read file {path}: {exc}") from exc

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ParseError(f"Failed to decode UTF-8 file {path}: {exc}") from exc

    if suffix in (".md", ".markdown"):
        return parse_markdown(text, str(path), raw_bytes=raw_bytes)
    if suffix in CODE_EXTENSIONS:
        return parse_code_file(text, str(path), raw_bytes=raw_bytes)
    return parse_text(text, str(path), raw_bytes=raw_bytes)


class _HTMLToMarkdownParser(HTMLParser):
    """Lightweight stdlib HTML-to-Markdown converter for web clips."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "head"})
    _BLOCK_TAGS = frozenset({"p", "div", "section", "article", "blockquote", "pre", "tr"})
    _HEADING_TAGS = {"h1": "# ", "h2": "## ", "h3": "### ", "h4": "#### "}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if lower in self._HEADING_TAGS:
            self._parts.append(f"\n\n{self._HEADING_TAGS[lower]}")
        elif lower == "br":
            self._parts.append("\n")
        elif lower == "li":
            self._parts.append("\n- ")
        elif lower in self._BLOCK_TAGS:
            self._parts.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in self._SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if lower in self._HEADING_TAGS or lower in self._BLOCK_TAGS:
            self._parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        self._parts.append(data)

    def get_markdown(self) -> str:
        text = "".join(self._parts)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        lines = [line.rstrip() for line in text.split("\n")]
        collapsed = _MULTI_BLANK_RE.sub("\n\n", "\n".join(lines))
        return collapsed.strip()


def _html_to_markdown(html: str) -> str:
    parser = _HTMLToMarkdownParser()
    parser.feed(html)
    parser.close()
    return parser.get_markdown()


def parse_web_clip(
    title: str,
    content: str,
    *,
    source_url: str | None = None,
    tags: Sequence[str] = (),
    privacy_level: PrivacyLevel = "standard",
) -> ParsedDocument:
    """Parse a web clip (HTML or Markdown) into a normalized ParsedDocument."""
    clip_key = source_url or title
    clip_hash = _sha256_hex(clip_key.encode("utf-8"))[:16]
    clip_path = f"clip://{clip_hash}"

    original_bytes = content.encode("utf-8")
    body_text = _html_to_markdown(content) if _HTML_DETECT_RE.search(content) else content
    parsed = parse_markdown(body_text, clip_path, raw_bytes=original_bytes)

    resolved_title = title.strip() or parsed.title
    merged_frontmatter = dict(parsed.frontmatter)
    if source_url:
        merged_frontmatter["source_url"] = source_url

    extra_tags: list[str] = []
    for tag in tags:
        extra_tags.extend(_normalize_tag(tag))
    merged_tags = _dedupe_preserve_order([*parsed.tags, *extra_tags])

    merged_privacy = _strictest_privacy(
        privacy_level,
        parsed.privacy_level,
        _classify_privacy(merged_tags, merged_frontmatter),
    )

    return ParsedDocument(
        path=clip_path,
        source_type="web_clip",
        title=resolved_title,
        raw_text=parsed.raw_text,
        file_hash=parsed.file_hash,
        sections=parsed.sections,
        frontmatter=merged_frontmatter,
        wikilinks=parsed.wikilinks,
        tags=merged_tags,
        doc_timestamp=parsed.doc_timestamp,
        privacy_level=merged_privacy,
    )
