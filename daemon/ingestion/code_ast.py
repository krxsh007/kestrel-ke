"""Polyglot code and schema AST symbol parser.

Extracts symbol-scoped source blocks from Python, TypeScript / JavaScript, SQL,
YAML, and TOML files with exact line and character spans.
"""

from __future__ import annotations

import ast
import bisect
import io
import re
import textwrap
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

SymbolKind = Literal[
    "function", "class", "method", "interface", "table", "config", "module"
]

CODE_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".sql": "sql",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
}

_PyFunction = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True)
class ExtractedCodeSymbol:
    """A symbol-scoped block extracted from a source file."""

    symbol_name: str
    qualified_name: str
    symbol_kind: SymbolKind
    language: str
    signature: str | None
    docstring: str | None
    imports: tuple[str, ...]
    calls: tuple[str, ...]
    references: tuple[str, ...]
    line_start: int
    line_end: int
    char_start: int
    char_end: int
    content: str


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_WIKILINK_RE = re.compile(r"\[\[([^\[\]|]+?)(?:\|[^\[\]]*)?\]\]")
_ANNOTATION_RE = re.compile(
    r"(?:^|[ \t])(?:Implements|Depends[-_ ]?On)[ \t]*:[ \t]*([^\n]+)",
    re.IGNORECASE | re.MULTILINE,
)


def normalize_identifier_phrase(name: str) -> str:
    """Split CamelCase / snake_case identifiers into lowercase words."""
    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", name)
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    text = re.sub(r"[^A-Za-z0-9]+", " ", text)
    return " ".join(text.lower().split())


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def _extract_annotations(text: str) -> list[str]:
    """Extract explicit [[wikilink]], Implements:, and Depends-On: targets."""
    if not text:
        return []
    found: list[tuple[int, list[str]]] = []
    for match in _WIKILINK_RE.finditer(text):
        target = match.group(1).split("#", 1)[0].strip()
        if target:
            found.append((match.start(), [target]))
    for match in _ANNOTATION_RE.finditer(text):
        value = match.group(1).strip().rstrip("*/").strip()
        value = _WIKILINK_RE.sub("", value)
        items = [part.strip() for part in re.split(r"[,;]", value) if part.strip()]
        if items:
            found.append((match.start(), items))
    found.sort(key=lambda entry: entry[0])
    ordered: list[str] = []
    for _, items in found:
        ordered.extend(items)
    return _dedupe(ordered)


def _line_starts(text: str) -> list[int]:
    starts = [0]
    for index, char in enumerate(text):
        if char == "\n":
            starts.append(index + 1)
    return starts


def _line_of_offset(line_starts: list[int], offset: int) -> int:
    if offset <= 0:
        return 1
    return bisect.bisect_right(line_starts, offset)


def _span_for_lines(
    text: str, line_starts: list[int], start_line: int, end_line: int
) -> tuple[int, int]:
    start_line = max(1, start_line)
    end_line = max(start_line, end_line)
    char_start = line_starts[start_line - 1] if start_line - 1 < len(line_starts) else len(text)
    char_end = line_starts[end_line] if end_line < len(line_starts) else len(text)
    if char_end > char_start and text[char_end - 1] == "\n":
        char_end -= 1
    if char_end > char_start and text[char_end - 1] == "\r":
        char_end -= 1
    return char_start, char_end


def _trim_blank_end_lines(text: str, start_line: int, end_line: int) -> int:
    lines = text.splitlines()
    while end_line > start_line and end_line - 1 < len(lines):
        if lines[end_line - 1].strip():
            break
        end_line -= 1
    return end_line


def _trim_ws_end(text: str, start: int, end: int) -> int:
    while end > start and text[end - 1] in " \t\r\n":
        end -= 1
    return end


def _flatten_signature(text: str) -> str:
    return " ".join(text.split())


def _has_annotation_line(text: str) -> bool:
    return bool(_WIKILINK_RE.search(text) or _ANNOTATION_RE.search(text))


# ---------------------------------------------------------------------------
# Python
# ---------------------------------------------------------------------------

_PY_BUILTINS = frozenset(
    {"str", "int", "float", "bool", "bytes", "list", "dict", "set", "tuple", "None", "object"}
)


def _dotted_expr_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted_expr_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return None


def _annotation_names(node: ast.expr | None) -> list[str]:
    if node is None:
        return []
    names: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            if sub.id not in _PY_BUILTINS:
                names.append(sub.id)
        elif isinstance(sub, ast.Attribute):
            dotted = _dotted_expr_name(sub)
            if dotted:
                names.append(dotted)
            if sub.attr not in _PY_BUILTINS:
                names.append(sub.attr)
    return _dedupe(names)


def _format_arg(arg: ast.arg, default: ast.expr | None) -> str:
    text = arg.arg
    if arg.annotation is not None:
        text += f": {ast.unparse(arg.annotation)}"
    if default is not None:
        rendered = ast.unparse(default)
        if arg.annotation is not None:
            text += f" = {rendered}"
        else:
            text += f"={rendered}"
    return text


def _format_python_args(args: ast.arguments) -> str:
    parts: list[str] = []
    positional = [*args.posonlyargs, *args.args]
    default_offset = len(positional) - len(args.defaults)
    posonly_count = len(args.posonlyargs)
    for index, arg in enumerate(positional):
        default = args.defaults[index - default_offset] if index >= default_offset else None
        parts.append(_format_arg(arg, default))
        if posonly_count and index == posonly_count - 1:
            parts.append("/")
    if args.vararg is not None:
        parts.append(f"*{_format_arg(args.vararg, None)}")
    elif args.kwonlyargs:
        parts.append("*")
    for index, arg in enumerate(args.kwonlyargs):
        default = args.kw_defaults[index] if index < len(args.kw_defaults) else None
        parts.append(_format_arg(arg, default))
    if args.kwarg is not None:
        parts.append(f"**{_format_arg(args.kwarg, None)}")
    return ", ".join(parts)


def _python_signature(node: _PyFunction) -> str:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    signature = f"{prefix} {node.name}({_format_python_args(node.args)})"
    if node.returns is not None:
        signature += f" -> {ast.unparse(node.returns)}"
    return signature


def _python_call_names(node: ast.AST) -> list[str]:
    calls: list[tuple[int, int, str]] = []
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call):
            continue
        func = sub.func
        name: str | None = None
        if isinstance(func, ast.Name):
            name = func.id
        elif isinstance(func, ast.Attribute):
            name = func.attr
        if name:
            calls.append((getattr(sub, "lineno", 0), getattr(sub, "col_offset", 0), name))
    calls.sort(key=lambda item: (item[0], item[1]))
    return _dedupe([name for _, _, name in calls])


def _python_comment_text(segment: str) -> str:
    dedented = textwrap.dedent(segment)
    comments: list[str] = []
    try:
        tokens = tokenize.generate_tokens(io.StringIO(dedented).readline)
        for token in tokens:
            if token.type == tokenize.COMMENT:
                comments.append(token.string.lstrip("#").strip())
    except (tokenize.TokenError, IndentationError):
        return ""
    return "\n".join(comments)


def _python_function_refs(node: _PyFunction, segment: str) -> list[str]:
    refs: list[str] = []
    doc = ast.get_docstring(node) or ""
    refs.extend(_extract_annotations(doc))
    refs.extend(_extract_annotations(_python_comment_text(segment)))
    for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
        refs.extend(_annotation_names(arg.annotation))
    if node.args.vararg is not None:
        refs.extend(_annotation_names(node.args.vararg.annotation))
    if node.args.kwarg is not None:
        refs.extend(_annotation_names(node.args.kwarg.annotation))
    refs.extend(_annotation_names(node.returns))
    return _dedupe(refs)


def _python_imports(tree: ast.Module) -> list[str]:
    imports: list[str] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                imports.append(alias.name)
        elif isinstance(stmt, ast.ImportFrom):
            module = "." * stmt.level + (stmt.module or "")
            if module:
                imports.append(module)
    return _dedupe(imports)


def _python_imports_from_error(text: str) -> list[str]:
    imports: list[str] = []
    for line in text.splitlines():
        from_match = re.match(r"\s*from\s+([.\w]+)\s+import\b", line)
        if from_match:
            imports.append(from_match.group(1))
            continue
        import_match = re.match(r"\s*import\s+(.+)$", line)
        if import_match:
            for part in import_match.group(1).split(","):
                name = part.strip().split(" as ")[0].strip()
                if name and re.fullmatch(r"[.\w]+", name):
                    imports.append(name)
    return _dedupe(imports)


def _python_decorator_start_line(node: _PyFunction | ast.ClassDef) -> int:
    if node.decorator_list:
        return min(decorator.lineno for decorator in node.decorator_list)
    return node.lineno


def _python_symbol(
    text: str,
    line_starts: list[int],
    *,
    name: str,
    qualified_name: str,
    kind: SymbolKind,
    signature: str | None,
    docstring: str | None,
    imports: list[str],
    calls: list[str],
    references: list[str],
    start_line: int,
    end_line: int,
) -> ExtractedCodeSymbol:
    char_start, char_end = _span_for_lines(text, line_starts, start_line, end_line)
    return ExtractedCodeSymbol(
        symbol_name=name,
        qualified_name=qualified_name,
        symbol_kind=kind,
        language="python",
        signature=signature,
        docstring=docstring,
        imports=tuple(imports),
        calls=tuple(calls),
        references=tuple(references),
        line_start=start_line,
        line_end=end_line,
        char_start=char_start,
        char_end=char_end,
        content=text[char_start:char_end],
    )


def _python_module_symbol(text: str, path: str, imports: list[str]) -> ExtractedCodeSymbol:
    stem = Path(path).stem
    line_end = max(1, len(text.splitlines()))
    return ExtractedCodeSymbol(
        symbol_name=stem,
        qualified_name=stem,
        symbol_kind="module",
        language="python",
        signature=None,
        docstring=None,
        imports=tuple(imports),
        calls=(),
        references=tuple(_extract_annotations(text)),
        line_start=1,
        line_end=line_end,
        char_start=0,
        char_end=len(text),
        content=text,
    )


def parse_python_symbols(text: str, path: str) -> list[ExtractedCodeSymbol]:
    """Parse Python top-level functions, classes, and methods using ``ast``."""
    if not text.strip():
        return []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return [_python_module_symbol(text, path, _python_imports_from_error(text))]

    line_starts = _line_starts(text)
    imports = _python_imports(tree)
    symbols: list[ExtractedCodeSymbol] = []

    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start_line = _python_decorator_start_line(stmt)
            end_line = stmt.end_lineno or stmt.lineno
            char_start, char_end = _span_for_lines(text, line_starts, start_line, end_line)
            segment = text[char_start:char_end]
            symbols.append(
                _python_symbol(
                    text,
                    line_starts,
                    name=stmt.name,
                    qualified_name=stmt.name,
                    kind="function",
                    signature=_python_signature(stmt),
                    docstring=ast.get_docstring(stmt),
                    imports=imports,
                    calls=_python_call_names(stmt),
                    references=_python_function_refs(stmt, segment),
                    start_line=start_line,
                    end_line=end_line,
                )
            )
        elif isinstance(stmt, ast.ClassDef):
            symbols.extend(_python_class_symbols(text, line_starts, stmt, imports))
    return symbols


def _python_class_symbols(
    text: str,
    line_starts: list[int],
    node: ast.ClassDef,
    imports: list[str],
) -> list[ExtractedCodeSymbol]:
    class_start = _python_decorator_start_line(node)
    class_end = node.end_lineno or node.lineno
    base_refs: list[str] = []
    for base in node.bases:
        base_refs.extend(_annotation_names(base))
    for keyword in node.keywords:
        base_refs.extend(_annotation_names(keyword.value))

    methods = [
        stmt
        for stmt in node.body
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    results: list[ExtractedCodeSymbol] = []
    if not methods:
        char_start, char_end = _span_for_lines(text, line_starts, class_start, class_end)
        segment = text[char_start:char_end]
        refs = [*base_refs, *_extract_annotations(ast.get_docstring(node) or "")]
        refs.extend(_extract_annotations(_python_comment_text(segment)))
        results.append(
            _python_symbol(
                text,
                line_starts,
                name=node.name,
                qualified_name=node.name,
                kind="class",
                signature=f"class {node.name}",
                docstring=ast.get_docstring(node),
                imports=imports,
                calls=[],
                references=_dedupe(refs),
                start_line=class_start,
                end_line=class_end,
            )
        )
        return results

    first_method_line = _python_decorator_start_line(methods[0])
    header_end = first_method_line - 1
    if header_end < class_start:
        header_end = class_start
    header_end = _trim_blank_end_lines(text, class_start, header_end)
    h_start, h_end = _span_for_lines(text, line_starts, class_start, header_end)
    header_segment = text[h_start:h_end]
    header_refs = [*base_refs, *_extract_annotations(ast.get_docstring(node) or "")]
    header_refs.extend(_extract_annotations(_python_comment_text(header_segment)))
    results.append(
        _python_symbol(
            text,
            line_starts,
            name=node.name,
            qualified_name=node.name,
            kind="class",
            signature=f"class {node.name}",
            docstring=ast.get_docstring(node),
            imports=imports,
            calls=[],
            references=_dedupe(header_refs),
            start_line=class_start,
            end_line=header_end,
        )
    )
    for method in methods:
        start_line = _python_decorator_start_line(method)
        end_line = method.end_lineno or method.lineno
        char_start, char_end = _span_for_lines(text, line_starts, start_line, end_line)
        segment = text[char_start:char_end]
        results.append(
            _python_symbol(
                text,
                line_starts,
                name=method.name,
                qualified_name=f"{node.name}.{method.name}",
                kind="method",
                signature=_python_signature(method),
                docstring=ast.get_docstring(method),
                imports=imports,
                calls=_python_call_names(method),
                references=_python_function_refs(method, segment),
                start_line=start_line,
                end_line=end_line,
            )
        )
    return results


# ---------------------------------------------------------------------------
# TypeScript / JavaScript
# ---------------------------------------------------------------------------

_TS_KEYWORDS = frozenset(
    {
        "if",
        "for",
        "while",
        "switch",
        "catch",
        "function",
        "return",
        "typeof",
        "instanceof",
        "new",
        "delete",
        "void",
        "await",
        "yield",
        "super",
        "import",
        "export",
        "as",
        "in",
        "of",
        "do",
        "else",
        "try",
        "finally",
        "throw",
        "constructor",
    }
)

_TS_IMPORT_RE = re.compile(
    r"""\bimport\s+(?:type\s+)?(?:[^;'"]*?\s+from\s+)?["']([^"']+)["']""", re.DOTALL
)
_TS_JSDOC_PREFIX_RE = re.compile(
    r"/\*\*(?:(?!\*/)[\s\S])*\*/(?:\r?\n[ \t]*|[ \t]*)$"
)
_TS_CLASS_RE = re.compile(
    r"(?:export\s+(?:default\s+)?)?(?:declare\s+)?(?:abstract\s+)?class\s+"
    r"([A-Za-z_$][\w$]*)\b"
)
_TS_INTERFACE_RE = re.compile(
    r"(?:export\s+(?:default\s+)?)?(?:declare\s+)?interface\s+([A-Za-z_$][\w$]*)\b"
)
_TS_TYPE_RE = re.compile(
    r"(?:export\s+)?(?:declare\s+)?type\s+([A-Za-z_$][\w$]*)\b[^=\n]*="
)
_TS_FUNCTION_RE = re.compile(
    r"(?:export\s+(?:default\s+)?)?(?:declare\s+)?(?:async\s+)?function\s*\*?\s*"
    r"([A-Za-z_$][\w$]*)\b"
)
_TS_VAR_HEAD_RE = re.compile(
    r"(?:export\s+)?(?:declare\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*"
)


def _mask_ts(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Blank out strings and comments while preserving length and newlines."""
    out = list(text)
    comments: list[tuple[int, int]] = []
    n = len(text)
    i = 0

    def blank(start: int, end: int) -> None:
        for k in range(start, end):
            if out[k] not in "\r\n":
                out[k] = " "

    while i < n:
        char = text[i]
        if char == "/" and i + 1 < n and text[i + 1] == "/":
            end = text.find("\n", i)
            end = n if end == -1 else end
            blank(i, end)
            comments.append((i, end))
            i = end
        elif char == "/" and i + 1 < n and text[i + 1] == "*":
            end_pos = text.find("*/", i + 2)
            end = n if end_pos == -1 else end_pos + 2
            blank(i, end)
            comments.append((i, end))
            i = end
        elif char in ('"', "'", "`"):
            quote = char
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == quote:
                    j += 1
                    break
                if text[j] == "\n" and quote != "`":
                    break
                j += 1
            blank(i, min(j, n))
            i = min(j, n)
        else:
            i += 1
    return "".join(out), comments


def _extract_ts_imports(text: str) -> list[str]:
    found: list[tuple[int, str]] = [(m.start(), m.group(1)) for m in _TS_IMPORT_RE.finditer(text)]
    found.sort(key=lambda item: item[0])
    return _dedupe([name for _, name in found])


def _clean_jsdoc(raw: str) -> str | None:
    body = raw.strip()
    if body.startswith("/**"):
        body = body[3:]
    elif body.startswith("/*"):
        body = body[2:]
    if body.endswith("*/"):
        body = body[:-2]
    lines: list[str] = []
    for line in body.splitlines():
        cleaned = line.strip()
        if cleaned.startswith("*"):
            cleaned = cleaned[1:].lstrip()
        lines.append(cleaned)
    doc = "\n".join(lines).strip()
    return doc or None


def _clean_slash_comment(raw: str) -> str:
    body = raw.strip()
    if body.startswith("/**"):
        body = body[3:]
    elif body.startswith(("/*", "//")):
        body = body[2:]
    if body.endswith("*/"):
        body = body[:-2]
    lines: list[str] = []
    for line in body.splitlines():
        cleaned = line.strip()
        if cleaned.startswith("*"):
            cleaned = cleaned[1:].lstrip()
        lines.append(cleaned)
    return "\n".join(lines)


def _match_brace(masked: str, open_index: int) -> int | None:
    depth = 0
    for index in range(open_index, len(masked)):
        char = masked[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
    return None


def _match_paren(masked: str, open_index: int) -> int | None:
    depth = 0
    for index in range(open_index, len(masked)):
        char = masked[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index
    return None


def _find_top_level_brace(masked: str, start: int) -> int | None:
    paren = 0
    bracket = 0
    brace = 0
    for index in range(start, len(masked)):
        char = masked[index]
        if char == "(":
            paren += 1
        elif char == ")":
            paren = max(0, paren - 1)
        elif char == "[":
            bracket += 1
        elif char == "]":
            bracket = max(0, bracket - 1)
        elif char == "{":
            if paren == 0 and bracket == 0 and brace == 0:
                return index
            brace += 1
        elif char == "}":
            if brace == 0 and paren == 0 and bracket == 0:
                return None
            brace = max(0, brace - 1)
        elif char == ";" and paren == 0 and bracket == 0 and brace == 0:
            return None
    return None


def _include_trailing_semicolon(masked: str, end: int) -> int:
    index = end
    while index < len(masked) and masked[index] in " \t":
        index += 1
    if index < len(masked) and masked[index] == ";":
        return index + 1
    return end


def _scan_statement_end(masked: str, start: int) -> int:
    """Scan to end of a non-block statement, respecting nesting and continuation."""
    n = len(masked)
    paren = 0
    bracket = 0
    brace = 0
    i = start
    while i < n:
        char = masked[i]
        if char == "(":
            paren += 1
        elif char == ")":
            paren = max(0, paren - 1)
        elif char == "[":
            bracket += 1
        elif char == "]":
            bracket = max(0, bracket - 1)
        elif char == "{":
            brace += 1
        elif char == "}":
            brace = max(0, brace - 1)
        elif char == ";" and paren == 0 and bracket == 0 and brace == 0:
            return i + 1
        elif char == "\n" and paren == 0 and bracket == 0 and brace == 0:
            next_start = i + 1
            if next_start >= n:
                return i
            j = next_start
            while j < n and masked[j] in " \t":
                j += 1
            if j >= n:
                return i
            next_char = masked[j]
            if next_char in "\r\n":
                return i
            if j == next_start and next_char not in "|&.+?:,)]}":
                return i
        i += 1
    return n


def _find_assignment_eq(masked: str, start: int) -> int | None:
    paren = 0
    bracket = 0
    brace = 0
    for index in range(start, len(masked)):
        char = masked[index]
        if char == "(":
            paren += 1
        elif char == ")":
            paren = max(0, paren - 1)
        elif char == "[":
            bracket += 1
        elif char == "]":
            bracket = max(0, bracket - 1)
        elif char == "{":
            brace += 1
        elif char == "}":
            brace = max(0, brace - 1)
        elif char == ";" and paren == 0 and bracket == 0 and brace == 0:
            return None
        elif char == "\n" and paren == 0 and bracket == 0 and brace == 0:
            j = index + 1
            while j < len(masked) and masked[j] in " \t":
                j += 1
            if j >= len(masked) or masked[j] in "\r\n":
                return None
            if j == index + 1:
                return None
        elif (
            char == "="
            and paren == 0
            and bracket == 0
            and brace == 0
            and (index + 1 >= len(masked) or masked[index + 1] != ">")
        ):
            return index
    return None


def _find_arrow(masked: str, start: int) -> int | None:
    n = len(masked)
    paren = 0
    bracket = 0
    brace = 0
    i = start
    while i < n:
        char = masked[i]
        if char == "(":
            paren += 1
        elif char == ")":
            paren = max(0, paren - 1)
        elif char == "[":
            bracket += 1
        elif char == "]":
            bracket = max(0, bracket - 1)
        elif char == "{":
            brace += 1
        elif char == "}":
            brace = max(0, brace - 1)
        elif (
            char == "="
            and i + 1 < n
            and masked[i + 1] == ">"
            and paren == 0
            and bracket == 0
            and brace == 0
        ):
            return i
        elif char == ";" and paren == 0 and bracket == 0 and brace == 0:
            return None
        elif char == "\n" and paren == 0 and bracket == 0 and brace == 0:
            j = i + 1
            while j < n and masked[j] in " \t":
                j += 1
            if j >= n or masked[j] in "\r\n":
                return None
            if j == i + 1 and masked[j] not in "|&.+?:,)]}":
                return None
        i += 1
    return None


def _ts_refs_from_header(header: str) -> list[str]:
    refs: list[str] = []
    for keyword, stop in (
        ("extends", r"implements\b|\{"),
        ("implements", r"\{"),
    ):
        pattern = re.compile(
            rf"\b{keyword}\s+([\s\S]*?)(?=\s*(?:{stop})|\s*$)", re.IGNORECASE
        )
        for match in pattern.finditer(header):
            clause = match.group(1)
            for raw_item in clause.split(","):
                item = re.sub(r"<.*>", "", raw_item, flags=re.DOTALL).strip()
                if item:
                    refs.append(item)
    return _dedupe(refs)


def _ts_calls(content: str, symbol_name: str) -> list[str]:
    calls: list[str] = []
    for match in re.finditer(r"([A-Za-z_$][\w$]*)\s*\(", content):
        name = match.group(1)
        if name in _TS_KEYWORDS or name == symbol_name:
            continue
        calls.append(name)
    return _dedupe(calls)


def _is_word_at(text: str, index: int, word: str) -> bool:
    if not text.startswith(word, index):
        return False
    end = index + len(word)
    return not (end < len(text) and (text[end].isalnum() or text[end] in "_$"))


def parse_ts_js_symbols(
    text: str, path: str, language: str
) -> list[ExtractedCodeSymbol]:
    """Parse top-level TypeScript / JavaScript declarations."""
    if not text.strip():
        return []
    masked, comment_spans = _mask_ts(text)
    imports = _extract_ts_imports(text)
    line_starts = _line_starts(text)
    lines = masked.splitlines(keepends=True)

    depths: list[int] = []
    depth = 0
    for line in lines:
        depths.append(depth)
        for char in line:
            if char == "{":
                depth += 1
            elif char == "}":
                depth = max(0, depth - 1)

    symbols: list[ExtractedCodeSymbol] = []
    consumed_end = 0
    offset = 0
    for idx, raw_line in enumerate(lines):
        line_start = offset
        line_end_offset = line_start + len(raw_line)
        offset = line_end_offset
        if line_start < consumed_end or depths[idx] != 0:
            continue
        masked_line = raw_line.rstrip("\r\n")
        if not masked_line.strip():
            continue
        lead = len(masked_line) - len(masked_line.lstrip(" \t"))

        kind: SymbolKind | None = None
        name = ""
        end_offset = line_end_offset
        sig_end: int | None = None

        class_match = _TS_CLASS_RE.match(masked_line, lead)
        interface_match = _TS_INTERFACE_RE.match(masked_line, lead)
        type_match = _TS_TYPE_RE.match(masked_line, lead)
        function_match = _TS_FUNCTION_RE.match(masked_line, lead)
        var_match = _TS_VAR_HEAD_RE.match(masked_line, lead)

        if class_match or interface_match:
            match = class_match or interface_match
            assert match is not None
            kind = "class" if class_match else "interface"
            name = match.group(1)
            search_start = line_start + match.end()
            brace = _find_top_level_brace(masked, search_start)
            if brace is not None:
                close = _match_brace(masked, brace)
                if close is not None:
                    end_offset = _include_trailing_semicolon(masked, close + 1)
                sig_end = brace
            else:
                end_offset = _scan_statement_end(masked, search_start)
                sig_end = end_offset
        elif type_match:
            kind = "interface"
            name = type_match.group(1)
            end_offset = _scan_statement_end(masked, line_start + type_match.end())
            sig_end = end_offset
        elif function_match:
            kind = "function"
            name = function_match.group(1)
            search_start = line_start + function_match.end()
            brace = _find_top_level_brace(masked, search_start)
            if brace is not None:
                close = _match_brace(masked, brace)
                if close is not None:
                    after = close + 1
                    probe = after
                    while probe < len(masked) and masked[probe] in " \t\r\n":
                        probe += 1
                    if probe < len(masked) and masked[probe] == "{":
                        body_close = _match_brace(masked, probe)
                        if body_close is not None:
                            end_offset = _include_trailing_semicolon(masked, body_close + 1)
                            sig_end = probe
                        else:
                            end_offset = _include_trailing_semicolon(masked, after)
                            sig_end = brace
                    else:
                        end_offset = _include_trailing_semicolon(masked, after)
                        sig_end = brace
                else:
                    sig_end = brace
            else:
                end_offset = _scan_statement_end(masked, search_start)
                sig_end = end_offset
        elif var_match:
            var_name = var_match.group(1)
            after_name = line_start + var_match.end()
            eq_index = _find_assignment_eq(masked, after_name)
            if eq_index is not None:
                value_start = eq_index + 1
                while value_start < len(masked) and masked[value_start] in " \t\r\n":
                    value_start += 1
                if _is_word_at(masked, value_start, "async"):
                    value_start += 5
                    while value_start < len(masked) and masked[value_start] in " \t\r\n":
                        value_start += 1
                if _is_word_at(masked, value_start, "function"):
                    kind = "function"
                    name = var_name
                    brace = _find_top_level_brace(masked, value_start)
                    if brace is not None:
                        close = _match_brace(masked, brace)
                        if close is not None:
                            end_offset = _include_trailing_semicolon(masked, close + 1)
                        sig_end = brace
                    else:
                        end_offset = _scan_statement_end(masked, value_start)
                        sig_end = end_offset
                else:
                    arrow_index = _find_arrow(masked, value_start)
                    if arrow_index is not None:
                        kind = "function"
                        name = var_name
                        after_arrow = arrow_index + 2
                        probe = after_arrow
                        while probe < len(masked) and masked[probe] in " \t\r\n":
                            probe += 1
                        if probe < len(masked) and masked[probe] == "{":
                            body_close = _match_brace(masked, probe)
                            if body_close is not None:
                                end_offset = _include_trailing_semicolon(masked, body_close + 1)
                            else:
                                end_offset = line_end_offset
                        else:
                            end_offset = _scan_statement_end(masked, after_arrow)
                        sig_end = arrow_index + 2

        if kind is None:
            continue
        decl_start = line_start + lead
        prefix = text[:decl_start]
        jsdoc_match = _TS_JSDOC_PREFIX_RE.search(prefix)
        docstring: str | None = None
        content_start = decl_start
        if jsdoc_match is not None:
            jsdoc_start = jsdoc_match.start()
            comment_end = prefix.rfind("*/")
            if comment_end != -1:
                raw_doc = text[jsdoc_start : comment_end + 2]
                docstring = _clean_jsdoc(raw_doc)
                content_start = jsdoc_start
        end_offset = _trim_ws_end(text, decl_start, end_offset)
        if end_offset <= decl_start:
            continue
        if sig_end is None:
            sig_end = end_offset
        sig_end = max(decl_start, min(sig_end, end_offset))
        signature = _flatten_signature(text[decl_start:sig_end]) or None

        references: list[str] = []
        header_text = text[decl_start:sig_end] if kind in ("class", "interface") else ""
        references.extend(_ts_refs_from_header(header_text))
        if docstring:
            references.extend(_extract_annotations(docstring))
        for c_start, c_end in comment_spans:
            if c_end <= content_start or c_start >= end_offset:
                continue
            cleaned = _clean_slash_comment(text[c_start:c_end])
            references.extend(_extract_annotations(cleaned))

        symbol_name = name
        symbols.append(
            ExtractedCodeSymbol(
                symbol_name=symbol_name,
                qualified_name=symbol_name,
                symbol_kind=kind,
                language=language,
                signature=signature,
                docstring=docstring,
                imports=tuple(imports),
                calls=tuple(_ts_calls(masked[content_start:end_offset], symbol_name)),
                references=tuple(_dedupe(references)),
                line_start=_line_of_offset(line_starts, content_start),
                line_end=_line_of_offset(line_starts, max(content_start, end_offset - 1)),
                char_start=content_start,
                char_end=end_offset,
                content=text[content_start:end_offset],
            )
        )
        consumed_end = max(consumed_end, end_offset)
    return symbols


# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------

_SQL_IDENT = r'(?:"(?:[^"]|"")*"|`[^`]*`|\[[^\]]+\]|[^\s(;]+)'
_SQL_CREATE_RE = re.compile(
    r"\bCREATE\s+(?:OR\s+REPLACE\s+)?"
    r"(?:(?:TEMP|TEMPORARY|VIRTUAL|UNLOGGED|MATERIALIZED)\s+)*"
    r"(TABLE|VIEW)\s+(?:IF\s+NOT\s+EXISTS\s+)?"
    rf"({_SQL_IDENT})",
    re.IGNORECASE,
)
_SQL_REFERENCES_RE = re.compile(rf"\bREFERENCES\s+({_SQL_IDENT})", re.IGNORECASE)


def _mask_sql(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Blank SQL comments and single-quoted strings while preserving offsets."""
    out = list(text)
    comments: list[tuple[int, int]] = []
    n = len(text)
    i = 0

    def blank(start: int, end: int) -> None:
        for k in range(start, end):
            if out[k] not in "\r\n":
                out[k] = " "

    while i < n:
        char = text[i]
        if char == "-" and i + 1 < n and text[i + 1] == "-":
            end = text.find("\n", i)
            end = n if end == -1 else end
            blank(i, end)
            comments.append((i, end))
            i = end
        elif char == "/" and i + 1 < n and text[i + 1] == "*":
            end_pos = text.find("*/", i + 2)
            end = n if end_pos == -1 else end_pos + 2
            blank(i, end)
            comments.append((i, end))
            i = end
        elif char == "'":
            j = i + 1
            while j < n:
                if text[j] == "'":
                    if j + 1 < n and text[j + 1] == "'":
                        j += 2
                        continue
                    j += 1
                    break
                j += 1
            blank(i, min(j, n))
            i = min(j, n)
        else:
            i += 1
    return "".join(out), comments


def _clean_sql_ident(raw: str) -> str:
    name = raw.strip()
    if len(name) >= 2 and name[0] == name[-1] and name[0] in ('"', "`", "'"):
        name = name[1:-1].replace(name[0] * 2, name[0])
    elif len(name) >= 2 and name[0] == "[" and name[-1] == "]":
        name = name[1:-1]
    return name


def _clean_sql_comment(raw: str) -> str:
    body = raw.strip()
    if body.startswith(("--", "/*")):
        body = body[2:]
    if body.endswith("*/"):
        body = body[:-2]
    return body


def _sql_statement_end_for_view(masked: str, start: int) -> int:
    paren = 0
    for index in range(start, len(masked)):
        char = masked[index]
        if char == "(":
            paren += 1
        elif char == ")":
            paren = max(0, paren - 1)
        elif char == ";" and paren == 0:
            return index + 1
    return len(masked)


def parse_sql_symbols(text: str, path: str) -> list[ExtractedCodeSymbol]:
    """Parse CREATE TABLE / CREATE VIEW statements and foreign-key references."""
    if not text.strip():
        return []
    masked, comment_spans = _mask_sql(text)
    line_starts = _line_starts(text)
    symbols: list[ExtractedCodeSymbol] = []

    for match in _SQL_CREATE_RE.finditer(masked):
        object_type = match.group(1).upper()
        raw_name = masked[match.start(2) : match.end(2)]
        name = _clean_sql_ident(raw_name)
        statement_start = match.start()
        search_from = match.end()
        signature_end = search_from

        if object_type == "TABLE":
            open_paren = masked.find("(", search_from)
            semi = masked.find(";", search_from)
            if open_paren != -1 and (semi == -1 or open_paren < semi):
                close_paren = _match_paren(masked, open_paren)
                if close_paren is not None:
                    end_offset = _include_trailing_semicolon(masked, close_paren + 1)
                else:
                    end_offset = _include_trailing_semicolon(masked, open_paren + 1)
                signature_end = open_paren + 1
            else:
                end_offset = _sql_statement_end_for_view(masked, search_from)
                signature_end = end_offset
        else:
            end_offset = _sql_statement_end_for_view(masked, search_from)
            as_match = re.search(r"\bAS\b", masked[search_from:end_offset], re.IGNORECASE)
            if as_match is not None:
                signature_end = search_from + as_match.end()
            else:
                line_end = masked.find("\n", search_from, end_offset)
                signature_end = line_end if line_end != -1 else end_offset

        end_offset = _trim_ws_end(text, statement_start, end_offset)
        if end_offset <= statement_start:
            continue
        statement_text = text[statement_start:end_offset]
        references = [
            _clean_sql_ident(ref.group(1))
            for ref in _SQL_REFERENCES_RE.finditer(masked[statement_start:end_offset])
        ]
        for c_start, c_end in comment_spans:
            if c_end <= statement_start or c_start >= end_offset:
                continue
            cleaned = _clean_sql_comment(text[c_start:c_end])
            references.extend(_extract_annotations(cleaned))
        signature = _flatten_signature(
            text[statement_start : max(statement_start, min(signature_end, end_offset))]
        )
        symbols.append(
            ExtractedCodeSymbol(
                symbol_name=name,
                qualified_name=name,
                symbol_kind="table",
                language="sql",
                signature=signature or None,
                docstring=None,
                imports=(),
                calls=(),
                references=tuple(_dedupe(references)),
                line_start=_line_of_offset(line_starts, statement_start),
                line_end=_line_of_offset(line_starts, end_offset - 1),
                char_start=statement_start,
                char_end=end_offset,
                content=statement_text,
            )
        )
    return symbols


# ---------------------------------------------------------------------------
# YAML / TOML
# ---------------------------------------------------------------------------

_YAML_KEY_RE = re.compile(r"^([A-Za-z0-9_-]+):")
_TOML_SECTION_RE = re.compile(r"^[ \t]*\[([^\[\]]+)\][ \t]*(?:#.*)?$")
_TOML_ARRAY_RE = re.compile(r"^[ \t]*\[\[([^\[\]]+)\]\][ \t]*(?:#.*)?$")


def _line_hash_comment(line: str) -> str:
    """Return the comment portion of a YAML / TOML line, ignoring quoted #."""
    quote: str | None = None
    escaped = False
    for index, char in enumerate(line):
        if escaped:
            escaped = False
            continue
        if quote is not None:
            if char == "\\" and quote == '"':
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in ('"', "'"):
            quote = char
        elif char == "#" and (index == 0 or line[index - 1] in " \t"):
            return line[index + 1 :].strip()
    return ""


def _config_segment_refs(lines: list[str], start_idx: int, end_idx: int) -> list[str]:
    comments = [
        _line_hash_comment(lines[index].rstrip("\r\n"))
        for index in range(start_idx, end_idx)
    ]
    return _extract_annotations("\n".join(comment for comment in comments if comment))


def _config_symbol(
    text: str,
    lines: list[str],
    starts: list[int],
    start_idx: int,
    end_idx: int,
    *,
    name: str,
    language: str,
    signature: str,
) -> ExtractedCodeSymbol:
    while end_idx > start_idx + 1 and not lines[end_idx - 1].strip():
        end_idx -= 1
    char_start = starts[start_idx]
    char_end = starts[end_idx]
    if char_end > char_start and text[char_end - 1] == "\n":
        char_end -= 1
    if char_end > char_start and text[char_end - 1] == "\r":
        char_end -= 1
    return ExtractedCodeSymbol(
        symbol_name=name,
        qualified_name=name,
        symbol_kind="config",
        language=language,
        signature=signature,
        docstring=None,
        imports=(),
        calls=(),
        references=tuple(_config_segment_refs(lines, start_idx, end_idx)),
        line_start=start_idx + 1,
        line_end=end_idx,
        char_start=char_start,
        char_end=char_end,
        content=text[char_start:char_end],
    )


def parse_config_symbols(
    text: str, path: str, language: str
) -> list[ExtractedCodeSymbol]:
    """Split YAML / TOML configuration files into section-scoped symbols."""
    if not text.strip():
        return []
    lines = text.splitlines(keepends=True)
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))
    symbols: list[ExtractedCodeSymbol] = []

    if language == "toml":
        headers: list[tuple[int, str, str]] = []
        for index, raw_line in enumerate(lines):
            line = raw_line.rstrip("\r\n")
            array_match = _TOML_ARRAY_RE.match(line)
            if array_match:
                inner = array_match.group(1).strip()
                headers.append((index, inner, line.strip()))
                continue
            section_match = _TOML_SECTION_RE.match(line)
            if section_match:
                inner = section_match.group(1).strip()
                headers.append((index, inner, line.strip()))
        for pos, (start_idx, name, signature) in enumerate(headers):
            end_idx = headers[pos + 1][0] if pos + 1 < len(headers) else len(lines)
            if not name:
                continue
            symbols.append(
                _config_symbol(
                    text,
                    lines,
                    starts,
                    start_idx,
                    end_idx,
                    name=name,
                    language=language,
                    signature=signature,
                )
            )
        return symbols

    keys: list[tuple[int, str, str]] = []
    for index, raw_line in enumerate(lines):
        line = raw_line.rstrip("\r\n")
        match = _YAML_KEY_RE.match(line)
        if match:
            keys.append((index, match.group(1), line.strip()))
    for pos, (start_idx, name, signature) in enumerate(keys):
        end_idx = keys[pos + 1][0] if pos + 1 < len(keys) else len(lines)
        symbols.append(
            _config_symbol(
                text,
                lines,
                starts,
                start_idx,
                end_idx,
                name=name,
                language=language,
                signature=signature,
            )
        )
    return symbols


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


def _module_symbol(
    text: str, path: str, language: str, imports: tuple[str, ...] = ()
) -> ExtractedCodeSymbol:
    stem = Path(path).stem
    line_end = max(1, len(text.splitlines()))
    return ExtractedCodeSymbol(
        symbol_name=stem,
        qualified_name=stem,
        symbol_kind="module",
        language=language,
        signature=None,
        docstring=None,
        imports=imports,
        calls=(),
        references=(),
        line_start=1,
        line_end=line_end,
        char_start=0,
        char_end=len(text),
        content=text,
    )


def parse_code_symbols(text: str, path: str) -> list[ExtractedCodeSymbol]:
    """Parse a source file into symbol-scoped blocks based on its extension."""
    language = CODE_EXTENSIONS.get(Path(path).suffix.lower())
    if language is None:
        return []
    if language == "python":
        symbols = parse_python_symbols(text, path)
    elif language in ("typescript", "javascript"):
        symbols = parse_ts_js_symbols(text, path, language)
    elif language == "sql":
        symbols = parse_sql_symbols(text, path)
    else:
        symbols = parse_config_symbols(text, path, language)
    if not symbols and text.strip():
        imports: tuple[str, ...] = ()
        if language in ("typescript", "javascript"):
            imports = tuple(_extract_ts_imports(text))
        return [_module_symbol(text, path, language, imports)]
    return symbols
