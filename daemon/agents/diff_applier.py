"""Sandboxed optimistic-hash unified diff applier with .bak backup and atomic replace."""

from __future__ import annotations

import asyncio
import contextlib
import difflib
import hashlib
import os
import re
import tempfile
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from daemon.api.events import EventBus
from daemon.ingestion.sandbox import PathSandbox
from daemon.storage.db import DatabaseManager

_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?:\s.*)?$")


def _utc_now_iso() -> str:
    """Return the current UTC timestamp as an ISO 8601 string."""
    return datetime.now(UTC).isoformat()


def _sha256_hex(data: bytes) -> str:
    """Return the SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


class DiffApplyError(RuntimeError):
    """Raised when a unified diff cannot be parsed or applied cleanly."""


@dataclass(frozen=True)
class DiffApplyResult:
    """Outcome of attempting to apply a staged diff."""

    diff_id: str
    file_path: str
    status: Literal["APPROVED", "CONFLICT"]
    backup_path: str | None
    new_file_hash: str | None
    message: str
    rebased: bool = False


@dataclass(frozen=True)
class _ParsedHunk:
    """Parsed unified diff hunk preserving exact old/new line sequences."""

    old_start: int
    old_count: int
    new_count: int
    old_lines: list[str]
    new_lines: list[str]


def generate_unified_diff(file_path: Path | str, original_text: str, updated_text: str) -> str:
    """Generate a standard unified diff between original and updated text."""
    name = Path(file_path).name
    diff_lines = list(
        difflib.unified_diff(
            original_text.splitlines(keepends=True),
            updated_text.splitlines(keepends=True),
            fromfile=f"a/{name}",
            tofile=f"b/{name}",
            lineterm="",
        )
    )
    if not diff_lines:
        return ""

    out: list[str] = []
    in_hunk = False
    for line in diff_lines:
        if line.startswith("@@"):
            in_hunk = True
            out.append(line if line.endswith("\n") else f"{line}\n")
        elif in_hunk and line.startswith((" ", "+", "-")):
            if line.endswith("\n"):
                out.append(line)
            else:
                out.append(f"{line}\n\\ No newline at end of file\n")
        else:
            out.append(line if line.endswith("\n") else f"{line}\n")
    return "".join(out)


def _lines_match(orig_line: str, expected_line: str, *, is_final_line: bool) -> bool:
    """Check whether an original line matches the expected diff line."""
    if orig_line == expected_line:
        return True
    if is_final_line:
        return orig_line.rstrip("\r\n") == expected_line.rstrip("\r\n")
    return False


def _strip_trailing_newline(line: str) -> str:
    """Remove a single trailing LF or CRLF newline sequence."""
    if line.endswith("\r\n"):
        return line[:-2]
    if line.endswith("\n"):
        return line[:-1]
    return line


def apply_unified_diff_text(original_text: str, unified_diff: str) -> str:
    """Strictly apply a unified diff string to original text.

    Validates every context and removal line against ``original_text`` and
    raises ``DiffApplyError`` if no hunks are found or any hunk fails to apply
    cleanly.
    """
    orig_lines = original_text.splitlines(keepends=True)
    diff_lines = unified_diff.splitlines(keepends=True)

    result_lines: list[str] = []
    orig_cursor = 0
    diff_idx = 0
    hunks_applied = 0

    while diff_idx < len(diff_lines):
        raw_header = diff_lines[diff_idx].rstrip("\r\n")
        if raw_header.startswith(("---", "+++")) or raw_header == "":
            diff_idx += 1
            continue

        match = _HUNK_HEADER_RE.match(raw_header)
        if match is None:
            if hunks_applied == 0:
                diff_idx += 1
                continue
            raise DiffApplyError(f"Unexpected line outside hunk: {raw_header!r}")

        old_start = int(match.group(1))
        old_count = int(match.group(2)) if match.group(2) is not None else 1
        new_count = int(match.group(4)) if match.group(4) is not None else 1
        diff_idx += 1

        target_index = old_start if old_count == 0 else old_start - 1
        if target_index < orig_cursor:
            raise DiffApplyError(
                f"Overlapping or out-of-order hunk at line {old_start} "
                f"(current cursor: {orig_cursor})"
            )
        if target_index > len(orig_lines):
            raise DiffApplyError(
                f"Hunk start {old_start} exceeds original length ({len(orig_lines)} lines)"
            )

        result_lines.extend(orig_lines[orig_cursor:target_index])
        orig_cursor = target_index

        consumed_old = 0
        produced_new = 0
        last_op: str | None = None

        while consumed_old < old_count or produced_new < new_count:
            if diff_idx >= len(diff_lines):
                raise DiffApplyError(
                    f"Unexpected end of diff in hunk at line {old_start}: "
                    f"expected {old_count} old / {new_count} new lines, "
                    f"got {consumed_old} / {produced_new}"
                )

            hunk_line = diff_lines[diff_idx]
            diff_idx += 1

            if hunk_line.startswith("\\"):
                if last_op in (" ", "+") and result_lines:
                    result_lines[-1] = _strip_trailing_newline(result_lines[-1])
                continue

            if not hunk_line:
                raise DiffApplyError(f"Malformed empty line in hunk at line {old_start}")

            prefix = hunk_line[0]
            payload = hunk_line[1:]

            if prefix == " ":
                if orig_cursor >= len(orig_lines):
                    raise DiffApplyError(
                        f"Context line past end of file in hunk at line {old_start}: {payload!r}"
                    )
                actual = orig_lines[orig_cursor]
                is_final = orig_cursor == len(orig_lines) - 1
                if not _lines_match(actual, payload, is_final_line=is_final):
                    raise DiffApplyError(
                        f"Context mismatch at original line {orig_cursor + 1}: "
                        f"expected {payload!r}, got {actual!r}"
                    )
                result_lines.append(actual)
                orig_cursor += 1
                consumed_old += 1
                produced_new += 1
                last_op = " "
            elif prefix == "-":
                if orig_cursor >= len(orig_lines):
                    raise DiffApplyError(
                        f"Deletion line past end of file in hunk at line {old_start}: {payload!r}"
                    )
                actual = orig_lines[orig_cursor]
                is_final = orig_cursor == len(orig_lines) - 1
                if not _lines_match(actual, payload, is_final_line=is_final):
                    raise DiffApplyError(
                        f"Deletion mismatch at original line {orig_cursor + 1}: "
                        f"expected {payload!r}, got {actual!r}"
                    )
                orig_cursor += 1
                consumed_old += 1
                last_op = "-"
            elif prefix == "+":
                result_lines.append(payload)
                produced_new += 1
                last_op = "+"
            else:
                raise DiffApplyError(
                    f"Invalid hunk line prefix {prefix!r} in hunk at line {old_start}: "
                    f"{hunk_line!r}"
                )

        # Consume any trailing "\ No newline at end of file" markers attached to the hunk end.
        while diff_idx < len(diff_lines) and diff_lines[diff_idx].startswith("\\"):
            if last_op in (" ", "+") and result_lines:
                result_lines[-1] = _strip_trailing_newline(result_lines[-1])
            diff_idx += 1

        if consumed_old != old_count or produced_new != new_count:
            raise DiffApplyError(
                f"Hunk line count mismatch at line {old_start}: "
                f"expected ({old_count}, {new_count}), got ({consumed_old}, {produced_new})"
            )

        hunks_applied += 1

    if hunks_applied == 0:
        raise DiffApplyError("No valid unified diff hunks found")

    result_lines.extend(orig_lines[orig_cursor:])
    return "".join(result_lines)


def _parse_unified_diff_hunks(unified_diff: str) -> list[_ParsedHunk]:
    """Parse a unified diff into structured hunks with exact old/new line lists."""
    diff_lines = unified_diff.splitlines(keepends=True)
    hunks: list[_ParsedHunk] = []
    diff_idx = 0

    while diff_idx < len(diff_lines):
        raw_header = diff_lines[diff_idx].rstrip("\r\n")
        if raw_header.startswith(("---", "+++")) or raw_header == "":
            diff_idx += 1
            continue

        match = _HUNK_HEADER_RE.match(raw_header)
        if match is None:
            if not hunks:
                diff_idx += 1
                continue
            raise DiffApplyError(f"Unexpected line outside hunk: {raw_header!r}")

        old_start = int(match.group(1))
        old_count = int(match.group(2)) if match.group(2) is not None else 1
        new_count = int(match.group(4)) if match.group(4) is not None else 1
        diff_idx += 1

        old_lines: list[str] = []
        new_lines: list[str] = []
        consumed_old = 0
        produced_new = 0
        last_op: str | None = None

        while consumed_old < old_count or produced_new < new_count:
            if diff_idx >= len(diff_lines):
                raise DiffApplyError(
                    f"Unexpected end of diff in hunk at line {old_start}: "
                    f"expected {old_count} old / {new_count} new lines, "
                    f"got {consumed_old} / {produced_new}"
                )

            hunk_line = diff_lines[diff_idx]
            diff_idx += 1

            if hunk_line.startswith("\\"):
                if last_op in (" ", "-") and old_lines:
                    old_lines[-1] = _strip_trailing_newline(old_lines[-1])
                if last_op in (" ", "+") and new_lines:
                    new_lines[-1] = _strip_trailing_newline(new_lines[-1])
                continue

            if not hunk_line:
                raise DiffApplyError(f"Malformed empty line in hunk at line {old_start}")

            prefix = hunk_line[0]
            payload = hunk_line[1:]

            if prefix == " ":
                old_lines.append(payload)
                new_lines.append(payload)
                consumed_old += 1
                produced_new += 1
                last_op = " "
            elif prefix == "-":
                old_lines.append(payload)
                consumed_old += 1
                last_op = "-"
            elif prefix == "+":
                new_lines.append(payload)
                produced_new += 1
                last_op = "+"
            else:
                raise DiffApplyError(
                    f"Invalid hunk line prefix {prefix!r} in hunk at line {old_start}: "
                    f"{hunk_line!r}"
                )

        while diff_idx < len(diff_lines) and diff_lines[diff_idx].startswith("\\"):
            if last_op in (" ", "-") and old_lines:
                old_lines[-1] = _strip_trailing_newline(old_lines[-1])
            if last_op in (" ", "+") and new_lines:
                new_lines[-1] = _strip_trailing_newline(new_lines[-1])
            diff_idx += 1

        if consumed_old != old_count or produced_new != new_count:
            raise DiffApplyError(
                f"Hunk line count mismatch at line {old_start}: "
                f"expected ({old_count}, {new_count}), got ({consumed_old}, {produced_new})"
            )

        hunks.append(
            _ParsedHunk(
                old_start=old_start,
                old_count=old_count,
                new_count=new_count,
                old_lines=old_lines,
                new_lines=new_lines,
            )
        )

    if not hunks:
        raise DiffApplyError("No valid unified diff hunks found")

    return hunks


def apply_unified_diff_with_rebase(
    current_text: str,
    unified_diff: str,
    *,
    max_line_shift: int = 500,
) -> tuple[str, bool]:
    """Apply a unified diff strictly, or safely rebase non-overlapping hunks.

    Returns ``(patched_text, rebased)`` where ``rebased`` is ``False`` if the
    diff applied cleanly at its original line numbers and ``True`` if hunks had
    to be relocated across concurrent non-overlapping edits.
    """
    try:
        patched = apply_unified_diff_text(current_text, unified_diff)
        return patched, False
    except DiffApplyError:
        pass

    hunks = _parse_unified_diff_hunks(unified_diff)
    current_lines = current_text.splitlines(keepends=True)
    result_lines: list[str] = []
    cursor = 0

    for hunk in hunks:
        old_len = len(hunk.old_lines)
        if old_len < 2 or not any(line.strip() for line in hunk.old_lines):
            raise DiffApplyError("Insufficient hunk context for safe rebase")

        expected_idx = hunk.old_start if hunk.old_count == 0 else hunk.old_start - 1
        search_start = max(0, expected_idx - max_line_shift)
        search_end = min(len(current_lines), expected_idx + max_line_shift)
        max_candidate_idx = min(search_end, len(current_lines) - old_len)

        matches: list[int] = []
        if max_candidate_idx >= search_start:
            for candidate_idx in range(search_start, max_candidate_idx + 1):
                if all(
                    _lines_match(
                        current_lines[candidate_idx + offset],
                        hunk.old_lines[offset],
                        is_final_line=(candidate_idx + offset == len(current_lines) - 1),
                    )
                    for offset in range(old_len)
                ):
                    matches.append(candidate_idx)

        if len(matches) != 1 or matches[0] < cursor:
            raise DiffApplyError("Overlapping or ambiguous concurrent modification")

        match_idx = matches[0]
        result_lines.extend(current_lines[cursor:match_idx])
        result_lines.extend(hunk.new_lines)
        cursor = match_idx + old_len

    result_lines.extend(current_lines[cursor:])
    return "".join(result_lines), True


def _write_backup_and_replace(
    target_path: Path,
    original_bytes: bytes,
    updated_bytes: bytes,
    backup_dir: Path,
    diff_id: str,
) -> Path:
    """Write a durable .bak copy and atomically replace target_path via os.replace."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    bak_path = backup_dir / f"{target_path.name}.{diff_id[:8]}.bak"

    with bak_path.open("wb") as bak_file:
        bak_file.write(original_bytes)
        bak_file.flush()
        os.fsync(bak_file.fileno())

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target_path.parent,
            delete=False,
            prefix=".kestrel_tmp_",
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(updated_bytes)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()

    return bak_path


class SandboxedDiffApplier:
    """Stages and atomically applies sandboxed unified diffs with optimistic hash checks."""

    def __init__(
        self,
        db: DatabaseManager,
        sandbox: PathSandbox,
        *,
        backup_dir: Path | None = None,
        event_bus: EventBus | None = None,
        allow_non_overlapping_rebase: bool = True,
        on_file_applied: Callable[[Path], Awaitable[Any]] | None = None,
    ) -> None:
        self.db = db
        self.sandbox = sandbox
        self.backup_dir = Path(backup_dir).expanduser().resolve() if backup_dir else None
        self.event_bus = event_bus
        self.allow_non_overlapping_rebase = allow_non_overlapping_rebase
        self.on_file_applied = on_file_applied

    async def stage_diff(
        self,
        *,
        file_path: Path | str,
        unified_diff: str,
        agent_type: str,
        rationale: str,
        confidence: float,
        conflict_class: str | None = None,
    ) -> dict[str, Any] | None:
        """Stage a new diff inside the sandbox, deduplicating pending or rejected diffs."""
        resolved = self.sandbox.validate_path(file_path, must_exist=True)
        resolved_str = str(resolved)

        existing = await self.db.fetch_one(
            "SELECT diff_id FROM staged_diffs "
            "WHERE file_path = ? AND unified_diff = ? AND status IN ('PENDING', 'REJECTED') "
            "LIMIT 1",
            (resolved_str, unified_diff),
        )
        if existing is not None:
            return None

        raw_bytes = await asyncio.to_thread(resolved.read_bytes)
        base_file_hash = _sha256_hex(raw_bytes)
        diff_id = str(uuid.uuid4())
        created_at = _utc_now_iso()
        confidence_value = float(confidence)

        await self.db.execute_write(
            "INSERT INTO staged_diffs("
            "diff_id, file_path, base_file_hash, unified_diff, agent_type, "
            "conflict_class, confidence, rationale, status, created_at, resolved_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                diff_id,
                resolved_str,
                base_file_hash,
                unified_diff,
                agent_type,
                conflict_class,
                confidence_value,
                rationale,
                "PENDING",
                created_at,
                None,
            ),
        )

        record: dict[str, Any] = {
            "diff_id": diff_id,
            "file_path": resolved_str,
            "base_file_hash": base_file_hash,
            "unified_diff": unified_diff,
            "agent_type": agent_type,
            "conflict_class": conflict_class,
            "confidence": confidence_value,
            "rationale": rationale,
            "status": "PENDING",
            "created_at": created_at,
            "resolved_at": None,
        }

        if self.event_bus is not None:
            await self.event_bus.publish("diff_created", dict(record))

        return record

    async def list_diffs(self, *, status: str | None = None) -> list[dict[str, Any]]:
        """List staged diffs ordered newest first, optionally filtered by status."""
        if status is not None:
            return await self.db.fetch_all(
                "SELECT * FROM staged_diffs WHERE status = ? ORDER BY created_at DESC",
                (status,),
            )
        return await self.db.fetch_all("SELECT * FROM staged_diffs ORDER BY created_at DESC")

    async def get_diff(self, diff_id: str) -> dict[str, Any] | None:
        """Fetch a single staged diff record by ID, or None if missing."""
        return await self.db.fetch_one(
            "SELECT * FROM staged_diffs WHERE diff_id = ?",
            (diff_id,),
        )

    async def apply_diff(self, diff_id: str) -> DiffApplyResult:
        """Apply a pending staged diff after sandbox and optimistic hash verification."""
        row = await self.get_diff(diff_id)
        if row is None:
            raise KeyError(f"Diff not found: {diff_id}")
        if row["status"] != "PENDING":
            raise DiffApplyError(f"Diff {diff_id} is not PENDING (status={row['status']})")

        resolved = self.sandbox.validate_path(str(row["file_path"]), must_exist=True)
        raw_bytes = await asyncio.to_thread(resolved.read_bytes)
        current_hash = _sha256_hex(raw_bytes)
        rebased = False
        message = "Diff applied atomically"

        if current_hash != str(row["base_file_hash"]):
            if not self.allow_non_overlapping_rebase:
                await self.db.execute_write(
                    "UPDATE staged_diffs SET status = 'CONFLICT', resolved_at = ? "
                    "WHERE diff_id = ?",
                    (_utc_now_iso(), diff_id),
                )
                return DiffApplyResult(
                    diff_id=diff_id,
                    file_path=str(resolved),
                    status="CONFLICT",
                    backup_path=None,
                    new_file_hash=None,
                    message="Concurrent modification detected: base_file_hash mismatch",
                    rebased=False,
                )

            try:
                original_text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise DiffApplyError(f"Target file is not valid UTF-8: {resolved}") from exc

            try:
                updated_text, _ = apply_unified_diff_with_rebase(
                    original_text, str(row["unified_diff"])
                )
            except DiffApplyError:
                await self.db.execute_write(
                    "UPDATE staged_diffs SET status = 'CONFLICT', resolved_at = ? "
                    "WHERE diff_id = ?",
                    (_utc_now_iso(), diff_id),
                )
                return DiffApplyResult(
                    diff_id=diff_id,
                    file_path=str(resolved),
                    status="CONFLICT",
                    backup_path=None,
                    new_file_hash=None,
                    message="Concurrent modification detected: base_file_hash mismatch",
                    rebased=False,
                )

            rebased = True
            message = "Diff rebased cleanly across non-overlapping edit and applied atomically"
        else:
            try:
                original_text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise DiffApplyError(f"Target file is not valid UTF-8: {resolved}") from exc

            updated_text = apply_unified_diff_text(original_text, str(row["unified_diff"]))

        updated_bytes = updated_text.encode("utf-8")
        new_hash = _sha256_hex(updated_bytes)

        target_backup_dir = (
            self.backup_dir if self.backup_dir is not None else resolved.parent / ".kestrel_backups"
        )
        bak_path = await asyncio.to_thread(
            _write_backup_and_replace,
            resolved,
            raw_bytes,
            updated_bytes,
            target_backup_dir,
            diff_id,
        )

        await self.db.execute_write(
            "UPDATE staged_diffs SET status = 'APPROVED', resolved_at = ? WHERE diff_id = ?",
            (_utc_now_iso(), diff_id),
        )

        if self.on_file_applied is not None:
            await self.on_file_applied(resolved)

        return DiffApplyResult(
            diff_id=diff_id,
            file_path=str(resolved),
            status="APPROVED",
            backup_path=str(bak_path),
            new_file_hash=new_hash,
            message=message,
            rebased=rebased,
        )

    async def reject_diff(self, diff_id: str) -> dict[str, Any]:
        """Mark a staged diff as REJECTED and return the updated record."""
        row = await self.get_diff(diff_id)
        if row is None:
            raise KeyError(f"Diff not found: {diff_id}")

        await self.db.execute_write(
            "UPDATE staged_diffs SET status = 'REJECTED', resolved_at = ? WHERE diff_id = ?",
            (_utc_now_iso(), diff_id),
        )
        updated = await self.get_diff(diff_id)
        assert updated is not None
        return updated
