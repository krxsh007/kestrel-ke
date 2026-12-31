"""Debounced watchdog filesystem watcher with gitignore-style filtering."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pathspec
from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer
from watchdog.observers.api import BaseObserver

from daemon.config import EngineConfig
from daemon.ingestion.parsers import SUPPORTED_EXTENSIONS
from daemon.ingestion.sandbox import SecurityError

if TYPE_CHECKING:
    from daemon.ingestion.delta import DeltaIngestionEngine

logger = logging.getLogger(__name__)

_TEMP_SUFFIXES: frozenset[str] = frozenset({".swp", ".swo", ".swx", ".tmp", ".bak"})
_IGNORED_FILENAMES: frozenset[str] = frozenset({".DS_Store", "Thumbs.db"})

ActionKind = Literal["upsert", "delete", "rename"]
_WatchAction = tuple[ActionKind, Path, Path | None]


class IgnoreMatcher:
    """Matches paths against gitwildmatch ignore patterns and temp swap files."""

    def __init__(self, ignore_patterns: Sequence[str] = ()) -> None:
        self._spec = pathspec.PathSpec.from_lines("gitwildmatch", ignore_patterns)

    def _is_temp_or_junk(self, name: str) -> bool:
        if name in _IGNORED_FILENAMES or name.endswith("~"):
            return True
        lower_name = name.lower()
        return any(lower_name.endswith(suffix) for suffix in _TEMP_SUFFIXES)

    def _relative_posix(self, path: Path, root: Path) -> str | None:
        try:
            return path.resolve(strict=False).relative_to(root.resolve(strict=False)).as_posix()
        except ValueError:
            try:
                return path.relative_to(root).as_posix()
            except ValueError:
                return None

    def is_ignored(self, path: Path, root: Path) -> bool:
        """Return True if ``path`` matches temp swap filters or ignore patterns under ``root``."""
        if self._is_temp_or_junk(path.name):
            return True

        rel = self._relative_posix(path, root)
        if rel is None or rel == ".":
            return False

        if self._spec.match_file(rel):
            return True

        if not path.is_file():
            if self._spec.match_file(f"{rel}/"):
                return True
            if self._spec.match_file(f"{rel}/__kestrel_check__"):
                return True

        return False


class _VaultEventHandler(FileSystemEventHandler):
    """Bridges watchdog thread events onto the watcher's debounced asyncio loop."""

    def __init__(self, watcher: DebouncedVaultWatcher) -> None:
        super().__init__()
        self._watcher = watcher

    def on_created(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        self._watcher._on_thread_fs_event("upsert", os.fsdecode(event.src_path))

    def on_modified(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        self._watcher._on_thread_fs_event("upsert", os.fsdecode(event.src_path))

    def on_deleted(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        self._watcher._on_thread_fs_event("delete", os.fsdecode(event.src_path))

    def on_moved(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        self._watcher._on_thread_move_event(
            os.fsdecode(event.src_path),
            os.fsdecode(event.dest_path),
        )


class DebouncedVaultWatcher:
    """Watches configured vault directories and debounces events into DeltaIngestionEngine."""

    def __init__(
        self,
        engine: DeltaIngestionEngine,
        config: EngineConfig,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        self.engine = engine
        self.config = config
        self._loop: asyncio.AbstractEventLoop | None = loop
        self._debounce_seconds = max(0.0, config.ingestion.debounce_ms / 1000.0)
        self._watched_roots: tuple[Path, ...] = tuple(
            p.resolve(strict=False) for p in config.ingestion.resolved_watched_dirs
        )
        self._ignore_matcher = IgnoreMatcher(config.ingestion.ignore_patterns)
        self._observer: BaseObserver | None = None
        self._pending_handles: dict[str, asyncio.TimerHandle] = {}
        self._inflight_tasks: set[asyncio.Task[None]] = set()
        self._running = False
        self.last_event_monotonic: float = time.monotonic()

    def _find_root(self, path: Path) -> Path | None:
        for root in self._watched_roots:
            if path.is_relative_to(root):
                return root
        return None

    def _is_eligible(self, path: Path) -> bool:
        root = self._find_root(path)
        if root is None:
            return False
        if self._ignore_matcher.is_ignored(path, root):
            return False
        return path.suffix.lower() in SUPPORTED_EXTENSIONS

    def _dispatch_to_loop(
        self,
        key: str,
        action: _WatchAction,
        cancel_keys: tuple[str, ...] = (),
    ) -> None:
        loop = self._loop
        if loop is None or loop.is_closed() or not self._running:
            return
        try:
            loop.call_soon_threadsafe(self._schedule_action, key, action, cancel_keys)
        except RuntimeError:
            logger.debug("Event loop closed while scheduling watcher action for %s", key)

    def _on_thread_fs_event(self, kind: Literal["upsert", "delete"], raw_path: str) -> None:
        self.last_event_monotonic = time.monotonic()
        path = Path(raw_path).resolve(strict=False)
        if not self._is_eligible(path):
            return
        key = str(path)
        self._dispatch_to_loop(key, (kind, path, None))

    def _on_thread_move_event(self, raw_src: str, raw_dest: str) -> None:
        self.last_event_monotonic = time.monotonic()
        src = Path(raw_src).resolve(strict=False)
        dest = Path(raw_dest).resolve(strict=False)
        src_eligible = self._is_eligible(src)
        dest_eligible = self._is_eligible(dest)

        if not src_eligible and not dest_eligible:
            return
        if src_eligible and dest_eligible:
            self._dispatch_to_loop(
                str(dest),
                ("rename", src, dest),
                cancel_keys=(str(src),),
            )
        elif src_eligible:
            self._dispatch_to_loop(str(src), ("delete", src, None))
        else:
            self._dispatch_to_loop(str(dest), ("upsert", dest, None))

    def _schedule_action(
        self,
        key: str,
        action: _WatchAction,
        cancel_keys: tuple[str, ...] = (),
    ) -> None:
        if not self._running or self._loop is None or self._loop.is_closed():
            return

        for cancel_key in (key, *cancel_keys):
            existing = self._pending_handles.pop(cancel_key, None)
            if existing is not None:
                existing.cancel()

        handle = self._loop.call_later(
            self._debounce_seconds,
            self._fire_action,
            key,
            action,
        )
        self._pending_handles[key] = handle

    def _fire_action(self, key: str, action: _WatchAction) -> None:
        self._pending_handles.pop(key, None)
        if not self._running or self._loop is None or self._loop.is_closed():
            return
        task = self._loop.create_task(self._execute_action(action))
        self._inflight_tasks.add(task)
        task.add_done_callback(self._inflight_tasks.discard)

    async def _execute_action(self, action: _WatchAction) -> None:
        kind, src_path, dest_path = action
        try:
            if kind == "upsert":
                await self.engine.ingest_file(src_path)
            elif kind == "delete":
                await self.engine.delete_file(src_path)
            elif kind == "rename" and dest_path is not None:
                await self.engine.rename_file(src_path, dest_path)
        except FileNotFoundError:
            logger.debug("File vanished before debounced %s completed: %s", kind, src_path)
        except SecurityError as exc:
            logger.warning("Blocked watcher %s outside sandbox (%s): %s", kind, src_path, exc)
        except Exception:
            logger.exception("Watcher failed during %s for %s", kind, src_path)

    def start(self) -> None:
        """Start the watchdog observer thread across all existing watched directories."""
        if self._running:
            return

        if self._loop is None:
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                self._loop = asyncio.get_event_loop()

        observer = Observer()
        handler = _VaultEventHandler(self)
        for root in self._watched_roots:
            if root.is_dir():
                observer.schedule(handler, str(root), recursive=True)
            else:
                logger.warning("Watched directory does not exist; skipping: %s", root)

        observer.start()
        self._observer = observer
        self._running = True

    async def stop(self) -> None:
        """Cancel pending debounced actions, stop the observer, and drain in-flight tasks."""
        self._running = False

        for handle in self._pending_handles.values():
            handle.cancel()
        self._pending_handles.clear()

        observer = self._observer
        self._observer = None
        if observer is not None:
            observer.stop()
            await asyncio.to_thread(observer.join, 5.0)

        if self._inflight_tasks:
            tasks = list(self._inflight_tasks)
            await asyncio.gather(*tasks, return_exceptions=True)
            self._inflight_tasks.clear()
