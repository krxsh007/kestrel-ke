"""Async SQLite WAL database manager with serialized writes and concurrent reads."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from daemon.storage.vector_store import VectorBackend, VectorStore

T = TypeVar("T")

_MIGRATION_001_VERSION = "001_init"
_MIGRATION_001_PATH = Path(__file__).resolve().parent / "migrations" / "001_init.sql"
_MIGRATION_002_VERSION = "002_v2_extensions"
_MIGRATION_002_PATH = (
    Path(__file__).resolve().parent / "migrations" / "002_v2_extensions.sql"
)
_MIGRATIONS: tuple[tuple[str, Path], ...] = (
    (_MIGRATION_001_VERSION, _MIGRATION_001_PATH),
    (_MIGRATION_002_VERSION, _MIGRATION_002_PATH),
)

_SEMANTIC_CACHE_EXTRA_COLUMNS: tuple[tuple[str, str], ...] = (
    ("scope_key", "TEXT NOT NULL DEFAULT 'default'"),
    ("privacy_level", "TEXT NOT NULL DEFAULT 'standard'"),
    ("last_accessed_at", "TEXT"),
)

_COUNT_TABLES: tuple[str, ...] = (
    "documents",
    "blocks",
    "entities",
    "edges",
    "staged_diffs",
    "ingestion_errors",
    "code_symbols",
    "graph_communities",
)


def _utc_now_iso() -> str:
    """Return the current UTC timestamp as an ISO 8601 string."""
    return datetime.now(UTC).isoformat()


class DatabaseManager:
    """Manages Kestrel's SQLite WAL database, migrations, and VectorStore.

    All mutations are funneled through a single async writer worker task to
    guarantee strictly serialized transactions without ``database is locked``
    errors. File-backed databases use a dedicated read connection protected by
    a lock for concurrent WAL reads alongside active writes.
    """

    def __init__(
        self,
        db_path: Path | str,
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        embedding_dim: int = 384,
        *,
        force_numpy_fallback: bool = False,
    ) -> None:
        self._is_memory = str(db_path) == ":memory:"
        self.db_path: Path | str = ":memory:" if self._is_memory else Path(db_path)
        self.embedding_model = embedding_model
        self.embedding_dim = int(embedding_dim)
        self._force_numpy_fallback = force_numpy_fallback

        self._conn: sqlite3.Connection | None = None
        self._read_conn: sqlite3.Connection | None = None
        self._conn_lock = threading.RLock()
        self._read_lock: threading.RLock = (
            self._conn_lock if self._is_memory else threading.RLock()
        )
        self._vector_store: VectorStore | None = None
        self._writer_queue: (
            asyncio.Queue[
                tuple[Callable[[sqlite3.Connection, VectorStore], Any], asyncio.Future[Any]] | None
            ]
            | None
        ) = None
        self._writer_task: asyncio.Task[None] | None = None

    @property
    def vector_backend(self) -> VectorBackend:
        """Return the active vector search backend name."""
        return self.vector_store.backend

    @property
    def vector_store(self) -> VectorStore:
        """Return the initialized VectorStore instance."""
        if self._vector_store is None:
            raise RuntimeError("DatabaseManager is not initialized")
        return self._vector_store

    @staticmethod
    def _ensure_semantic_cache_columns(conn: sqlite3.Connection) -> None:
        """Idempotently add v2 cache-scoping columns to ``semantic_cache``."""
        existing = {
            str(row["name"])
            for row in conn.execute("PRAGMA table_info(semantic_cache)").fetchall()
        }
        with conn:
            for column, column_ddl in _SEMANTIC_CACHE_EXTRA_COLUMNS:
                if column not in existing:
                    conn.execute(f"ALTER TABLE semantic_cache ADD COLUMN {column} {column_ddl}")

    async def initialize(self) -> None:
        """Open SQLite WAL connections, apply migrations, and start writer worker."""
        if self._conn is not None:
            return

        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA synchronous=NORMAL;")

        now = _utc_now_iso()
        for version, migration_path in _MIGRATIONS:
            migration_sql = migration_path.read_text(encoding="utf-8")
            conn.executescript(migration_sql)
            with conn:
                conn.execute(
                    "INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                    (version, now),
                )

        self._ensure_semantic_cache_columns(conn)

        vector_store = VectorStore(
            conn,
            self.embedding_dim,
            force_numpy_fallback=self._force_numpy_fallback,
            conn_lock=self._conn_lock,
        )

        with conn:
            for key, value in (
                ("embedding_model", self.embedding_model),
                ("embedding_dim", str(self.embedding_dim)),
                ("corpus_epoch", "0"),
                ("graph_epoch", "0"),
            ):
                conn.execute(
                    "INSERT OR IGNORE INTO index_metadata(key, value, updated_at) "
                    "VALUES (?, ?, ?)",
                    (key, value, now),
                )

        if self._is_memory:
            read_conn = conn
        else:
            read_conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            read_conn.row_factory = sqlite3.Row
            read_conn.execute("PRAGMA foreign_keys=ON;")
            read_conn.execute("PRAGMA busy_timeout=5000;")
            read_conn.execute("PRAGMA query_only=ON;")

        self._conn = conn
        self._read_conn = read_conn
        self._vector_store = vector_store
        self._writer_queue = asyncio.Queue()
        self._writer_task = asyncio.create_task(self._writer_loop(), name="kestrel-db-writer")

    async def close(self) -> None:
        """Flush and stop the writer worker, then close SQLite connections."""
        if self._writer_queue is not None and self._writer_task is not None:
            await self._writer_queue.put(None)
            await self._writer_task

        self._writer_queue = None
        self._writer_task = None

        if self._read_conn is not None and self._read_conn is not self._conn:
            self._read_conn.close()
        self._read_conn = None

        if self._conn is not None:
            self._conn.close()
        self._conn = None
        self._vector_store = None

    async def _writer_loop(self) -> None:
        """Process queued write operations strictly one at a time."""
        assert self._writer_queue is not None
        while True:
            item = await self._writer_queue.get()
            if item is None:
                self._writer_queue.task_done()
                break

            fn, future = item
            try:
                result = await asyncio.to_thread(self._exec_write, fn)
            except BaseException as exc:
                if not future.done():
                    future.set_exception(exc)
            else:
                if not future.done():
                    future.set_result(result)
            finally:
                self._writer_queue.task_done()

    def _exec_write(self, fn: Callable[[sqlite3.Connection, VectorStore], T]) -> T:
        """Execute a transactional write callback on the writer connection."""
        conn = self._require_conn()
        vector_store = self.vector_store
        with self._conn_lock, conn:
            return fn(conn, vector_store)

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("DatabaseManager is not initialized")
        return self._conn

    def _require_read_conn(self) -> sqlite3.Connection:
        if self._read_conn is None:
            raise RuntimeError("DatabaseManager is not initialized")
        return self._read_conn

    async def run_write(self, fn: Callable[[sqlite3.Connection, VectorStore], T]) -> T:
        """Schedule a transactional write callback on the serialized writer queue."""
        if self._writer_queue is None:
            raise RuntimeError("DatabaseManager is not initialized")
        loop = asyncio.get_running_loop()
        future: asyncio.Future[T] = loop.create_future()
        await self._writer_queue.put((fn, future))
        return await future

    async def execute_write(self, sql: str, params: Sequence[Any] = ()) -> None:
        """Execute a single SQL write statement inside a serialized transaction."""
        param_tuple = tuple(params)

        def _op(conn: sqlite3.Connection, _vs: VectorStore) -> None:
            conn.execute(sql, param_tuple)

        await self.run_write(_op)

    def _fetch_one_sync(self, sql: str, params: tuple[Any, ...]) -> dict[str, Any] | None:
        read_conn = self._require_read_conn()
        with self._read_lock:
            row = read_conn.execute(sql, params).fetchone()
        return dict(row) if row is not None else None

    def _fetch_all_sync(self, sql: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
        read_conn = self._require_read_conn()
        with self._read_lock:
            rows = read_conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    async def fetch_one(self, sql: str, params: Sequence[Any] = ()) -> dict[str, Any] | None:
        """Fetch a single row as a dict, or None if not found."""
        self._require_read_conn()
        return await asyncio.to_thread(self._fetch_one_sync, sql, tuple(params))

    async def fetch_all(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        """Fetch all matching rows as a list of dicts."""
        self._require_read_conn()
        return await asyncio.to_thread(self._fetch_all_sync, sql, tuple(params))

    async def get_metadata(self, key: str) -> str | None:
        """Read a value from ``index_metadata`` by key."""
        row = await self.fetch_one("SELECT value FROM index_metadata WHERE key = ?", (key,))
        return str(row["value"]) if row is not None else None

    async def set_metadata(self, key: str, value: str) -> None:
        """Upsert a value in ``index_metadata``."""
        now = _utc_now_iso()

        def _op(conn: sqlite3.Connection, _vs: VectorStore) -> None:
            conn.execute(
                "INSERT INTO index_metadata(key, value, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                "updated_at = excluded.updated_at",
                (key, value, now),
            )

        await self.run_write(_op)

    async def get_corpus_epoch(self) -> int:
        """Return the current ``corpus_epoch`` integer."""
        value = await self.get_metadata("corpus_epoch")
        return int(value) if value is not None else 0

    async def get_graph_epoch(self) -> int:
        """Return the current ``graph_epoch`` integer."""
        value = await self.get_metadata("graph_epoch")
        return int(value) if value is not None else 0

    async def _bump_epoch(self, key: str) -> int:
        now = _utc_now_iso()

        def _op(conn: sqlite3.Connection, _vs: VectorStore) -> int:
            row = conn.execute("SELECT value FROM index_metadata WHERE key = ?", (key,)).fetchone()
            current = int(row["value"]) if row is not None else 0
            updated = current + 1
            conn.execute(
                "INSERT INTO index_metadata(key, value, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                "updated_at = excluded.updated_at",
                (key, str(updated), now),
            )
            return updated

        return await self.run_write(_op)

    async def bump_corpus_epoch(self) -> int:
        """Atomically increment and return ``corpus_epoch``."""
        return await self._bump_epoch("corpus_epoch")

    async def bump_graph_epoch(self) -> int:
        """Atomically increment and return ``graph_epoch``."""
        return await self._bump_epoch("graph_epoch")

    async def log_ingestion_error(self, file_path: str, stage: str, error_message: str) -> str:
        """Record an ingestion failure and return its generated ``error_id``."""
        error_id = str(uuid.uuid4())
        now = _utc_now_iso()

        def _op(conn: sqlite3.Connection, _vs: VectorStore) -> str:
            conn.execute(
                "INSERT INTO ingestion_errors(error_id, file_path, stage, error_message, "
                "created_at) VALUES (?, ?, ?, ?, ?)",
                (error_id, file_path, stage, error_message, now),
            )
            return error_id

        return await self.run_write(_op)

    async def get_counts(self) -> dict[str, int]:
        """Return row counts for the primary storage tables."""

        def _read_counts() -> dict[str, int]:
            read_conn = self._require_read_conn()
            counts: dict[str, int] = {}
            with self._read_lock:
                for table in _COUNT_TABLES:
                    row = read_conn.execute(f"SELECT COUNT(*) AS cnt FROM {table}").fetchone()
                    counts[table] = int(row["cnt"]) if row is not None else 0
            return counts

        self._require_read_conn()
        return await asyncio.to_thread(_read_counts)
