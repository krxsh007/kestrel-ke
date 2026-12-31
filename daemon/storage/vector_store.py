"""Vector storage backend using sqlite-vec with automatic NumPy fallback."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)

VectorBackend = Literal["sqlite-vec", "numpy"]
Float32Array = npt.NDArray[np.float32]

_SQLITE_IN_CHUNK_SIZE = 500


@dataclass(frozen=True)
class VectorSearchResult:
    """Single nearest-neighbor vector search hit."""

    item_id: str
    score: float


def _l2_distance_to_cosine(distance: float) -> float:
    """Convert Euclidean distance between unit vectors into cosine similarity."""
    return max(-1.0, min(1.0, 1.0 - 0.5 * (distance * distance)))


class VectorStore:
    """Stores unit-normalized float32 embeddings with sqlite-vec and NumPy fallback.

    Embeddings are always persisted in the relational BLOB tables so switching
    between sqlite-vec and NumPy fallback never loses vector data. When
    sqlite-vec loads successfully, parallel vec0 virtual tables are created
    using default L2 distance on unit-normalized vectors, converting L2
    distance back to exact cosine similarity across all sqlite-vec builds.
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        embedding_dim: int,
        *,
        force_numpy_fallback: bool = False,
    ) -> None:
        if embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be positive, got {embedding_dim}")

        self._conn = conn
        self.embedding_dim = int(embedding_dim)
        self.backend: VectorBackend = "numpy"

        if force_numpy_fallback:
            logger.warning("sqlite-vec disabled via force_numpy_fallback; using NumPy backend")
            return

        if self._try_init_sqlite_vec():
            self.backend = "sqlite-vec"
        else:
            self.backend = "numpy"

    def _try_init_sqlite_vec(self) -> bool:
        """Attempt to load sqlite-vec and create vec0 virtual tables."""
        ext_enabled = False
        try:
            import sqlite_vec

            self._conn.enable_load_extension(True)
            ext_enabled = True
            sqlite_vec.load(self._conn)
        except Exception as exc:
            logger.warning("Failed to load sqlite-vec (%s); falling back to NumPy backend", exc)
            return False
        finally:
            if ext_enabled:
                self._conn.enable_load_extension(False)

        try:
            self._conn.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS block_vectors USING vec0("
                f"block_id TEXT PRIMARY KEY, embedding float[{self.embedding_dim}])"
            )
            self._conn.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS semantic_cache_vectors USING vec0("
                f"cache_id TEXT PRIMARY KEY, query_embedding float[{self.embedding_dim}])"
            )
        except sqlite3.Error as exc:
            logger.warning(
                "Failed to initialize sqlite-vec virtual tables (%s); falling back to NumPy",
                exc,
            )
            return False

        return True

    def _normalize(self, vector: Sequence[float] | npt.NDArray[np.floating]) -> Float32Array:
        """Validate dimensionality, cast to float32, and L2-normalize."""
        arr = np.asarray(vector, dtype=np.float32)
        if arr.ndim != 1 or arr.shape[0] != self.embedding_dim:
            raise ValueError(
                f"Expected 1D vector of length {self.embedding_dim}, got shape {arr.shape}"
            )
        norm = float(np.linalg.norm(arr))
        if norm > 0.0:
            arr = arr / norm
        return arr

    def upsert_block_vector(
        self,
        block_id: str,
        vector: Sequence[float] | npt.NDArray[np.floating],
    ) -> None:
        """Insert or update the embedding for a block."""
        normalized = self._normalize(vector)
        blob = normalized.tobytes()
        self._conn.execute(
            "INSERT INTO block_vectors_blob(block_id, embedding) VALUES (?, ?) "
            "ON CONFLICT(block_id) DO UPDATE SET embedding = excluded.embedding",
            (block_id, blob),
        )
        if self.backend == "sqlite-vec":
            self._conn.execute("DELETE FROM block_vectors WHERE block_id = ?", (block_id,))
            self._conn.execute(
                "INSERT INTO block_vectors(block_id, embedding) VALUES (?, ?)",
                (block_id, blob),
            )

    def delete_block_vector(self, block_id: str) -> None:
        """Delete the embedding for a block if present."""
        self._conn.execute("DELETE FROM block_vectors_blob WHERE block_id = ?", (block_id,))
        if self.backend == "sqlite-vec":
            self._conn.execute("DELETE FROM block_vectors WHERE block_id = ?", (block_id,))

    def search_block_vectors(
        self,
        query_vector: Sequence[float] | npt.NDArray[np.floating],
        top_k: int = 50,
        allowed_block_ids: set[str] | None = None,
    ) -> list[VectorSearchResult]:
        """Search block embeddings by cosine similarity."""
        if top_k <= 0:
            return []
        if allowed_block_ids is not None and len(allowed_block_ids) == 0:
            return []

        query = self._normalize(query_vector)
        if self.backend == "sqlite-vec" and np.any(query):
            return self._search_vec0_table(
                vec_table="block_vectors",
                blob_table="block_vectors_blob",
                id_column="block_id",
                vec_column="embedding",
                query=query,
                top_k=top_k,
                allowed_ids=allowed_block_ids,
            )
        return self._search_blob_table(
            blob_table="block_vectors_blob",
            id_column="block_id",
            vec_column="embedding",
            query=query,
            top_k=top_k,
            allowed_ids=allowed_block_ids,
        )

    def upsert_cache_vector(
        self,
        cache_id: str,
        vector: Sequence[float] | npt.NDArray[np.floating],
    ) -> None:
        """Insert or update the query embedding for a semantic cache entry."""
        normalized = self._normalize(vector)
        blob = normalized.tobytes()
        self._conn.execute(
            "INSERT INTO semantic_cache_vectors_blob(cache_id, query_embedding) VALUES (?, ?) "
            "ON CONFLICT(cache_id) DO UPDATE SET query_embedding = excluded.query_embedding",
            (cache_id, blob),
        )
        if self.backend == "sqlite-vec":
            self._conn.execute(
                "DELETE FROM semantic_cache_vectors WHERE cache_id = ?",
                (cache_id,),
            )
            self._conn.execute(
                "INSERT INTO semantic_cache_vectors(cache_id, query_embedding) VALUES (?, ?)",
                (cache_id, blob),
            )

    def delete_cache_vector(self, cache_id: str) -> None:
        """Delete the query embedding for a semantic cache entry if present."""
        self._conn.execute(
            "DELETE FROM semantic_cache_vectors_blob WHERE cache_id = ?",
            (cache_id,),
        )
        if self.backend == "sqlite-vec":
            self._conn.execute(
                "DELETE FROM semantic_cache_vectors WHERE cache_id = ?",
                (cache_id,),
            )

    def search_cache_vectors(
        self,
        query_vector: Sequence[float] | npt.NDArray[np.floating],
        top_k: int = 10,
    ) -> list[VectorSearchResult]:
        """Search semantic cache query embeddings by cosine similarity."""
        if top_k <= 0:
            return []

        query = self._normalize(query_vector)
        if self.backend == "sqlite-vec" and np.any(query):
            return self._search_vec0_table(
                vec_table="semantic_cache_vectors",
                blob_table="semantic_cache_vectors_blob",
                id_column="cache_id",
                vec_column="query_embedding",
                query=query,
                top_k=top_k,
                allowed_ids=None,
            )
        return self._search_blob_table(
            blob_table="semantic_cache_vectors_blob",
            id_column="cache_id",
            vec_column="query_embedding",
            query=query,
            top_k=top_k,
            allowed_ids=None,
        )

    def _search_vec0_table(
        self,
        *,
        vec_table: str,
        blob_table: str,
        id_column: str,
        vec_column: str,
        query: Float32Array,
        top_k: int,
        allowed_ids: set[str] | None,
    ) -> list[VectorSearchResult]:
        """Query a sqlite-vec vec0 table, falling back to exact BLOB scan if needed."""
        query_blob = query.tobytes()
        if allowed_ids is None:
            rows = self._conn.execute(
                f"SELECT {id_column}, distance FROM {vec_table} "
                f"WHERE {vec_column} MATCH ? AND k = ? ORDER BY distance",
                (query_blob, top_k),
            ).fetchall()
            return [
                VectorSearchResult(
                    item_id=str(row[0]),
                    score=_l2_distance_to_cosine(float(row[1])),
                )
                for row in rows
            ]

        total_row = self._conn.execute(f"SELECT COUNT(*) FROM {vec_table}").fetchone()
        total_count = int(total_row[0]) if total_row is not None else 0
        if total_count == 0:
            return []

        fetch_k = min(total_count, max(top_k * 4, top_k))
        rows = self._conn.execute(
            f"SELECT {id_column}, distance FROM {vec_table} "
            f"WHERE {vec_column} MATCH ? AND k = ? ORDER BY distance",
            (query_blob, fetch_k),
        ).fetchall()
        filtered = [
            VectorSearchResult(
                item_id=str(row[0]),
                score=_l2_distance_to_cosine(float(row[1])),
            )
            for row in rows
            if str(row[0]) in allowed_ids
        ]
        if len(filtered) >= top_k or fetch_k >= total_count:
            return filtered[:top_k]

        # Sparse allowed set: fall back to exact filtered NumPy scan for full recall.
        return self._search_blob_table(
            blob_table=blob_table,
            id_column=id_column,
            vec_column=vec_column,
            query=query,
            top_k=top_k,
            allowed_ids=allowed_ids,
        )

    def _search_blob_table(
        self,
        *,
        blob_table: str,
        id_column: str,
        vec_column: str,
        query: Float32Array,
        top_k: int,
        allowed_ids: set[str] | None,
    ) -> list[VectorSearchResult]:
        """Exact cosine similarity search over a BLOB table using NumPy."""
        if allowed_ids is not None and len(allowed_ids) <= _SQLITE_IN_CHUNK_SIZE:
            allowed_list = list(allowed_ids)
            placeholders = ",".join("?" for _ in allowed_list)
            rows = self._conn.execute(
                f"SELECT {id_column}, {vec_column} FROM {blob_table} "
                f"WHERE {id_column} IN ({placeholders})",
                tuple(allowed_list),
            ).fetchall()
        else:
            rows = self._conn.execute(
                f"SELECT {id_column}, {vec_column} FROM {blob_table}"
            ).fetchall()

        if not rows:
            return []

        ids: list[str] = []
        vectors: list[Float32Array] = []
        for row in rows:
            item_id = str(row[0])
            if allowed_ids is not None and item_id not in allowed_ids:
                continue
            raw = row[1]
            vec = np.frombuffer(raw, dtype=np.float32)
            if vec.shape[0] != self.embedding_dim:
                continue
            ids.append(item_id)
            vectors.append(vec)

        if not ids:
            return []

        matrix = np.vstack(vectors)
        scores = matrix @ query
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [
            VectorSearchResult(
                item_id=ids[int(idx)],
                score=float(max(-1.0, min(1.0, float(scores[int(idx)])))),
            )
            for idx in order
        ]
