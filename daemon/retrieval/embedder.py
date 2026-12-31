"""Local embedding backends for Kestrel.

Provides a lazily loaded quantized ONNX embedder backed by ``fastembed`` and a
fast, deterministic, zero-network hashing embedder used for offline CI and as
a graceful fallback when the ONNX model cannot be loaded.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast, runtime_checkable

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from daemon.storage.db import DatabaseManager

logger = logging.getLogger(__name__)

Float32Array = npt.NDArray[np.float32]
EmbedderBackend = Literal["fastembed", "fallback", "unloaded"]

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_BLAKE2B_PERSON = b"kestrel-embed"
_WORD_WEIGHT = 1.0
_TRIGRAM_WEIGHT = 0.4


class EmbeddingDimensionMismatchError(RuntimeError):
    """Raised when an embedder's vectors do not match the indexed dimension."""


@runtime_checkable
class BaseEmbedder(Protocol):
    """Structural interface implemented by all Kestrel embedders."""

    model_name: str
    embedding_dim: int

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Embed a batch of texts into unit-normalized float32 vectors."""
        ...

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query into a unit-normalized float32 vector."""
        ...


def _l2_normalize(vector: Float32Array) -> Float32Array:
    """Return ``vector`` L2-normalized in place, leaving zero vectors unchanged."""
    norm = float(np.linalg.norm(vector))
    if norm > 0.0:
        vector /= norm
    return vector


class DeterministicHashEmbedder:
    """Fast deterministic embedder using BLAKE2b signed feature hashing.

    Projects lowercased word tokens and character 3-grams into a fixed-size
    float32 vector using stable (process-independent) signed feature hashing,
    then L2-normalizes the result. Suitable for unit tests, offline CI, and as
    a fallback when ``fastembed`` is unavailable.
    """

    def __init__(
        self,
        embedding_dim: int = 384,
        model_name: str = "deterministic-hash",
    ) -> None:
        if embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be positive, got {embedding_dim}")
        self.embedding_dim = int(embedding_dim)
        self.model_name = model_name
        self._feature_cache: dict[str, tuple[int, float]] = {}

    def _feature_signature(self, feature: str) -> tuple[int, float]:
        """Return the stable (index, sign) bucket for a feature string."""
        cached = self._feature_cache.get(feature)
        if cached is not None:
            return cached

        digest = hashlib.blake2b(
            feature.encode("utf-8"),
            digest_size=16,
            person=_BLAKE2B_PERSON,
        ).digest()
        index = int.from_bytes(digest[:8], "little") % self.embedding_dim
        sign = 1.0 if digest[8] & 1 else -1.0
        signature = (index, sign)
        self._feature_cache[feature] = signature
        return signature

    def _embed_one(self, text: str) -> Float32Array:
        vector = np.zeros(self.embedding_dim, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return vector

        features: dict[str, float] = {}
        for token in tokens:
            features[f"w:{token}"] = _WORD_WEIGHT
            token_length = len(token)
            if token_length >= 3:
                for offset in range(token_length - 2):
                    trigram = token[offset : offset + 3]
                    features[f"c:{trigram}"] = _TRIGRAM_WEIGHT

        for feature, weight in features.items():
            index, sign = self._feature_signature(feature)
            vector[index] += sign * weight

        return _l2_normalize(vector)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Embed texts into a ``(len(texts), embedding_dim)`` float32 array."""
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        output = np.zeros((len(texts), self.embedding_dim), dtype=np.float32)
        for row, text in enumerate(texts):
            output[row] = self._embed_one(text)
        return output

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query into a ``(embedding_dim,)`` float32 array."""
        return self._embed_one(query)


class LocalEmbedder:
    """Lazily loaded local ONNX embedder with deterministic offline fallback.

    ``fastembed`` is imported and the quantized ONNX model is loaded only on
    the first embedding call, keeping cold daemon startup fast. Returned
    vectors are guaranteed to be float32, unit L2-normalized, and shaped
    ``(n, embedding_dim)``.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        embedding_dim: int = 384,
        *,
        allow_fallback: bool = True,
        prefer_fallback: bool = False,
    ) -> None:
        if embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be positive, got {embedding_dim}")

        self.model_name = model_name
        self.embedding_dim = int(embedding_dim)
        self._allow_fallback = allow_fallback
        self._prefer_fallback = prefer_fallback

        self._lock = threading.Lock()
        self._backend: EmbedderBackend = "unloaded"
        self._model: Any | None = None
        self._fallback: DeterministicHashEmbedder | None = None

        if prefer_fallback:
            self._fallback = DeterministicHashEmbedder(self.embedding_dim, self.model_name)
            self._backend = "fallback"

    @property
    def backend_name(self) -> EmbedderBackend:
        """Return the active backend name: ``fastembed``, ``fallback`` or ``unloaded``."""
        return self._backend

    def _ensure_loaded_locked(self) -> None:
        """Load the ONNX backend once. Caller must hold ``self._lock``."""
        if self._backend != "unloaded":
            return

        if self._prefer_fallback:
            self._fallback = DeterministicHashEmbedder(self.embedding_dim, self.model_name)
            self._backend = "fallback"
            return

        try:
            from fastembed import TextEmbedding

            model = TextEmbedding(model_name=self.model_name)
        except Exception as exc:
            if not self._allow_fallback:
                raise
            logger.warning(
                "Failed to initialize fastembed model %r (%s); falling back to "
                "DeterministicHashEmbedder",
                self.model_name,
                exc,
            )
            self._fallback = DeterministicHashEmbedder(self.embedding_dim, self.model_name)
            self._model = None
            self._backend = "fallback"
            return

        self._model = model
        self._fallback = None
        self._backend = "fastembed"

    def _validate_vectors(self, vectors: np.ndarray, expected_count: int) -> Float32Array:
        """Validate shape/dtype and return unit-normalized float32 vectors."""
        array = np.asarray(vectors)
        if array.ndim != 2 or array.shape != (expected_count, self.embedding_dim):
            raise EmbeddingDimensionMismatchError(
                f"Embedder {self.model_name!r} returned vectors with shape "
                f"{array.shape}, expected ({expected_count}, {self.embedding_dim}). "
                "Check the configured embedding model and dimension; rebuild the "
                "index with `kestrel reindex --vectors` if needed."
            )

        if array.dtype != np.float32:
            array = array.astype(np.float32, copy=False)
        if not np.all(np.isfinite(array)):
            raise ValueError(f"Embedder {self.model_name!r} returned non-finite values")

        norms = np.linalg.norm(array, axis=1, keepdims=True)
        safe_norms = np.where(norms > 0.0, norms, 1.0)
        normalized = (array / safe_norms).astype(np.float32, copy=False)
        return cast(Float32Array, normalized)

    def _embed_texts_locked(self, texts: list[str]) -> Float32Array:
        """Embed a non-empty batch. Caller must hold ``self._lock``."""
        if self._backend == "fallback":
            if self._fallback is None:
                self._fallback = DeterministicHashEmbedder(self.embedding_dim, self.model_name)
            vectors = self._fallback.embed_texts(texts)
            return self._validate_vectors(vectors, len(texts))

        assert self._model is not None
        raw_vectors = list(self._model.embed(texts))
        vectors = np.asarray(raw_vectors, dtype=np.float32)
        return self._validate_vectors(vectors, len(texts))

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Embed texts into a ``(len(texts), embedding_dim)`` float32 array."""
        text_list = list(texts)
        if not text_list:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        with self._lock:
            self._ensure_loaded_locked()
            return self._embed_texts_locked(text_list)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query into a ``(embedding_dim,)`` float32 array."""
        return cast(Float32Array, self.embed_texts([query])[0])

    async def validate_against_db(
        self,
        db: DatabaseManager,
        *,
        strict_model: bool = False,
    ) -> None:
        """Validate embedder configuration against ``index_metadata``.

        Raises ``EmbeddingDimensionMismatchError`` if the stored embedding
        dimension differs from this embedder. Logs a warning (or raises when
        ``strict_model=True``) if the stored embedding model differs.
        """
        stored_dim = await db.get_metadata("embedding_dim")
        if stored_dim is not None and int(stored_dim) != self.embedding_dim:
            raise EmbeddingDimensionMismatchError(
                f"Embedding dimension mismatch: database index uses {stored_dim} "
                f"dimensions, but embedder {self.model_name!r} produces "
                f"{self.embedding_dim}. Rebuild vector indexes with "
                "`kestrel reindex --vectors`."
            )

        stored_model = await db.get_metadata("embedding_model")
        if stored_model is not None and stored_model != self.model_name:
            message = (
                f"Embedding model mismatch: database index uses {stored_model!r}, "
                f"but embedder is configured for {self.model_name!r}. Existing "
                "vectors may be incompatible; run `kestrel reindex --vectors` "
                "to rebuild them."
            )
            if strict_model:
                raise EmbeddingDimensionMismatchError(message)
            logger.warning("%s", message)
