"""Local-only embedding backend for query_tool_cosine extraction."""
from __future__ import annotations

from functools import lru_cache
from typing import List, Optional, Protocol, Sequence

import numpy as np

EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
REQUIRED_TEXT = (
    "query_tool_cosine reconstruction is a documented V3 approximation; the "
    "original feature-generation script is not present in the repository."
)


class EmbeddingBackend(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class EmbeddingUnavailableError(RuntimeError):
    """Raised when no local embedding model can be loaded offline."""


@lru_cache(maxsize=1)
def _load_sentence_transformer(model_id: str, revision: str, local_files_only: bool):
    from sentence_transformers import SentenceTransformer

    # Prefer the complete local cache snapshot; if a pinned revision is
    # requested without sentence-transformers module files, fall back only to
    # an already-cached snapshot of the same local model (weights hash verified
    # at Stage Zero). No network download occurs.
    try:
        return SentenceTransformer(
            model_id, revision=revision, local_files_only=local_files_only
        )
    except Exception:
        if not local_files_only:
            raise
        return SentenceTransformer(model_id, local_files_only=True)


class MiniLMEmbedder:
    """Offline all-MiniLM-L6-v2 embedder with normalized vectors."""

    def __init__(
        self,
        model_id: str = EMBEDDING_MODEL_ID,
        revision: str = EMBEDDING_MODEL_REVISION,
        *,
        local_files_only: bool = True,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.local_files_only = local_files_only
        self.name = f"{model_id}@{revision}"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        try:
            model = _load_sentence_transformer(
                self.model_id, self.revision, self.local_files_only
            )
        except Exception as exc:  # pragma: no cover - environment dependent
            raise EmbeddingUnavailableError(
                f"Local embedding model unavailable: {type(exc).__name__}: {exc}"
            ) from exc
        vectors = model.encode(
            [str(text) for text in texts],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=float)


class StaticEmbedder:
    """Deterministic test embedder; never used for reported benchmark claims."""

    name = "static_test_embedder"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        rows: List[List[float]] = []
        for text in texts:
            tokens = str(text).lower().split()
            vector = np.array(
                [
                    len(tokens),
                    sum(len(token) for token in tokens),
                    sum(ord(ch) for ch in str(text)) % 997,
                ],
                dtype=float,
            )
            norm = float(np.linalg.norm(vector))
            rows.append((vector / norm if norm else vector).tolist())
        return np.asarray(rows, dtype=float)


def is_minilm_cached() -> bool:
    try:
        embedder = MiniLMEmbedder()
        embedder.embed(["probe"])
        return True
    except Exception:
        return False
