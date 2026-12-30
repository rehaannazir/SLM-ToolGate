"""Local-only embedding backend for query_tool_cosine extraction.

Implements the recovered V5.2 notebook embedding step exactly:
``AutoTokenizer`` / ``AutoModel`` from the pinned local snapshot of
``sentence-transformers/all-MiniLM-L6-v2``, padding/truncation to
``max_length=256``, attention-masked mean pooling, and L2 normalization.
No network access is attempted when ``local_files_only=True`` (default).
"""
from __future__ import annotations

from functools import lru_cache
from typing import List, Optional, Protocol, Sequence, Tuple

import numpy as np

EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_SEQUENCE_LENGTH = 256
REQUIRED_TEXT = (
    "query_tool_cosine reconstruction uses the recovered V5.2 notebook formula; "
    "the exact definition is verified against the frozen raw master."
)


class EmbeddingBackend(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class EmbeddingUnavailableError(RuntimeError):
    """Raised when no local embedding model can be loaded offline."""


@lru_cache(maxsize=2)
def _load_local_backbone(model_id: str, revision: str, local_files_only: bool):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        local_files_only=local_files_only,
    )
    model = AutoModel.from_pretrained(
        model_id,
        revision=revision,
        local_files_only=local_files_only,
    )
    model.eval()
    return tokenizer, model


def _mean_pool(last_hidden, attention_mask):
    import torch

    mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
    summed = torch.sum(last_hidden * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


class MiniLMEmbedder:
    """Offline pinned all-MiniLM-L6-v2 embedder producing L2-normalized vectors."""

    name: str

    def __init__(
        self,
        model_id: str = EMBEDDING_MODEL_ID,
        revision: str = EMBEDDING_MODEL_REVISION,
        *,
        local_files_only: bool = True,
        batch_size: int = 64,
        max_length: int = MAX_SEQUENCE_LENGTH,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.local_files_only = local_files_only
        self.batch_size = max(1, int(batch_size))
        self.max_length = int(max_length)
        self.name = f"{model_id}@{revision}"

    def _load(self):
        try:
            return _load_local_backbone(
                self.model_id, self.revision, self.local_files_only
            )
        except Exception as exc:  # pragma: no cover - environment dependent
            raise EmbeddingUnavailableError(
                f"Local embedding model unavailable: {type(exc).__name__}: {exc}"
            ) from exc

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        tokenizer, model = self._load()
        encoded_texts: List[str] = [str(text) for text in texts]
        if not encoded_texts:
            return np.zeros((0, 0), dtype=float)
        batches: List[np.ndarray] = []
        try:
            with torch.inference_mode():
                for start in range(0, len(encoded_texts), self.batch_size):
                    batch = encoded_texts[start : start + self.batch_size]
                    encoded = tokenizer(
                        batch,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    )
                    output = model(**encoded)
                    pooled = _mean_pool(
                        output.last_hidden_state, encoded["attention_mask"]
                    )
                    pooled = F.normalize(pooled, p=2, dim=1)
                    batches.append(pooled.cpu().numpy())
        except Exception as exc:  # pragma: no cover - environment dependent
            raise EmbeddingUnavailableError(
                f"Local embedding failed: {type(exc).__name__}: {exc}"
            ) from exc
        return np.concatenate(batches, axis=0).astype(float)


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
