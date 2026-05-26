"""Embedding service wrapper."""

import hashlib
import os
from typing import List, Union

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None


def _optional_backend_disabled(env_var: str) -> bool:
    value = os.environ.get(env_var, "")
    return value.lower() in {"1", "true", "yes", "on"}


class _HashEmbeddingModel:
    """Deterministic local fallback used when transformer embeddings are unavailable."""

    def __init__(self, dimension: int):
        self._dimension = dimension

    def get_sentence_embedding_dimension(self) -> int:
        return self._dimension

    def encode(
        self,
        texts: List[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        del show_progress_bar
        vectors = np.vstack([self._encode_one(text) for text in texts]).astype(np.float32)

        if normalize_embeddings:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vectors = vectors / norms

        return vectors

    def _encode_one(self, text: str) -> np.ndarray:
        vector = np.zeros(self._dimension, dtype=np.float32)
        tokens = text.lower().split()
        if not tokens:
            tokens = [""]

        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            for offset in range(0, len(digest), 4):
                chunk = digest[offset : offset + 4]
                index = int.from_bytes(chunk, "little") % self._dimension
                sign = 1.0 if chunk[0] % 2 == 0 else -1.0
                vector[index] += sign

        return vector


class EmbeddingService:
    """Embedding service with an offline-safe fallback backend."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        dimension: int = 384,
    ):
        """
        Args:
            model_name: Embedding model name.
            device: Runtime device (`cpu` or `cuda`).
            dimension: Expected embedding width for fallback embeddings.
        """
        self.backend = "hash"
        self.dimension = dimension
        self.model = self._build_model(model_name=model_name, device=device, dimension=dimension)
        self.dimension = int(self.model.get_sentence_embedding_dimension())

    def _build_model(self, model_name: str, device: str, dimension: int):
        if SentenceTransformer is None:
            return _HashEmbeddingModel(dimension)

        if _optional_backend_disabled("EVOLVE_DISABLE_SENTENCE_TRANSFORMERS"):
            return _HashEmbeddingModel(dimension)

        try:
            model = SentenceTransformer(model_name, device=device)
        except Exception:
            return _HashEmbeddingModel(dimension)

        self.backend = "sentence-transformers"
        return model

    def encode(
        self,
        texts: Union[str, List[str]],
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Encode text into embedding vectors.

        Args:
            texts: A single string or a list of strings.
            normalize: Whether to L2-normalize embeddings.

        Returns:
            Array of shape `(n, dimension)`.
        """
        if isinstance(texts, str):
            texts = [texts]

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )

        return np.array(embeddings, dtype=np.float32)

    def get_dimension(self) -> int:
        """Return the embedding dimension."""
        return self.dimension
