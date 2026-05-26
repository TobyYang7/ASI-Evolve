"""FAISS index wrapper."""

import os
import pickle
from pathlib import Path
from threading import RLock
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import faiss
except ImportError:
    faiss = None


def _optional_backend_disabled(env_var: str) -> bool:
    value = os.environ.get(env_var, "")
    return value.lower() in {"1", "true", "yes", "on"}


class FAISSIndex:
    """Manage vector indexing for similarity search, with a numpy fallback."""

    def __init__(
        self,
        dimension: int = 384,
        index_type: str = "IP",
        storage_path: Optional[Path] = None,
    ):
        """
        Args:
            dimension: Vector dimension.
            index_type: Index type, either `IP` or `L2`.
            storage_path: Optional persistence path.
        """
        self.dimension = dimension
        self.index_type = index_type
        self.storage_path = Path(storage_path) if storage_path else None
        self.lock = RLock()
        self.use_faiss = faiss is not None and not _optional_backend_disabled("EVOLVE_DISABLE_FAISS")

        self.id_to_idx: Dict[int, int] = {}
        self.idx_to_id: Dict[int, int] = {}
        self.next_idx = 0
        self._vectors: Dict[int, np.ndarray] = {}

        self._reset_backend()

        if self.storage_path:
            self._load()

    def add(self, node_id: int, vector: np.ndarray):
        """
        Add a vector to the index.

        Args:
            node_id: Node identifier.
            vector: Vector to index.
        """
        with self.lock:
            if node_id in self.id_to_idx:
                return

            vector = self._prepare_vector(vector)

            if self.use_faiss:
                self.index.add(vector)
            else:
                self._vectors[node_id] = vector.reshape(-1)

            self.id_to_idx[node_id] = self.next_idx
            self.idx_to_id[self.next_idx] = node_id
            self.next_idx += 1

    def add_batch(self, node_ids: List[int], vectors: np.ndarray):
        """Add a batch of vectors."""
        with self.lock:
            for i, node_id in enumerate(node_ids):
                if node_id not in self.id_to_idx:
                    self.add(node_id, vectors[i])

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> List[Tuple[int, float]]:
        """
        Search for similar vectors.

        Args:
            query_vector: Query vector.
            top_k: Maximum number of results.
            score_threshold: Minimum similarity threshold.

        Returns:
            List of `(node_id, score)` tuples.
        """
        with self.lock:
            if not self.id_to_idx:
                return []

            query_vector = self._prepare_vector(query_vector)

            if self.use_faiss:
                k = min(top_k, self.index.ntotal)
                scores, indices = self.index.search(query_vector, k)

                results = []
                for score, idx in zip(scores[0], indices[0]):
                    if idx < 0:
                        continue
                    if score < score_threshold:
                        continue
                    node_id = self.idx_to_id.get(idx)
                    if node_id is not None:
                        results.append((node_id, float(score)))
                return results

            query = query_vector.reshape(-1)
            results = []
            for node_id, vector in self._vectors.items():
                if self.index_type == "IP":
                    score = float(np.dot(query, vector))
                else:
                    score = -float(np.linalg.norm(query - vector))

                if score >= score_threshold:
                    results.append((node_id, score))

            results.sort(key=lambda item: item[1], reverse=True)
            return results[:top_k]

    def remove(self, node_id: int):
        """Mark a vector as removed from the active id mapping."""
        with self.lock:
            if node_id not in self.id_to_idx:
                return

            idx = self.id_to_idx.pop(node_id)
            self.idx_to_id.pop(idx, None)
            self._vectors.pop(node_id, None)

            if self.use_faiss:
                self._rebuild_faiss_index()

    def _prepare_vector(self, vector: np.ndarray) -> np.ndarray:
        vector = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        if vector.shape[1] != self.dimension:
            raise ValueError(
                f"Vector dimension mismatch: expected {self.dimension}, got {vector.shape[1]}"
            )
        return self._normalize(vector)

    def _normalize(self, vectors: np.ndarray) -> np.ndarray:
        """L2-normalize vectors when using inner-product search."""
        if self.index_type == "IP":
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1
            return vectors / norms
        return vectors

    def _reset_backend(self):
        if self.use_faiss:
            if self.index_type == "IP":
                self.index = faiss.IndexFlatIP(self.dimension)
            else:
                self.index = faiss.IndexFlatL2(self.dimension)
        else:
            self.index = None
            self._vectors = {}

    def _rebuild_faiss_index(self):
        if not self.use_faiss:
            return

        active_vectors = {
            node_id: self._vectors[node_id]
            for node_id in list(self._vectors.keys())
            if node_id in self.id_to_idx
        }

        self._reset_backend()
        self._vectors = active_vectors

        old_mappings = list(self.id_to_idx.keys())
        self.id_to_idx = {}
        self.idx_to_id = {}
        self.next_idx = 0

        for node_id in old_mappings:
            vector = active_vectors.get(node_id)
            if vector is not None:
                self.add(node_id, vector)

    def save(self):
        """Persist the index and id mappings to disk."""
        if not self.storage_path:
            return

        with self.lock:
            self.storage_path.mkdir(parents=True, exist_ok=True)

            meta_file = self.storage_path / "faiss_meta.pkl"
            meta = {
                "id_to_idx": self.id_to_idx,
                "idx_to_id": self.idx_to_id,
                "next_idx": self.next_idx,
                "vectors": self._vectors,
                "use_faiss": self.use_faiss,
            }
            with open(meta_file, "wb") as f:
                pickle.dump(meta, f)

            if self.use_faiss:
                index_file = self.storage_path / "faiss.index"
                faiss.write_index(self.index, str(index_file))

    def _load(self):
        """Load a persisted index if one exists."""
        if not self.storage_path:
            return

        meta_file = self.storage_path / "faiss_meta.pkl"
        if not meta_file.exists():
            return

        with self.lock:
            with open(meta_file, "rb") as f:
                meta = pickle.load(f)

            self.id_to_idx = meta.get("id_to_idx", {})
            self.idx_to_id = meta.get("idx_to_id", {})
            self.next_idx = meta.get("next_idx", 0)
            self._vectors = meta.get("vectors", {})

            if self.use_faiss:
                index_file = self.storage_path / "faiss.index"
                if index_file.exists():
                    self.index = faiss.read_index(str(index_file))
                else:
                    self._rebuild_faiss_index()

    def reset(self):
        """Reset the in-memory and persisted index state."""
        with self.lock:
            self.id_to_idx.clear()
            self.idx_to_id.clear()
            self.next_idx = 0
            self._vectors.clear()
            self._reset_backend()

            if self.storage_path:
                for f in self.storage_path.glob("faiss*"):
                    f.unlink()

    @property
    def size(self) -> int:
        """Return the number of active vectors."""
        return len(self.id_to_idx)
