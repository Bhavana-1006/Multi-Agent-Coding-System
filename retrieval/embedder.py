"""
Embedder module for generating dense vector embeddings from text.

Example usage:
```python
embedder = Embedder()
vec = embedder.embed_text("binary search algorithm")  # shape: (384,)
vecs = embedder.embed_batch(["sorting", "recursion"])  # shape: (2, 384)
```
"""

from typing import List, Optional, Union
import numpy as np


class Embedder:
    """
    Sentence-transformers embedding wrapper featuring lazy model loading,
    automatic CUDA GPU acceleration detection with CPU fallback,
    batch encoding, and L2 unit-normalization for cosine similarity.

    Example usage:
        embedder = Embedder()
        vec = embedder.embed_text("binary search algorithm")  # shape: (384,)
        vecs = embedder.embed_batch(["sorting", "recursion"])  # shape: (2, 384)
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: Optional[str] = None,
        dimension: int = 384,
        **kwargs,
    ):
        """
        Initialize the Embedder without loading the model immediately.

        Args:
            model_name: SentenceTransformer model identifier (default: "all-MiniLM-L6-v2").
            device: Explicit execution device ('cuda', 'cpu') or None for auto-detection.
            dimension: Dimensionality of embeddings (default: 384 for all-MiniLM-L6-v2).
        """
        self.model_name = model_name
        self.requested_device = device
        self._dimension = dimension
        self._model = None
        self._model_loaded = False
        self._device: Optional[str] = None

    @property
    def _is_loaded(self) -> bool:
        """Backward-compatible property for checking if model is loaded."""
        return self._model_loaded

    @_is_loaded.setter
    def _is_loaded(self, value: bool) -> None:
        self._model_loaded = value

    @property
    def device(self) -> str:
        """
        Active execution device ('cuda' or 'cpu').
        Auto-detects CUDA GPU availability on access, falling back to CPU.
        """
        if self._device is None:
            if self.requested_device is not None:
                self._device = self.requested_device
            else:
                try:
                    import torch
                    self._device = "cuda" if torch.cuda.is_available() else "cpu"
                except ImportError:
                    self._device = "cpu"
        return self._device

    @device.setter
    def device(self, val: str) -> None:
        self._device = val

    def _load_model(self) -> None:
        """
        Private method that loads the SentenceTransformer model on first use.
        Stores the loaded model in self._model and marks self._model_loaded as True.

        Raises:
            ImportError: If sentence-transformers is not installed.
            RuntimeError: If model download or initialization fails.
        """
        if self._model_loaded:
            return

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. Please install it using: pip install sentence-transformers"
            ) from exc

        try:
            # First attempt to load with local_files_only to quickly use cached weights without network delays
            try:
                self._model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                    local_files_only=True,
                )
            except Exception:
                # If not cached locally or failed, attempt regular download/loading
                self._model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                )
            self._model_loaded = True
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load or download embedding model '{self.model_name}': {exc}. "
                "Please verify your internet connection or check if the model name is valid."
            ) from exc

    def get_embedding_dimension(self) -> int:
        """
        Returns the dimensionality of the embeddings (384 for the default model).
        """
        if self._model is not None:
            if hasattr(self._model, "get_embedding_dimension"):
                dim = self._model.get_embedding_dimension()
                if dim is not None:
                    return int(dim)
            elif hasattr(self._model, "get_sentence_embedding_dimension"):
                dim = self._model.get_sentence_embedding_dimension()
                if dim is not None:
                    return int(dim)
        return self._dimension

    @property
    def dimension(self) -> int:
        """Backward-compatible dimension property."""
        return self.get_embedding_dimension()

    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate a normalized embedding vector for a single text string.

        Args:
            text: A single string to embed.

        Returns:
            A 384-dimensional numpy array of dtype float32, normalized to unit length
            (L2 normalization). Returns a zero vector if the input string is empty.
        """
        dim = self.get_embedding_dimension()
        if not text or not text.strip():
            return np.zeros(dim, dtype=np.float32)

        self._load_model()
        vec = self._model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vec = np.asarray(vec, dtype=np.float32).flatten()
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """
        Generate normalized embedding vectors for a list of text strings using batch encoding.

        Args:
            texts: A list of strings to embed.

        Returns:
            A 2D numpy array of shape (n, 384) with dtype float32, with all vectors normalized
            to unit length. Returns an empty array of shape (0, 384) if texts is empty.
        """
        dim = self.get_embedding_dimension()
        if not texts:
            return np.empty((0, dim), dtype=np.float32)

        self._load_model()

        results = np.zeros((len(texts), dim), dtype=np.float32)
        valid_indices = [i for i, t in enumerate(texts) if t and t.strip()]

        if valid_indices:
            valid_texts = [texts[i] for i in valid_indices]
            embeddings = self._model.encode(
                valid_texts,
                batch_size=32,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            embeddings = np.asarray(embeddings, dtype=np.float32)
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            embeddings = embeddings / norms

            for idx, emb in zip(valid_indices, embeddings):
                results[idx] = emb

        return results
