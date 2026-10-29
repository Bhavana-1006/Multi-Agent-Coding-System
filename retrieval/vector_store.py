import json
import os
import warnings
from typing import Any, Dict, List, Optional

import numpy as np

from retrieval.embedder import Embedder

# Try importing FAISS; fall back gracefully if unavailable
try:
    import faiss

    FAISS_AVAILABLE = True
except ImportError:
    faiss = None
    FAISS_AVAILABLE = False
    warnings.warn(
        "[VectorStore] faiss-cpu is not installed. Falling back to NumPy cosine similarity search.",
        UserWarning,
        stacklevel=2,
    )


class VectorStore:
    """
    FAISS-based vector store for semantic code and algorithm retrieval.

    Features:
    - Uses FAISS IndexFlatIP with L2-normalized embeddings for exact cosine similarity search.
    - Embeds text via the Embedder class (all-MiniLM-L6-v2 by default).
    - Supports dynamic document ingestion, FAISS index persistence (save/load), and default index building.
    - Provides graceful fallback to pure NumPy cosine similarity if FAISS is not installed.
    """

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        dimension: int = 384,
    ):
        """
        Initialize the VectorStore.

        Args:
            embedder: Embedder instance (creates a new Embedder if None).
            dimension: Embedding vector dimension (default 384).
        """
        self.embedder = embedder if embedder is not None else Embedder(dimension=dimension)
        self.dimension = dimension
        self.documents: List[Dict[str, Any]] = []
        self.index = None
        self._vectors: Optional[np.ndarray] = None  # Backup for NumPy fallback or serialization

    def _init_index(self) -> None:
        """
        Initialize a new empty FAISS index or NumPy vector buffer.
        """
        if FAISS_AVAILABLE:
            self.index = faiss.IndexFlatIP(self.dimension)
        else:
            self._vectors = np.empty((0, self.dimension), dtype=np.float32)

    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """
        Add documents to the vector store and update the FAISS index.

        Args:
            documents: List of document dicts. Each dict must include 'title', 'content', and 'category'.
        """
        if not documents:
            return

        if self.index is None and (self._vectors is None or len(self._vectors) == 0):
            self._init_index()

        # Format texts for embedding (combines title, category, and content for rich semantic search)
        cleaned_docs: List[Dict[str, Any]] = []
        texts_to_embed: List[str] = []

        for doc in documents:
            title = doc.get("title") or doc.get("topic") or "Untitled"
            category = doc.get("category", "General")
            content = doc.get("content", "")

            cleaned_docs.append({
                "title": title,
                "category": category,
                "content": content,
            })
            texts_to_embed.append(f"{title} ({category}): {content}")

        # Compute embeddings in batch
        embeddings = self.embedder.embed_batch(texts_to_embed)
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

        # Normalize embeddings for cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1e-12
        embeddings = embeddings / norms

        if FAISS_AVAILABLE:
            if self.index is None:
                self._init_index()
            self.index.add(embeddings)
        else:
            if self._vectors is None or len(self._vectors) == 0:
                self._vectors = embeddings
            else:
                self._vectors = np.vstack([self._vectors, embeddings])

        self.documents.extend(cleaned_docs)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for the most relevant documents matching a query string.

        Args:
            query: The search query (e.g. user requirement or problem description).
            top_k: Number of top results to return (default 5).

        Returns:
            List of dicts representing the most similar documents, each containing
            'title', 'category', 'content', and 'score' (cosine similarity score).
        """
        if not self.documents:
            # Attempt to auto-build default index if unpopulated
            self.build_default_index()
            if not self.documents:
                return []

        k = min(top_k, len(self.documents))
        if k <= 0:
            return []

        # Embed query text and normalize
        query_vec = self.embedder.embed_text(query).reshape(1, -1).astype(np.float32)
        norm = np.linalg.norm(query_vec)
        if norm > 0:
            query_vec = query_vec / norm

        results: List[Dict[str, Any]] = []

        if FAISS_AVAILABLE and self.index is not None and self.index.ntotal > 0:
            try:
                scores, indices = self.index.search(query_vec, k)
                for score, idx in zip(scores[0], indices[0]):
                    if 0 <= idx < len(self.documents):
                        doc_copy = dict(self.documents[idx])
                        doc_copy["score"] = float(score)
                        results.append(doc_copy)
                return results
            except Exception as e:
                warnings.warn(
                    f"[VectorStore] FAISS search error ({e}). Falling back to NumPy search.",
                    UserWarning,
                    stacklevel=2,
                )

        # Fallback NumPy cosine similarity search
        if self._vectors is not None and len(self._vectors) > 0:
            sims = np.dot(self._vectors, query_vec.T).flatten()
            top_indices = np.argsort(-sims)[:k]
            for idx in top_indices:
                if 0 <= idx < len(self.documents):
                    doc_copy = dict(self.documents[idx])
                    doc_copy["score"] = float(sims[idx])
                    results.append(doc_copy)

        return results

    def save_index(self, path: str) -> None:
        """
        Persist the FAISS index and documents metadata to disk.

        Args:
            path: Target file path or directory.
        """
        if not self.documents:
            warnings.warn("[VectorStore] No documents to save.", UserWarning, stacklevel=2)
            return

        # Determine index and metadata file locations
        base_dir, ext = os.path.splitext(path)
        if ext in (".faiss", ".bin", ".index"):
            index_path = path
            meta_path = f"{base_dir}_docs.json"
        elif ext:
            index_path = f"{path}.faiss"
            meta_path = f"{path}_docs.json"
        else:
            os.makedirs(path, exist_ok=True)
            index_path = os.path.join(path, "index.faiss")
            meta_path = os.path.join(path, "documents.json")

        parent = os.path.dirname(index_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        # Save metadata
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(self.documents, f, indent=2, ensure_ascii=False)

        # Save FAISS index or fallback vectors
        if FAISS_AVAILABLE and self.index is not None:
            faiss.write_index(self.index, index_path)
        elif self._vectors is not None:
            np.save(f"{index_path}.npy", self._vectors)

    def load_index(self, path: str) -> None:
        """
        Load a persisted FAISS index and documents metadata from disk.

        Args:
            path: Source file path or directory where index was saved.
        """
        base_dir, ext = os.path.splitext(path)
        if ext in (".faiss", ".bin", ".index"):
            index_path = path
            meta_path = f"{base_dir}_docs.json"
        elif ext:
            index_path = f"{path}.faiss"
            meta_path = f"{path}_docs.json"
        else:
            index_path = os.path.join(path, "index.faiss")
            meta_path = os.path.join(path, "documents.json")

        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Metadata file not found at '{meta_path}'")

        with open(meta_path, "r", encoding="utf-8") as f:
            self.documents = json.load(f)

        if FAISS_AVAILABLE and os.path.exists(index_path):
            self.index = faiss.read_index(index_path)
        elif os.path.exists(f"{index_path}.npy"):
            self._vectors = np.load(f"{index_path}.npy")
        else:
            warnings.warn(
                f"[VectorStore] FAISS index file '{index_path}' not found. Re-indexing documents.",
                UserWarning,
                stacklevel=2,
            )
            docs = list(self.documents)
            self.documents = []
            self.add_documents(docs)

    def build_default_index(self, kb_path: Optional[str] = None) -> "VectorStore":
        """
        Build the FAISS index from the default knowledge base file.

        Args:
            kb_path: Optional custom path to knowledge_base.json.

        Returns:
            Self instance for chaining.
        """
        if kb_path is None:
            kb_path = os.path.join(os.path.dirname(__file__), "knowledge_base.json")

        if os.path.exists(kb_path):
            with open(kb_path, "r", encoding="utf-8") as f:
                docs = json.load(f)
        else:
            warnings.warn(
                f"[VectorStore] Knowledge base not found at '{kb_path}'. Using fallback entries.",
                UserWarning,
                stacklevel=2,
            )
            docs = [
                {
                    "title": "Two Pointers Technique",
                    "category": "Algorithm Patterns",
                    "content": "For sorted arrays and palindrome strings, use left and right pointers moving inward to achieve O(N) time and O(1) space.",
                },
                {
                    "title": "Breadth-First Search",
                    "category": "Algorithm Patterns",
                    "content": "Use collections.deque for FIFO traversal. BFS guarantees shortest path in unweighted graphs.",
                },
            ]

        self.documents = []
        self._init_index()
        self.add_documents(docs)
        return self


# Global singleton vector store instance
vector_store = VectorStore()
# Backward-compatibility alias
knowledge_store = vector_store
