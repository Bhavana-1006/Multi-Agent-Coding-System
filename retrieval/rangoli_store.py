"""Dedicated FAISS-backed vector store for structured Rangoli/Kolam/Muggu blueprints.

Keeps the general coding knowledge_base.json completely isolated so standard
software-engineering benchmarks (e.g., HumanEval) are unaffected.
"""

import json
import os
from typing import Any, Dict, List, Optional

from retrieval.embedder import Embedder
from retrieval.vector_store import VectorStore

DEFAULT_RANGOLI_DATA_DIR = os.path.abspath(
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "rangoli_dataset")
)
DEFAULT_RANGOLI_METADATA_PATH = os.path.join(DEFAULT_RANGOLI_DATA_DIR, "metadata.json")
DEFAULT_RANGOLI_INDEX_DIR = os.path.join(DEFAULT_RANGOLI_DATA_DIR, "index")


def format_blueprint_content(entry: Dict[str, Any]) -> str:
    """Serialize a structured Rangoli metadata entry into rich searchable text."""
    parts = [
        f"ID: {entry.get('id', 'unknown')}",
        f"Category: {entry.get('category', 'dot_based_muggu')}",
        f"Description: {entry.get('pattern_description', '')}",
        f"Symmetry: {entry.get('symmetry_type', 'unspecified')}",
    ]
    dot_grid = entry.get("dot_grid") or {}
    if dot_grid.get("applicable"):
        layout = dot_grid.get("layout") or "unspecified"
        dims = dot_grid.get("dimensions") or "flexible"
        parts.append(f"Dot Grid: layout={layout}, dimensions={dims}")
    motifs = entry.get("motifs") or []
    if motifs:
        parts.append(f"Motifs: {', '.join(motifs)}")
    palette = entry.get("palette") or []
    if palette:
        parts.append(f"Palette: {', '.join(palette)}")
    renderer = entry.get("suggested_renderer")
    if renderer:
        parts.append(f"Suggested Renderer: {renderer}")
    steps = entry.get("construction_steps") or []
    if steps:
        parts.append("Construction Steps:\n" + "\n".join(f"- {s}" for s in steps))
    return "\n".join(parts)


class RangoliVectorStore:
    """
    Wraps the existing VectorStore with full Rangoli blueprint metadata,
    category/symmetry/layout filtering, and diversity-aware retrieval.
    """

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        dimension: int = 384,
        index_dir: Optional[str] = None,
        metadata_path: Optional[str] = None,
    ):
        self.vector_store = VectorStore(embedder=embedder, dimension=dimension)
        self.index_dir = index_dir or DEFAULT_RANGOLI_INDEX_DIR
        self.metadata_path = metadata_path or DEFAULT_RANGOLI_METADATA_PATH
        self.blueprints: List[Dict[str, Any]] = []
        self._by_id: Dict[str, Dict[str, Any]] = {}

    @property
    def is_populated(self) -> bool:
        return len(self.blueprints) > 0

    def add_blueprints(self, entries: List[Dict[str, Any]]) -> None:
        """Index structured Rangoli blueprint metadata entries."""
        if not entries:
            return
        docs: List[Dict[str, Any]] = []
        for entry in entries:
            bp_id = str(entry.get("id") or f"rangoli_{len(self.blueprints) + len(docs) + 1:03d}")
            category = str(entry.get("category") or "dot_based_muggu")
            content = format_blueprint_content(entry)
            docs.append({
                "title": bp_id,
                "category": category,
                "content": content,
            })
            stored = dict(entry)
            stored["id"] = bp_id
            self.blueprints.append(stored)
            self._by_id[bp_id] = stored

        self.vector_store.add_documents(docs)

    def save(self, index_dir: Optional[str] = None) -> None:
        """Persist FAISS index, search docs, and full structured blueprints."""
        target = index_dir or self.index_dir
        os.makedirs(target, exist_ok=True)
        self.vector_store.save_index(target)
        bp_path = os.path.join(target, "blueprints.json")
        with open(bp_path, "w", encoding="utf-8") as f:
            json.dump(self.blueprints, f, indent=2, ensure_ascii=False)

    def load(self, index_dir: Optional[str] = None) -> bool:
        """Load persisted index and blueprints. Returns False if not yet built."""
        target = index_dir or self.index_dir
        meta_path = os.path.join(target, "documents.json")
        bp_path = os.path.join(target, "blueprints.json")
        if not os.path.exists(meta_path) or not os.path.exists(bp_path):
            return False
        self.vector_store.load_index(target)
        with open(bp_path, "r", encoding="utf-8") as f:
            self.blueprints = json.load(f)
        self._by_id = {str(bp.get("id")): bp for bp in self.blueprints if bp.get("id")}
        return True

    def load_or_build_from_metadata(self, metadata_path: Optional[str] = None) -> bool:
        """Load persisted index if available; otherwise index from metadata.json."""
        if self.load():
            return True
        path = metadata_path or self.metadata_path
        if not os.path.exists(path):
            return False
        with open(path, "r", encoding="utf-8") as f:
            entries = json.load(f)
        if not isinstance(entries, list) or not entries:
            return False
        self.blueprints = []
        self._by_id = {}
        self.vector_store.documents = []
        self.vector_store._init_index()
        self.add_blueprints(entries)
        return True

    def search(
        self,
        query: str,
        top_k: int = 3,
        category: Optional[str] = None,
        symmetry_type: Optional[str] = None,
        layout: Optional[str] = None,
        diversity_offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant Rangoli blueprints with optional metadata filtering.
        `diversity_offset` rotates within similarly scored candidates so repeated
        generic prompts can surface varied reference designs deterministically.
        """
        if not self.blueprints:
            if not self.load_or_build_from_metadata():
                return []

        # Over-fetch so metadata filtering still has enough candidates
        fetch_k = min(len(self.blueprints), max(top_k * 5, 20))
        raw_hits = self.vector_store.search(query, top_k=fetch_k)

        filtered: List[Dict[str, Any]] = []
        for hit in raw_hits:
            bp_id = hit.get("title")
            bp = self._by_id.get(bp_id)
            if bp is None:
                continue
            if category and bp.get("category") != category:
                continue
            if symmetry_type and symmetry_type.lower() not in str(bp.get("symmetry_type", "")).lower():
                continue
            if layout:
                dg = bp.get("dot_grid") or {}
                if str(dg.get("layout") or "").lower() != layout.lower():
                    continue
            enriched = dict(bp)
            enriched["score"] = float(hit.get("score", 0.0))
            filtered.append(enriched)

        if not filtered:
            return []

        # Deterministic diversity rotation over the filtered pool when requested
        if diversity_offset and len(filtered) > top_k:
            shift = diversity_offset % len(filtered)
            filtered = filtered[shift:] + filtered[:shift]

        return filtered[:top_k]


def format_blueprints_for_prompt(blueprints: List[Dict[str, Any]]) -> str:
    """Format retrieved Rangoli blueprints for inclusion in agent prompts."""
    if not blueprints:
        return "No Rangoli reference blueprints retrieved."
    blocks: List[str] = []
    for i, bp in enumerate(blueprints, start=1):
        score = bp.get("score")
        score_str = f" [relevance: {score:.3f}]" if score is not None else ""
        blocks.append(f"[{i}] Blueprint {bp.get('id', i)}{score_str}\n{format_blueprint_content(bp)}")
    return "### Retrieved Rangoli Reference Blueprints\n" + "\n\n".join(blocks)


# Global lazy singleton (does NOT load or touch disk until used)
rangoli_store = RangoliVectorStore()
