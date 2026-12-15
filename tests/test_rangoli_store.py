"""Unit tests for Rangoli dataset validator and dedicated RangoliVectorStore."""

import json
import os

import numpy as np
from PIL import Image

from retrieval.build_rangoli_index import validate_rangoli_dataset
from retrieval.rangoli_store import RangoliVectorStore, format_blueprints_for_prompt


class _DeterministicFakeEmbedder:
    """Fast local bag-of-keywords embedder for offline unit tests."""

    def __init__(self, dimension: int = 8):
        self.dimension = dimension
        self._keywords = [
            "muggu", "dot", "floral", "lotus", "sikku", "kambi", "geometric", "star"
        ]

    def _encode(self, text: str) -> np.ndarray:
        t = text.lower()
        vec = np.array([1.0 if kw in t else 0.05 for kw in self._keywords], dtype=np.float32)
        norm = np.linalg.norm(vec)
        return vec / (norm if norm > 0 else 1.0)

    def embed_text(self, text: str) -> np.ndarray:
        return self._encode(text)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._encode(t) for t in texts])


def _sample_entries():
    return [
        {
            "id": "r_001",
            "filename": "muggu_1.png",
            "category": "dot_based_muggu",
            "pattern_description": "Symmetrical 5x7 rectangular dot-based muggu with braided borders.",
            "symmetry_type": "4-fold_rotational",
            "dot_grid": {"applicable": True, "layout": "rectangular", "dimensions": "5x7"},
            "motifs": ["diamonds", "braided_arcs"],
            "suggested_renderer": "matplotlib",
            "palette": ["#1B0B2E", "#FFD166"],
            "construction_steps": ["Place 5x7 grid", "Connect braided arcs"],
            "source_url": "original_photo",
            "license": "Original-Author",
        },
        {
            "id": "r_002",
            "filename": "floral_1.png",
            "category": "floral_rangoli",
            "pattern_description": "Radial 12-petal lotus floral rangoli surrounded by marigold garland.",
            "symmetry_type": "12-fold_radial",
            "dot_grid": {"applicable": False, "layout": None, "dimensions": None},
            "motifs": ["lotus_petals", "marigold_ring"],
            "suggested_renderer": "matplotlib",
            "palette": ["#FF4D8D", "#FFD166"],
            "source_url": "original_photo",
            "license": "CC-BY-4.0",
        },
        {
            "id": "r_003",
            "filename": "sikku_1.png",
            "category": "sikku_kambi_kolam",
            "pattern_description": "Continuous single-line sikku kambi kolam around a 5x5 diamond pulli grid.",
            "symmetry_type": "4-fold_rotational",
            "dot_grid": {"applicable": True, "layout": "diamond", "dimensions": "1-3-5-3-1"},
            "motifs": ["continuous_loop", "teardrop_corners"],
            "suggested_renderer": "matplotlib",
            "palette": ["#5A1F18", "#FFF8E7"],
            "source_url": "original_photo",
            "license": "CC-BY-4.0",
        },
        {
            "id": "r_004",
            "filename": "geo_1.png",
            "category": "geometric_symmetrical",
            "pattern_description": "Concentric 8-fold star polygon geometric symmetrical rangoli lattice.",
            "symmetry_type": "8-fold_rotational",
            "dot_grid": {"applicable": False, "layout": "circular", "dimensions": None},
            "motifs": ["star_polygon", "radial_facets"],
            "suggested_renderer": "matplotlib",
            "palette": ["#0D1B2A", "#2EC4B6"],
            "source_url": "original_photo",
            "license": "Public Domain",
        },
    ]


def _write_solid_png(path: str, size: tuple[int, int], color: tuple[int, int, int]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img = Image.new("RGB", size, color=color)
    img.save(path)


def test_validate_rangoli_dataset_valid_and_checks(tmp_path):
    data_dir = str(tmp_path)
    entries = _sample_entries()
    colors = [(20, 40, 80), (200, 60, 120), (120, 40, 30), (30, 160, 150)]
    for e, col in zip(entries, colors):
        _write_solid_png(os.path.join(data_dir, "images", e["filename"]), (512, 512), col)
    with open(os.path.join(data_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(entries, f)

    report = validate_rangoli_dataset(data_dir=data_dir)
    assert report["valid"] is True, report["errors"]
    assert report["total_entries"] == 4
    assert report["category_counts"]["sikku_kambi_kolam"] == 1
    assert any("target: 100+" in w for w in report["warnings"])


def test_validate_detects_missing_field_invalid_cat_and_duplicates(tmp_path):
    data_dir = str(tmp_path)
    img_a = os.path.join(data_dir, "images", "a.png")
    img_b = os.path.join(data_dir, "images", "b.png")
    _write_solid_png(img_a, (256, 256), (10, 20, 30))
    _write_solid_png(img_b, (256, 256), (10, 20, 30))  # exact duplicate of a.png

    bad_entries = [
        {
            "id": "dup_1",
            "filename": "a.png",
            "category": "invalid_cat",
            "pattern_description": "Too short",
            "symmetry_type": "4-fold",
            "dot_grid": {"applicable": True, "layout": "diamond"},
            "source_url": "original_photo",
            "license": "CC-BY-4.0",
        },
        {
            "id": "dup_1",  # duplicate ID
            "filename": "b.png",
            "category": "floral_rangoli",
            "pattern_description": "A valid longer pattern description here.",
            "symmetry_type": "8-fold",
            "dot_grid": {"applicable": False},
            "source_url": "",  # empty required field
            "license": "CC-BY-4.0",
        },
    ]
    with open(os.path.join(data_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(bad_entries, f)

    report = validate_rangoli_dataset(data_dir=data_dir)
    assert report["valid"] is False
    errs = "\n".join(report["errors"])
    assert "Invalid category" in errs
    assert "Duplicate entry id" in errs
    assert "Exact duplicate image" in errs
    assert "source_url" in errs
    assert any("Low resolution" in w for w in report["warnings"])


def test_rangoli_store_filter_diversity_and_roundtrip(tmp_path):
    index_dir = str(tmp_path / "index")
    embedder = _DeterministicFakeEmbedder(dimension=8)
    store = RangoliVectorStore(embedder=embedder, dimension=8, index_dir=index_dir)
    store.add_blueprints(_sample_entries())
    store.save()

    reloaded = RangoliVectorStore(embedder=embedder, dimension=8, index_dir=index_dir)
    assert reloaded.load() is True
    assert len(reloaded.blueprints) == 4

    sikku_hits = reloaded.search("interlaced loop kolam", top_k=2, category="sikku_kambi_kolam", layout="diamond")
    assert len(sikku_hits) == 1
    assert sikku_hits[0]["id"] == "r_003"

    sym_hits = reloaded.search("rangoli", top_k=2, symmetry_type="4-fold")
    assert {h["id"] for h in sym_hits} == {"r_001", "r_003"}

    all_first = reloaded.search("rangoli", top_k=1, diversity_offset=0)[0]["id"]
    all_second = reloaded.search("rangoli", top_k=1, diversity_offset=1)[0]["id"]
    assert all_first != all_second

    prompt_text = format_blueprints_for_prompt(sikku_hits)
    assert "### Retrieved Rangoli Reference Blueprints" in prompt_text
    assert "r_003" in prompt_text
    assert "continuous_loop" in prompt_text
