"""Validate Rangoli dataset metadata/images and optionally build the FAISS RAG index."""

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from execution.rangoli_generator import RANGOLI_CATEGORIES
from retrieval.rangoli_store import (
    DEFAULT_RANGOLI_DATA_DIR,
    DEFAULT_RANGOLI_INDEX_DIR,
    DEFAULT_RANGOLI_METADATA_PATH,
    RangoliVectorStore,
)

REQUIRED_FIELDS = (
    "id",
    "filename",
    "category",
    "pattern_description",
    "symmetry_type",
    "dot_grid",
    "source_url",
    "license",
)
VALID_LAYOUTS = {"rectangular", "square", "diamond", "circular", "hexagonal", None}
VALID_RENDERERS = {"matplotlib", "turtle"}
MIN_IMAGE_DIM = 512


def compute_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_ahash(path: str, hash_size: int = 8) -> Optional[int]:
    """Compute a 64-bit perceptual average hash using Pillow (no extra deps)."""
    try:
        from PIL import Image
    except ImportError:
        return None
    with Image.open(path) as img:
        gray = img.convert("L").resize((hash_size, hash_size), Image.Resampling.LANCZOS)
        pixels = np.asarray(gray, dtype=np.float32)
    mean = float(pixels.mean())
    bits = (pixels > mean).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def validate_rangoli_dataset(
    data_dir: str = DEFAULT_RANGOLI_DATA_DIR,
    metadata_path: Optional[str] = None,
    min_dim: int = MIN_IMAGE_DIM,
    near_dup_threshold: int = 4,
    check_images: bool = True,
) -> Dict[str, Any]:
    """
    Validate metadata.json and referenced images for completeness, resolution,
    category balance, and exact/near duplicate detection.
    """
    meta_file = metadata_path or os.path.join(data_dir, "metadata.json")
    images_dir = os.path.join(data_dir, "images")
    errors: List[str] = []
    warnings: List[str] = []
    category_counts: Counter = Counter()

    if not os.path.exists(meta_file):
        return {
            "valid": False,
            "total_entries": 0,
            "category_counts": {},
            "errors": [f"Metadata file not found: {meta_file}"],
            "warnings": [],
        }

    try:
        with open(meta_file, "r", encoding="utf-8") as f:
            entries = json.load(f)
    except Exception as exc:
        return {
            "valid": False,
            "total_entries": 0,
            "category_counts": {},
            "errors": [f"Failed to parse JSON metadata: {exc}"],
            "warnings": [],
        }

    if not isinstance(entries, list):
        return {
            "valid": False,
            "total_entries": 0,
            "category_counts": {},
            "errors": ["metadata.json root must be a JSON array of pattern entries."],
            "warnings": [],
        }

    seen_ids = set()
    seen_sha: Dict[str, str] = {}
    seen_ahash: List[Tuple[str, int]] = []

    pil_available = True
    try:
        from PIL import Image
    except ImportError:
        pil_available = False
        Image = None  # type: ignore[assignment]
        if check_images:
            warnings.append("Pillow not installed; skipping resolution and perceptual hash checks.")

    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"Entry #{idx} is not a JSON object.")
            continue

        entry_id = str(entry.get("id") or f"index_{idx}")
        for field in REQUIRED_FIELDS:
            if field not in entry or entry[field] is None or (isinstance(entry[field], str) and not entry[field].strip()):
                errors.append(f"[{entry_id}] Missing or empty required field '{field}'.")

        if entry_id in seen_ids:
            errors.append(f"[{entry_id}] Duplicate entry id.")
        seen_ids.add(entry_id)

        cat = entry.get("category")
        if cat not in RANGOLI_CATEGORIES:
            errors.append(f"[{entry_id}] Invalid category '{cat}'. Expected one of {RANGOLI_CATEGORIES}.")
        else:
            category_counts[cat] += 1

        desc = str(entry.get("pattern_description") or "").strip()
        if desc and len(desc) < 15:
            warnings.append(f"[{entry_id}] Short pattern_description (< 15 chars).")

        dg = entry.get("dot_grid")
        if not isinstance(dg, dict) or not isinstance(dg.get("applicable"), bool):
            errors.append(f"[{entry_id}] 'dot_grid' must be an object with boolean 'applicable'.")
        elif dg.get("layout") not in VALID_LAYOUTS:
            errors.append(f"[{entry_id}] Invalid dot_grid.layout '{dg.get('layout')}'.")

        renderer = entry.get("suggested_renderer")
        if renderer is not None and renderer not in VALID_RENDERERS:
            errors.append(f"[{entry_id}] Invalid suggested_renderer '{renderer}'.")

        if not check_images:
            continue

        filename = str(entry.get("filename") or "").strip()
        if not filename:
            continue
        img_path = os.path.join(images_dir, filename)
        if not os.path.exists(img_path):
            errors.append(f"[{entry_id}] Referenced image not found: {img_path}")
            continue

        sha = compute_sha256(img_path)
        if sha in seen_sha:
            errors.append(f"[{entry_id}] Exact duplicate image of '{seen_sha[sha]}' ({filename}).")
        else:
            seen_sha[sha] = entry_id

        if pil_available and Image is not None:
            try:
                with Image.open(img_path) as img:
                    w, h = img.size
                    if w < min_dim or h < min_dim:
                        warnings.append(f"[{entry_id}] Low resolution {w}x{h} (< {min_dim}x{min_dim}).")
                ah = compute_ahash(img_path)
                if ah is not None:
                    for prev_id, prev_ah in seen_ahash:
                        if hamming_distance(ah, prev_ah) <= near_dup_threshold:
                            warnings.append(
                                f"[{entry_id}] Possible near-duplicate of '{prev_id}' (perceptual hash distance <= {near_dup_threshold})."
                            )
                            break
                    seen_ahash.append((entry_id, ah))
            except Exception as exc:
                errors.append(f"[{entry_id}] Failed to open image '{filename}': {exc}")

    if len(entries) < 100:
        warnings.append(f"Dataset currently has {len(entries)} entries (target: 100+ original designs).")

    return {
        "valid": len(errors) == 0,
        "total_entries": len(entries),
        "category_counts": dict(category_counts),
        "errors": errors,
        "warnings": warnings,
    }


def build_index(
    data_dir: str = DEFAULT_RANGOLI_DATA_DIR,
    metadata_path: Optional[str] = None,
    index_dir: Optional[str] = None,
) -> RangoliVectorStore:
    """Load validated metadata entries and persist the FAISS index."""
    meta_file = metadata_path or os.path.join(data_dir, "metadata.json")
    target_index = index_dir or os.path.join(data_dir, "index")
    with open(meta_file, "r", encoding="utf-8") as f:
        entries = json.load(f)
    store = RangoliVectorStore(index_dir=target_index, metadata_path=meta_file)
    store.add_blueprints(entries)
    store.save(target_index)
    return store


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Rangoli dataset and build FAISS index.")
    parser.add_argument("--data-dir", default=DEFAULT_RANGOLI_DATA_DIR, help="Dataset root directory.")
    parser.add_argument("--metadata", default=None, help="Override path to metadata.json.")
    parser.add_argument("--index-dir", default=DEFAULT_RANGOLI_INDEX_DIR, help="Output index directory.")
    parser.add_argument("--build-index", action="store_true", help="Build and save FAISS index if valid.")
    parser.add_argument("--skip-images", action="store_true", help="Validate metadata schema only.")
    args = parser.parse_args()

    report = validate_rangoli_dataset(
        data_dir=args.data_dir,
        metadata_path=args.metadata,
        check_images=not args.skip_images,
    )
    print(json.dumps(report, indent=2))
    if not report["valid"]:
        return 1

    if args.build_index:
        store = build_index(data_dir=args.data_dir, metadata_path=args.metadata, index_dir=args.index_dir)
        print(f"Built Rangoli FAISS index with {len(store.blueprints)} blueprints at {args.index_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
