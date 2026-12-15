# Rangoli Reference Dataset Directory

Place your 100+ curated, original Rangoli reference images in `images/` and record their metadata in `metadata.json`.

## Target Category Counts (100–120 Original Designs)
- `dot_based_muggu` (25–30 images)
- `floral_rangoli` (25–30 images)
- `sikku_kambi_kolam` (25–30 images)
- `geometric_symmetrical` (25–30 images)

## Required Fields per Entry (`metadata.json`)
- `id`: unique identifier (e.g., `"rangoli_001"`)
- `filename`: relative path inside `images/` (e.g., `"sikku_kolam_001.jpg"`)
- `category`: one of the 4 categories above
- `pattern_description`: clear structural description (>= 15 chars)
- `symmetry_type`: e.g., `"4-fold_rotational"`, `"8-fold_radial"`, `"bilateral"`
- `dot_grid`: object with `applicable` (`bool`), optional `layout`, optional `dimensions`
- `source_url`: original provenance URL (or `"original_photo"` for self-created images)
- `license`: e.g., `"CC-BY-4.0"`, `"Public Domain"`, `"Original-Author"`

Optional blueprint fields used in Phase 4 RAG-guided code generation:
- `motifs`, `palette`, `suggested_renderer` (`"matplotlib"` | `"turtle"`), `construction_steps`

## Quality Rules
- Minimum resolution: `512 × 512` pixels.
- No exact or perceptual duplicates (no rotated/flipped/color-shifted copies counted as original designs).
- Clear contrast, unwatermarked, full pattern visible.

## Validate & Build FAISS Index
```powershell
# Validate metadata, image files, resolution, and duplicates
.\venv\Scripts\python.exe retrieval/build_rangoli_index.py

# Validate and build persisted FAISS index in data/rangoli_dataset/index/
.\venv\Scripts\python.exe retrieval/build_rangoli_index.py --build-index
```
