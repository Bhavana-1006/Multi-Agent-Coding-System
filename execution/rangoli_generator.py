"""Detection, constraint parsing, and multi-category parametric Matplotlib generators for Indian rangoli (kolam/muggu) designs."""

import hashlib
import re
from typing import Any, Dict, List, Optional, Tuple

from execution.visual_sandbox import is_function_signature_requirement

RANGOLI_CATEGORIES = (
    "dot_based_muggu",
    "floral_rangoli",
    "sikku_kambi_kolam",
    "geometric_symmetrical",
)

_RANGOLI_RE = re.compile(
    r"\b(rangoli|kolam|mugg(?:u|ulu)|chukkala|sankranti|alpona|alpana|mandana|chowkpurana)\b",
    re.IGNORECASE,
)

# Category-specific keyword patterns (checked in priority order)
_SIKKU_RE = re.compile(
    r"\b(sikku|kambi|chiku|interlac(?:e|ed|ing)|continuous[\s-]+loop|woven\s+loop|knot\s+kolam|single[\s-]line\s+kolam|braid(?:ed)?\s+kolam|pongal|spiral|swirl|freehand|sanskar\s*bharti)\b",
    re.IGNORECASE,
)
_CHUKKALA_RE = re.compile(
    r"\b(chukkala|mugg(?:u|ulu)|sankranti|pulli|telugu\s+muggu|dot[\s-]*(?:based|grid|arrangement)|dotted\s+(?:rangoli|muggu|kolam))\b",
    re.IGNORECASE,
)
_DOT_SEQUENCE_RE = re.compile(
    r"\b(\d{1,2}(?:\s*[-\u2013\u2014,]\s*\d{1,2}){2,})\b"
)
_STRAIGHT_LINE_RE = re.compile(
    r"\b(straight[\s-]*(?:line|lines|connecting|connect)|linear|sharp\s+lines?|geometric\s+lines?)\b",
    re.IGNORECASE,
)
_CURVED_LOOP_RE = re.compile(
    r"\b(curv(?:ed|es?)|interlock(?:ing|ed)?|loop(?:s|ed|ing)?|wave(?:s|d)?|braid(?:ed)?|bezier|arc(?:s)?|swirl(?:ing|s)?)\b",
    re.IGNORECASE,
)
_CONTINUOUS_LOOP_RE = re.compile(
    r"\b(continuous[\s-]*loop|single[\s-]*line|unbroken\s+loop|closed\s+loop|sikku|kambi)\b",
    re.IGNORECASE,
)
_SANKRANTI_RE = re.compile(
    r"\b(sankranti|pongal|bhogi|makar\s+sankranti|telugu\s+(?:traditional\s+)?mugg(?:u|ulu)|gobbemma)\b",
    re.IGNORECASE,
)
_FLORAL_RE = re.compile(
    r"\b(floral|flowers?|lotus(?:es)?|petals?|marigolds?|roses?|paisleys?|vines?|blooms?|diyas?|lamps?|blossoms?|bouquets?|leaf|leaves|pookalams?|onam|peacocks?|butterfl(?:y|ies)|swans?|parrots?|garlands?|festiv\w*|diwali|deepavali)\b",
    re.IGNORECASE,
)
_GEOMETRIC_RE = re.compile(
    r"\b(geometric|geometry|star|hexagram|octagram|polygon|hexagon|octagon|triangle|triangles|diamond\s+star|kaleidoscope|concentric|mandala|sacred|sun|moon|swastik\w*|om|ganesh\w*|chakra|yantra|prism|tile|mosaic|symmetric\w*)\b",
    re.IGNORECASE,
)
_DOT_MUGGU_RE = re.compile(
    r"\b(muggu|pulli|dot[\s-]*based|dots?|grid|rows?|cols?|columns?)\b",
    re.IGNORECASE,
)

_DISTINCT_COLORS_RE = re.compile(
    r"\b(?:each\s+(?:having\s+)?(?:a\s+)?different\s+colou?rs?|different\s+colou?rs?|multi[\s-]?colou?r(?:ed)?|rainbow|every\s+petal\s+(?:a\s+)?different\s+colou?r|distinct\s+colou?rs?|colou?rful\s+wings?|varied\s+colou?rs?)\b",
    re.IGNORECASE,
)
_LAYERS_COUNT_RE = re.compile(
    r"\b(\d{1,2})\s*(?:[\s-]?(?:layers?|rings?|tiers?|concentric\s+rings?))\b",
    re.IGNORECASE,
)
_MULTI_LAYER_RE = re.compile(
    r"\b(multi[\s-]?layer(?:ed)?|multiple\s+layers?|layered|concentric\s+(?:floral|flower|petal|ring)|nested\s+(?:rings?|layers?))\b",
    re.IGNORECASE,
)
_DIYA_COUNT_RE = re.compile(
    r"\b(\d{1,2})\s*[\s-]?(?:diyas?|lamps?|lights?)\b",
    re.IGNORECASE,
)
_PEACOCK_RE = re.compile(r"\b(peacocks?|mayur(?:a)?|mor)\b", re.IGNORECASE)
_BUTTERFLY_RE = re.compile(r"\b(butterfl(?:y|ies)|titli)\b", re.IGNORECASE)
_HEART_RE = re.compile(r"\b(hearts?|heart[\s-]shaped|love\s+shaped)\b", re.IGNORECASE)
_DIWALI_RE = re.compile(r"\b(diwali|deepavali|deepawali|festival\s+of\s+lights)\b", re.IGNORECASE)
_LOTUS_RE = re.compile(r"\b(lotus(?:es)?|kamal|padma)\b", re.IGNORECASE)
_FLOWER_RE = re.compile(r"\b(flowers?|floral|blossoms?|blooms?|marigolds?|roses?|sunflowers?|dais(?:y|ies)|pookalams?|petals?)\b", re.IGNORECASE)
_SPIRAL_RE = re.compile(r"\b(spirals?|swirls?|whirl(?:s|pool)?|vortex)\b", re.IGNORECASE)
_MANDALA_RE = re.compile(r"\b(mandalas?|sunburst|chakras?)\b", re.IGNORECASE)
_EXPLICIT_GRID_RE = re.compile(
    r"\b\d{1,2}\s*(?:×|x|\*|by)\s*\d{1,2}\b|\b\d{1,2}\s*(?:dots?|pulli(?:s)?|rows?|cols?|columns?)\b",
    re.IGNORECASE,
)

# Matches patterns like "5 rows by 7 columns", "5 rows × 7 cols", "5 rows, 7 columns"
_ROWS_COLS_RE = re.compile(
    r"\b(\d{1,2})\s*rows?\s*(?:by|x|×|\*|and|,)?\s*(\d{1,2})\s*(?:cols?|columns?)\b",
    re.IGNORECASE,
)
# Matches reversed order like "7 columns by 5 rows"
_COLS_ROWS_RE = re.compile(
    r"\b(\d{1,2})\s*(?:cols?|columns?)\s*(?:by|x|×|\*|and|,)?\s*(\d{1,2})\s*rows?\b",
    re.IGNORECASE,
)
# Matches compact grid dimensions like "5×7", "5 x 7", "5 by 7", "5*7"
_GRID_PAIR_RE = re.compile(
    r"\b(\d{1,2})\s*(?:×|x|\*|by)\s*(\d{1,2})\b",
    re.IGNORECASE,
)
# Matches single dot count like "5 dots" or "grid of 7"
_SINGLE_DIM_RE = re.compile(
    r"\b(\d{1,2})\s*(?:dots?|pulli(?:s)?|grid)\b",
    re.IGNORECASE,
)

# Matches explicit petal counts like "12 petals", "8-petal", "16 petal lotus"
_PETAL_COUNT_RE = re.compile(
    r"\b(\d{1,2})\s*[\s-]?petals?\b",
    re.IGNORECASE,
)
# Matches explicit rotational symmetry fold count like "6-fold", "8 fold", "12-way"
_SYMMETRY_FOLD_RE = re.compile(
    r"\b(\d{1,2})\s*[\s-]?(?:fold|way|point(?:ed)?|sided)\b",
    re.IGNORECASE,
)
_SYMMETRY_NAMED_RE = re.compile(
    r"\b(radial|bilateral|mirror|quadrant|hexagonal|octagonal|triangular|square)\s+symmetr\w*\b",
    re.IGNORECASE,
)
_LAYOUT_DIAMOND_RE = re.compile(r"\b(diamond|staggered|rhombus|slanted)\s*(?:dot|grid|layout|pulli)?\b", re.IGNORECASE)
_LAYOUT_CIRCULAR_RE = re.compile(r"\b(circular|round|radial|concentric)\s*(?:layout|ring|rangoli|pattern)?\b", re.IGNORECASE)
_LAYOUT_RECT_RE = re.compile(r"\b(rectangular|square\s+grid|rows?\s+(?:and|by|x|×)\s+\d+|straight\s+grid)\b", re.IGNORECASE)

_NAMED_COLORS: Dict[str, str] = {
    "red": "#E71D36",
    "crimson": "#DC143C",
    "vermilion": "#E34234",
    "maroon": "#800020",
    "orange": "#FF7F11",
    "saffron": "#FF9F1C",
    "yellow": "#FFD166",
    "gold": "#F4C430",
    "golden": "#F4C430",
    "green": "#2A9D8F",
    "emerald": "#2EC4B6",
    "teal": "#008B8B",
    "cyan": "#00B4D8",
    "turquoise": "#40E0D0",
    "blue": "#277DA1",
    "royal blue": "#2563EB",
    "navy": "#1D3557",
    "indigo": "#1B0B2E",
    "purple": "#7B2CBF",
    "violet": "#9D4EDD",
    "pink": "#FF4D8D",
    "magenta": "#E01E7B",
    "coral": "#FF6B6B",
    "peach": "#FFB4A2",
    "white": "#FFF8E7",
    "ivory": "#FFF8E7",
    "cream": "#FAF3DD",
    "black": "#111111",
    "brown": "#6D3B22",
    "terracotta": "#7A2E1D",
}
_COLOR_PATTERN = re.compile(
    r"\b(" + "|".join(sorted(_NAMED_COLORS.keys(), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

# Distinct curated traditional palettes per category (cycled by deterministic variant)
_PALETTES: Dict[str, List[Dict[str, str]]] = {
    "dot_based_muggu": [
        {"bg": "#1B0B2E", "panel": "#2D124D", "primary": "#FFD166", "secondary": "#FF9F1C", "accent1": "#E71D36", "accent2": "#FF4D8D", "accent3": "#2EC4B6", "accent4": "#3BCEAC", "line": "#FFF8E7"},
        {"bg": "#14213D", "panel": "#1D3557", "primary": "#FCA311", "secondary": "#FF6B6B", "accent1": "#4ECDC4", "accent2": "#FFE66D", "accent3": "#F72585", "accent4": "#72EFDD", "line": "#F8F9FA"},
        {"bg": "#2B0F1E", "panel": "#4A1530", "primary": "#FFD166", "secondary": "#06D6A0", "accent1": "#EF476F", "accent2": "#118AB2", "accent3": "#FF9F1C", "accent4": "#F7B267", "line": "#FFFDF7"},
    ],
    "floral_rangoli": [
        {"bg": "#240B1A", "panel": "#3D1229", "primary": "#FF9F1C", "secondary": "#FFD166", "accent1": "#FF4D8D", "accent2": "#E71D36", "accent3": "#2EC4B6", "accent4": "#8AC926", "line": "#FFF8E7"},
        {"bg": "#102820", "panel": "#1A3E32", "primary": "#FFD166", "secondary": "#FF7F11", "accent1": "#FF5D8F", "accent2": "#F4A261", "accent3": "#E76F51", "accent4": "#A7C957", "line": "#FFF8E7"},
        {"bg": "#1F1135", "panel": "#321A57", "primary": "#FF6B6B", "secondary": "#FFE66D", "accent1": "#F15BB5", "accent2": "#00BBF9", "accent3": "#00F5D4", "accent4": "#FEE440", "line": "#FFFDF7"},
    ],
    "sikku_kambi_kolam": [
        {"bg": "#5A1F18", "panel": "#6E261E", "primary": "#FFF8E7", "secondary": "#FFD166", "accent1": "#E76F51", "accent2": "#F4A261", "accent3": "#FFFFFF", "accent4": "#E9C46A", "line": "#FFF8E7"},
        {"bg": "#1E293B", "panel": "#0F172A", "primary": "#FFF8E7", "secondary": "#38BDF8", "accent1": "#FBBF24", "accent2": "#F472B6", "accent3": "#FFFFFF", "accent4": "#34D399", "line": "#F8FAFC"},
        {"bg": "#2F1B12", "panel": "#402418", "primary": "#FAF3DD", "secondary": "#FF9F1C", "accent1": "#E63946", "accent2": "#F1FAEE", "accent3": "#FFFFFF", "accent4": "#FFD166", "line": "#FAF3DD"},
    ],
    "geometric_symmetrical": [
        {"bg": "#0D1B2A", "panel": "#1B263B", "primary": "#FFD166", "secondary": "#2EC4B6", "accent1": "#E63946", "accent2": "#9B5DE5", "accent3": "#00BBF9", "accent4": "#FF9F1C", "line": "#FFF8E7"},
        {"bg": "#220C2B", "panel": "#371546", "primary": "#00F5D4", "secondary": "#FEE440", "accent1": "#F15BB5", "accent2": "#00BBF9", "accent3": "#FF6B6B", "accent4": "#9B5DE5", "line": "#FFFFFF"},
        {"bg": "#1B1F24", "panel": "#2A3038", "primary": "#F4A261", "secondary": "#2A9D8F", "accent1": "#E76F51", "accent2": "#E9C46A", "accent3": "#457B9D", "accent4": "#A8DADC", "line": "#F8F9FA"},
    ],
}


def is_rangoli_requirement(requirement: str) -> bool:
    """Return True strictly when a prompt requests drawing a rangoli/kolam/muggu/alpona design."""
    if not requirement or not requirement.strip():
        return False
    if is_function_signature_requirement(requirement):
        return False
    return bool(_RANGOLI_RE.search(requirement))


def detect_rangoli_category(requirement: str) -> Optional[str]:
    """
    Classify a Rangoli prompt into one of the four supported categories.
    Returns None if the prompt is not a Rangoli request so normal coding
    prompts are never classified as Rangoli.
    """
    if not is_rangoli_requirement(requirement):
        return None
    if _SIKKU_RE.search(requirement):
        return "sikku_kambi_kolam"
    if _FLORAL_RE.search(requirement):
        return "floral_rangoli"
    if _GEOMETRIC_RE.search(requirement):
        return "geometric_symmetrical"
    if _DOT_MUGGU_RE.search(requirement):
        return "dot_based_muggu"
    return RANGOLI_CATEGORIES[_prompt_variant(requirement) % len(RANGOLI_CATEGORIES)]


def _clamp_dim(value: int, min_val: int = 2, max_val: int = 15) -> int:
    return max(min_val, min(max_val, int(value)))


def _clamp_int(value: int, min_val: int, max_val: int) -> int:
    return max(min_val, min(max_val, int(value)))


def _prompt_variant(requirement: str) -> int:
    """Compute a deterministic non-negative integer variant from prompt text."""
    if not requirement or not requirement.strip():
        return 0
    digest = hashlib.sha256(requirement.strip().lower().encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def parse_rangoli_grid(
    requirement: str,
    default_rows: int = 5,
    default_cols: int = 7,
) -> Tuple[int, int]:
    """Extract (rows, cols) dot-grid dimensions from a rangoli prompt."""
    if not requirement:
        return (default_rows, default_cols)

    m = _ROWS_COLS_RE.search(requirement)
    if m:
        return (_clamp_dim(int(m.group(1))), _clamp_dim(int(m.group(2))))

    m = _COLS_ROWS_RE.search(requirement)
    if m:
        return (_clamp_dim(int(m.group(2))), _clamp_dim(int(m.group(1))))

    m = _GRID_PAIR_RE.search(requirement)
    if m:
        return (_clamp_dim(int(m.group(1))), _clamp_dim(int(m.group(2))))

    m = _SINGLE_DIM_RE.search(requirement)
    if m:
        val = int(m.group(1))
        if 2 <= val <= 15:
            return (val, val)

    return (default_rows, default_cols)


def parse_rangoli_colors(requirement: str) -> List[str]:
    """Extract unique hex color codes for color names explicitly requested in the prompt."""
    if not requirement:
        return []
    found: List[str] = []
    for match in _COLOR_PATTERN.finditer(requirement):
        hex_val = _NAMED_COLORS[match.group(1).lower()]
        if hex_val not in found:
            found.append(hex_val)
    return found


def parse_rangoli_color_names(requirement: str) -> List[str]:
    """Extract unique human-readable color names explicitly requested in the prompt."""
    if not requirement:
        return []
    found: List[str] = []
    for match in _COLOR_PATTERN.finditer(requirement):
        name = match.group(1).lower()
        if name not in found:
            found.append(name)
    return found


def parse_dot_row_counts(
    requirement: str,
    rows: int,
    cols: int,
    layout: Optional[str] = None,
) -> Tuple[str, List[int], bool]:
    """
    Parse an explicit dot row-count sequence (e.g. '5-4-3-2-1', '7-6-5-4-3-2-1',
    '1-3-5-3-1'), diamond size, or square/rectangular grid into
    (dot_arrangement, dot_row_counts, is_sequence_explicit).
    """
    req = requirement or ""
    m = _DOT_SEQUENCE_RE.search(req)
    if m:
        raw_nums = [int(n) for n in re.findall(r"\d{1,2}", m.group(1))]
        # Guard against nonsensical numbers
        nums = [_clamp_int(n, 1, 15) for n in raw_nums if 1 <= n <= 15]
        if len(nums) >= 3:
            # Descending sequence like 5-4-3-2-1 or 7-6-5-4-3-2-1 -> full symmetric Telugu diamond
            if all(nums[i] > nums[i + 1] for i in range(len(nums) - 1)) and nums[-1] <= 2:
                full = list(reversed(nums[1:])) + nums
                return ("diamond", full, True)
            # Ascending sequence like 1-2-3-4-5 -> full symmetric Telugu diamond
            if all(nums[i] < nums[i + 1] for i in range(len(nums) - 1)) and nums[0] <= 2:
                full = nums + list(reversed(nums[:-1]))
                return ("diamond", full, True)
            # Already symmetric / custom sequence like 1-3-5-3-1 or 5-3-5
            return ("custom_sequence", nums, True)

    if layout == "diamond":
        peak = _clamp_int(max(rows, cols), 3, 13)
        if peak % 2 == 0:
            peak += 1
        asc = list(range(1, peak + 1, 2))
        if len(asc) < 3:
            asc = list(range(1, peak + 1))
        full = asc + list(reversed(asc[:-1]))
        return ("diamond", full, False)

    arrangement = "square" if rows == cols else "rectangular"
    return (arrangement, [cols] * rows, False)


def _build_display_title(spec: Dict[str, Any]) -> str:
    motif = spec.get("primary_motif", "rangoli")
    petals = spec.get("petal_count")
    folds = spec.get("symmetry_folds")
    rows, cols = spec.get("rows", 5), spec.get("cols", 7)
    if motif == "chukkala_muggu":
        pat = spec.get("muggu_pattern") or "interlocking_curved"
        arr = spec.get("dot_arrangement") or "square"
        rc_list = spec.get("dot_row_counts") or []
        if arr == "diamond" and rc_list:
            peak = max(rc_list)
            grid_desc = f"{peak}-Peak Diamond ({sum(rc_list)} Dots)"
        elif arr == "custom_sequence" and rc_list:
            grid_desc = f"Sequence {'-'.join(str(x) for x in rc_list)} ({sum(rc_list)} Dots)"
        else:
            grid_desc = f"{rows} × {cols} Dot Grid"
        pat_labels = {
            "straight_line": "Straight-Line Chukkala Muggu",
            "diamond_muggu": "Diamond Chukkala Muggu",
            "floral_muggu": "Floral Chukkala Muggu",
            "star_muggu": "Star Chukkala Muggu",
            "sikku_continuous": "Continuous-Loop Sikku Kolam",
            "interlocking_curved": "Curved Interlocking Chukkala Muggu",
            "sankranti": "Telugu Sankranti Muggu",
        }
        return f"{pat_labels.get(pat, 'Chukkala Muggu')} — {grid_desc}"
    if motif == "peacock":
        return "Peacock Rangoli — Detailed Feathers & Mandala"
    if motif == "butterfly":
        return "Butterfly Rangoli — Colourful Symmetrical Wings"
    if motif == "heart":
        return "Heart-Shaped Rangoli — Decorative Border & Florals"
    if motif == "diwali":
        return f"Diwali Rangoli — Flowers, {spec.get('diya_count', 8)} Diyas & Garland"
    if motif == "lotus":
        return f"Lotus Rangoli — {petals or 12} Symmetrical Petals"
    if motif == "flower":
        suffix = " (Distinct Colours)" if spec.get("distinct_petal_colors") else ""
        return f"Floral Rangoli — {petals or 8} Petals{suffix}"
    if motif == "geometric":
        return f"Geometric Rangoli — {folds or 8}-Fold Symmetry"
    if motif == "dot_grid_muggu":
        return f"Traditional Dotted Rangoli (Kolam) — {rows} × {cols} Grid"
    if motif == "sikku_kolam":
        label = f"Diamond ({max(rows, cols)})" if spec.get("layout") == "diamond" else f"{rows} × {cols}"
        return f"Symmetrical Sikku / Kambi Kolam — {label}"
    if motif in ("spiral", "mandala", "sun"):
        return f"{motif.title()} Rangoli — {folds or 8}-Fold Radial Pattern"
    return "AI-Generated Symmetrical Rangoli"


def parse_rangoli_constraints(requirement: str) -> Dict[str, Any]:
    """
    Extract explicit user constraints (category, primary_motif, shape, grid
    dimensions, petal count, distinct_petal_colors, layers, symmetry, layout,
    colors, decorations, diya_count) from a Rangoli prompt. Uses deterministic
    prompt-hash variation only as a fallback for unspecified fields.
    """
    req = requirement or ""
    category = detect_rangoli_category(req)
    rows, cols = parse_rangoli_grid(req)
    grid_explicit = bool(_EXPLICIT_GRID_RE.search(req))

    petal_count: Optional[int] = None
    pm = _PETAL_COUNT_RE.search(req)
    if pm:
        petal_count = _clamp_int(int(pm.group(1)), 3, 24)

    symmetry_folds: Optional[int] = None
    symmetry_label: Optional[str] = None
    sm = _SYMMETRY_FOLD_RE.search(req)
    if sm:
        symmetry_folds = _clamp_int(int(sm.group(1)), 3, 24)
        symmetry_label = f"{symmetry_folds}-fold rotational"
    else:
        nm = _SYMMETRY_NAMED_RE.search(req)
        if nm:
            kw = nm.group(1).lower()
            named_folds = {"triangular": 3, "square": 4, "quadrant": 4, "hexagonal": 6, "octagonal": 8}
            symmetry_folds = named_folds.get(kw)
            symmetry_label = f"{kw} symmetry"

    layout: Optional[str] = None
    if _LAYOUT_DIAMOND_RE.search(req):
        layout = "diamond"
    elif _LAYOUT_CIRCULAR_RE.search(req):
        layout = "circular"
    elif _LAYOUT_RECT_RE.search(req):
        layout = "rectangular"

    # Shape extraction
    if _HEART_RE.search(req):
        shape = "heart"
    elif layout == "diamond":
        shape = "diamond"
    elif layout == "rectangular" or (grid_explicit and category in ("dot_based_muggu", "sikku_kambi_kolam")):
        shape = "rectangular"
    elif category in ("dot_based_muggu", "sikku_kambi_kolam") and not layout == "circular":
        shape = "rectangular"
    else:
        shape = "circle"

    # Primary & secondary motif extraction (ordered by specificity)
    secondary_motifs: List[str] = []
    if _PEACOCK_RE.search(req):
        primary_motif = "peacock"
    elif _BUTTERFLY_RE.search(req):
        primary_motif = "butterfly"
    elif _HEART_RE.search(req):
        primary_motif = "heart"
    elif _DIWALI_RE.search(req):
        primary_motif = "diwali"
    elif _LOTUS_RE.search(req):
        primary_motif = "lotus"
    elif _SPIRAL_RE.search(req):
        primary_motif = "spiral"
    elif _MANDALA_RE.search(req) and not _FLOWER_RE.search(req):
        primary_motif = "mandala"
    elif re.search(r"\b(sikku|kambi|chiku|kolam)\b", req, re.IGNORECASE) and not re.search(r"\b(dotted|dot[\s-]*based|muggu)\b", req, re.IGNORECASE):
        primary_motif = "sikku_kolam"
    elif _GEOMETRIC_RE.search(req) and not _FLOWER_RE.search(req):
        primary_motif = "geometric"
    elif _FLOWER_RE.search(req):
        primary_motif = "flower"
    elif _DOT_MUGGU_RE.search(req):
        primary_motif = "dot_grid_muggu"
    else:
        fallback_map = {
            "dot_based_muggu": "dot_grid_muggu",
            "floral_rangoli": "flower",
            "sikku_kambi_kolam": "sikku_kolam",
            "geometric_symmetrical": "geometric",
        }
        primary_motif = fallback_map.get(category or "floral_rangoli", "flower")

    if _FLOWER_RE.search(req) and primary_motif not in ("flower", "lotus"):
        secondary_motifs.append("flowers")
    if _LOTUS_RE.search(req) and primary_motif != "lotus":
        secondary_motifs.append("lotus")

    # Decorations
    decorations: List[str] = []
    if re.search(r"\b(borders?|frames?|edging)\b", req, re.IGNORECASE):
        decorations.append("border")
    if re.search(r"\b(diyas?|lamps?|candles?|lights?)\b", req, re.IGNORECASE):
        decorations.append("diyas")
    if re.search(r"\b(leaf|leaves|foliage|vines?|sepals?)\b", req, re.IGNORECASE):
        decorations.append("leaves")
    if re.search(r"\b(marigolds?|garlands?)\b", req, re.IGNORECASE):
        decorations.append("garland")
    if re.search(r"\b(stars?|sparkles?|glitter|shimmer)\b", req, re.IGNORECASE):
        decorations.append("stars")
    if re.search(r"\b(beads?|pearls?|dots?|scallop\w*)\b", req, re.IGNORECASE):
        decorations.append("scallop")
    if re.search(r"\b(feathers?|plumes?)\b", req, re.IGNORECASE):
        decorations.append("feathers")
    if re.search(r"\b(decorative|ornate|intricate|detailed|complex|traditional)\b", req, re.IGNORECASE):
        if "border" not in decorations:
            decorations.append("border")

    distinct_petal_colors = bool(_DISTINCT_COLORS_RE.search(req))
    lm = _LAYERS_COUNT_RE.search(req)
    if lm:
        layers = _clamp_int(int(lm.group(1)), 1, 6)
    elif _MULTI_LAYER_RE.search(req):
        layers = 4
    else:
        layers = 3

    dm = _DIYA_COUNT_RE.search(req)
    diya_count = _clamp_int(int(dm.group(1)), 2, 16) if dm else 8

    # Sensible defaults for petal_count when motif is floral/lotus
    if petal_count is None and primary_motif == "lotus":
        petal_count = 12
    elif petal_count is None and primary_motif == "flower":
        petal_count = 8

    colors = parse_rangoli_colors(req)
    color_names = parse_rangoli_color_names(req)
    variant = _prompt_variant(req)

    # Check if this is an authentic dot-based Chukkala Muggu / Sankranti / Sikku Kolam prompt
    has_dot_sequence = bool(_DOT_SEQUENCE_RE.search(req))
    if has_dot_sequence:
        grid_explicit = True
    dot_arrangement, dot_row_counts, seq_explicit = parse_dot_row_counts(req, rows, cols, layout)
    if seq_explicit:
        rows = len(dot_row_counts)
        cols = max(dot_row_counts)
        grid_explicit = True
        if dot_arrangement == "diamond":
            layout = "diamond"
            shape = "diamond"
    elif dot_arrangement == "diamond":
        shape = "diamond"

    has_muggu_signal = bool(
        _CHUKKALA_RE.search(req)
        or _SANKRANTI_RE.search(req)
        or seq_explicit
        or (grid_explicit and re.search(r"\b(kolam|muggu|muggulu|chukkala|dot|dots|pulli)\b", req, re.IGNORECASE))
    )
    has_sikku_signal = bool(
        re.search(r"\b(sikku|kambi|chiku|kolam)\b", req, re.IGNORECASE)
        or _CONTINUOUS_LOOP_RE.search(req)
    )
    is_non_dot_subject = bool(
        _PEACOCK_RE.search(req)
        or _BUTTERFLY_RE.search(req)
        or _HEART_RE.search(req)
        or _DIWALI_RE.search(req)
    )
    is_chukkala_muggu = bool((has_muggu_signal or has_sikku_signal) and not is_non_dot_subject)

    # Determine specific Chukkala Muggu pattern style & line style
    muggu_pattern: Optional[str] = None
    line_style: Optional[str] = None
    continuous_loop = bool(_CONTINUOUS_LOOP_RE.search(req))
    if is_chukkala_muggu:
        if _SANKRANTI_RE.search(req):
            muggu_pattern = "sankranti"
            line_style = "mixed"
        elif continuous_loop or (re.search(r"\b(sikku|kambi)\b", req, re.IGNORECASE) and not _STRAIGHT_LINE_RE.search(req)):
            muggu_pattern = "sikku_continuous"
            line_style = "continuous_loop"
            continuous_loop = True
        elif _STRAIGHT_LINE_RE.search(req):
            muggu_pattern = "straight_line"
            line_style = "straight"
        elif re.search(r"\b(star|hexagram|octagram|yantra)\b", req, re.IGNORECASE):
            muggu_pattern = "star_muggu"
            line_style = "straight"
        elif _FLOWER_RE.search(req) or _LOTUS_RE.search(req):
            muggu_pattern = "floral_muggu"
            line_style = "curved"
        elif dot_arrangement in ("diamond", "custom_sequence"):
            muggu_pattern = "diamond_muggu"
            line_style = "straight" if _STRAIGHT_LINE_RE.search(req) else "mixed"
        elif _CURVED_LOOP_RE.search(req):
            muggu_pattern = "interlocking_curved"
            line_style = "curved"
        elif rows == cols and rows <= 5:
            muggu_pattern = "straight_line"
            line_style = "straight"
        elif rows == cols and rows >= 9:
            muggu_pattern = "interlocking_curved"
            line_style = "curved"
        else:
            # Default authentic Telugu Chukkala Muggu style for e.g. 7x7 traditional muggu
            muggu_pattern = "sankranti" if "traditional" in req.lower() and rows >= 7 else "interlocking_curved"
            line_style = "curved"

        # Default square grid for unspecified Chukkala/Sikku prompts (different from plain 5x7)
        if not grid_explicit:
            if muggu_pattern == "sankranti":
                rows, cols = 7, 7
                dot_arrangement, dot_row_counts, _ = parse_dot_row_counts("", rows, cols, layout)
            elif muggu_pattern == "sikku_continuous":
                rows, cols = 7, 7
                dot_arrangement, dot_row_counts, _ = parse_dot_row_counts("", rows, cols, layout)
            else:
                rows, cols = 5, 5
                dot_arrangement, dot_row_counts, _ = parse_dot_row_counts("", rows, cols, layout)

        primary_motif = "chukkala_muggu"
        # Ensure category stays aligned for existing tests
        if re.search(r"\b(sikku|kambi|chiku)\b", req, re.IGNORECASE) or continuous_loop:
            category = "sikku_kambi_kolam"
        else:
            category = "dot_based_muggu"

    # Determine if the new dynamic procedural engine should be preferred
    uses_dynamic_engine = (
        is_chukkala_muggu
        or primary_motif in ("peacock", "butterfly", "heart", "diwali", "lotus", "spiral", "mandala", "chukkala_muggu")
        or distinct_petal_colors
        or bool(decorations and ("diyas" in decorations or "stars" in decorations))
        or layers >= 4
        or shape == "heart"
        or ("flowers" in secondary_motifs)
    )

    spec: Dict[str, Any] = {
        "category": category,
        "primary_motif": primary_motif,
        "secondary_motifs": secondary_motifs,
        "shape": shape,
        "rows": rows,
        "cols": cols,
        "grid_explicit": grid_explicit,
        "is_chukkala_muggu": is_chukkala_muggu,
        "dot_arrangement": dot_arrangement,
        "dot_row_counts": dot_row_counts,
        "dot_spacing": 1.0,
        "muggu_pattern": muggu_pattern,
        "line_style": line_style,
        "continuous_loop": continuous_loop,
        "symmetry_type": symmetry_label or ("diamond symmetry" if dot_arrangement == "diamond" else "4-fold rotational"),
        "petal_count": petal_count,
        "distinct_petal_colors": distinct_petal_colors,
        "layers": layers,
        "symmetry_folds": symmetry_folds,
        "symmetry_label": symmetry_label,
        "layout": layout,
        "colors": colors,
        "color_names": color_names,
        "decorations": decorations,
        "diya_count": diya_count,
        "uses_dynamic_engine": uses_dynamic_engine,
        "variant": variant,
    }
    spec["display_title"] = _build_display_title(spec)
    return spec


def build_rangoli_script_from_spec(spec: Dict[str, Any]) -> str:
    """Generate a self-contained dynamic Matplotlib script directly from a parsed Rangoli design spec."""
    from execution.rangoli_engine import build_dynamic_rangoli_script

    category = spec.get("category") or "floral_rangoli"
    variant = int(spec.get("variant") or 0)
    colors = spec.get("colors") or []
    palette = _resolve_palette(category, variant, colors)
    return build_dynamic_rangoli_script(spec, palette)


def _resolve_palette(category: str, variant: int, requested_colors: Optional[List[str]]) -> Dict[str, str]:
    options = _PALETTES.get(category, _PALETTES["dot_based_muggu"])
    base = dict(options[variant % len(options)])
    if requested_colors:
        slots = ("primary", "secondary", "accent1", "accent2", "accent3", "accent4")
        for idx, color_hex in enumerate(requested_colors[: len(slots)]):
            base[slots[idx]] = color_hex
        # Keep lines crisp if user requests white/ivory
        if len(requested_colors) >= 1 and requested_colors[0] in ("#FFF8E7", "#FAF3DD", "#FFFFFF"):
            base["line"] = requested_colors[0]
    return base


def _build_dot_based_muggu_script(
    rows: int,
    cols: int,
    palette: Dict[str, str],
    layout: Optional[str] = None,
    petal_count: Optional[int] = None,
    variant: int = 0,
) -> str:
    use_diamond = layout == "diamond"
    center_petals = petal_count if petal_count is not None else 8
    bg = palette["bg"]
    deep_plum = palette["panel"]
    gold = palette["primary"]
    saffron = palette["secondary"]
    vermilion = palette["accent1"]
    magenta = palette["accent2"]
    teal = palette["accent3"]
    emerald = palette["accent4"]
    ivory = palette["line"]

    return f'''import math
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon


def _petal_points(cx, cy, length, width, angle_rad, n=36):
    """Generate smooth teardrop lotus petal coordinates oriented along angle_rad."""
    pts = []
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    for i in range(n + 1):
        t = (i / n) * math.pi
        local_x = length * math.sin(t)
        local_y = width * math.sin(2.0 * t) * 0.55 * (math.sin(t) ** 0.35)
        rx = cx + local_x * cos_a - local_y * sin_a
        ry = cy + local_x * sin_a + local_y * cos_a
        pts.append((rx, ry))
    return pts


def _draw_wave_curve(ax, x1, y1, x2, y2, amp, color, lw=2.2, zorder=4, waves=1.0, phase=0.0):
    """Draw a smooth sinusoidal kolam loop segment between two points."""
    dx, dy = x2 - x1, y2 - y1
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return
    nx, ny = -dy / dist, dx / dist
    xs, ys = [], []
    steps = 48
    for i in range(steps + 1):
        t = i / steps
        offset = amp * math.sin(t * math.pi * waves + phase)
        xs.append(x1 + dx * t + nx * offset)
        ys.append(y1 + dy * t + ny * offset)
    ax.plot(xs, ys, color=color, linewidth=lw, solid_capstyle="round", zorder=zorder)


def _draw_loop_around_dot(ax, x, y, radius, color, lw=2.0, zorder=5):
    """Draw a crisp circular halo loop around a pulli dot."""
    ring = Circle((x, y), radius, fill=False, edgecolor=color, linewidth=lw, zorder=zorder)
    ax.add_patch(ring)


def _draw_diamond(ax, cx, cy, rx, ry, fill_color, edge_color, lw=1.6, zorder=3, alpha=0.92):
    """Draw a centered symmetrical diamond motif."""
    pts = [(cx, cy + ry), (cx + rx, cy), (cx, cy - ry), (cx - rx, cy)]
    poly = Polygon(pts, closed=True, facecolor=fill_color, edgecolor=edge_color, linewidth=lw, alpha=alpha, zorder=zorder)
    ax.add_patch(poly)


def draw_rangoli(rows={rows}, cols={cols}):
    """Render a symmetrical dot-based Indian Muggu (pulli kolam) around an exact rows x cols dot grid."""
    spacing = 1.0
    half_w = (cols - 1) * spacing / 2.0
    half_h = (rows - 1) * spacing / 2.0
    use_diamond = {use_diamond!r}
    center_petals = {center_petals}

    bg_color = {bg!r}
    gold = {gold!r}
    saffron = {saffron!r}
    vermilion = {vermilion!r}
    magenta = {magenta!r}
    teal = {teal!r}
    ivory = {ivory!r}
    emerald = {emerald!r}
    deep_plum = {deep_plum!r}

    margin = 1.55
    fig_w = max(7.0, (cols + 2.6) * 0.92)
    fig_h = max(5.6, (rows + 2.6) * 0.92)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor=bg_color)
    ax.set_facecolor(bg_color)
    ax.set_aspect("equal")
    ax.axis("off")

    outer_pad = 1.12
    ax.add_patch(FancyBboxPatch(
        (-half_w - outer_pad, -half_h - outer_pad),
        (half_w + outer_pad) * 2.0,
        (half_h + outer_pad) * 2.0,
        boxstyle="round,pad=0.14,rounding_size=0.45",
        facecolor=deep_plum, edgecolor=gold, linewidth=2.6, zorder=0,
    ))
    inner_pad = 0.90
    ax.add_patch(FancyBboxPatch(
        (-half_w - inner_pad, -half_h - inner_pad),
        (half_w + inner_pad) * 2.0,
        (half_h + inner_pad) * 2.0,
        boxstyle="round,pad=0.10,rounding_size=0.36",
        facecolor="none", edgecolor=saffron, linewidth=1.5, linestyle="--", zorder=1,
    ))

    dots = []
    for r in range(rows):
        y = half_h - r * spacing
        row_pts = []
        stagger = 0.25 if (use_diamond and r % 2 == 1) else 0.0
        for c in range(cols):
            x = -half_w + c * spacing + stagger
            row_pts.append((x, y))
        dots.append(row_pts)

    scallop_r = 0.44
    for c in range(cols):
        x_top, y_top = dots[0][c]
        x_bot, y_bot = dots[-1][c]
        thetas = [math.radians(a) for a in range(0, 181, 6)]
        ax.plot([x_top + scallop_r * math.cos(t) for t in thetas], [y_top + scallop_r * math.sin(t) for t in thetas], color=saffron, linewidth=3.4, solid_capstyle="round", zorder=2)
        ax.plot([x_top + scallop_r * math.cos(t) for t in thetas], [y_top + scallop_r * math.sin(t) for t in thetas], color=ivory, linewidth=1.3, solid_capstyle="round", zorder=3)
        ax.plot([x_bot + scallop_r * math.cos(t) for t in thetas], [y_bot - scallop_r * math.sin(t) for t in thetas], color=saffron, linewidth=3.4, solid_capstyle="round", zorder=2)
        ax.plot([x_bot + scallop_r * math.cos(t) for t in thetas], [y_bot - scallop_r * math.sin(t) for t in thetas], color=ivory, linewidth=1.3, solid_capstyle="round", zorder=3)

    for r in range(rows):
        x_l, y_l = dots[r][0]
        x_r, y_r = dots[r][-1]
        thetas = [math.radians(a) for a in range(90, 271, 6)]
        ax.plot([x_l + scallop_r * math.cos(t) for t in thetas], [y_l + scallop_r * math.sin(t) for t in thetas], color=magenta, linewidth=3.4, solid_capstyle="round", zorder=2)
        ax.plot([x_l + scallop_r * math.cos(t) for t in thetas], [y_l + scallop_r * math.sin(t) for t in thetas], color=ivory, linewidth=1.3, solid_capstyle="round", zorder=3)
        ax.plot([x_r - scallop_r * math.cos(t) for t in thetas], [y_r + scallop_r * math.sin(t) for t in thetas], color=magenta, linewidth=3.4, solid_capstyle="round", zorder=2)
        ax.plot([x_r - scallop_r * math.cos(t) for t in thetas], [y_r + scallop_r * math.sin(t) for t in thetas], color=ivory, linewidth=1.3, solid_capstyle="round", zorder=3)

    for sx in (-1, 1):
        for sy in (-1, 1):
            cx, cy = sx * half_w, sy * half_h
            base_ang = math.atan2(sy, sx)
            for offset_deg, plen, pwid, pcol in ((0.0, 0.86, 0.44, vermilion), (-28.0, 0.68, 0.34, gold), (28.0, 0.68, 0.34, gold)):
                pts = _petal_points(cx, cy, plen, pwid, base_ang + math.radians(offset_deg))
                ax.add_patch(Polygon(pts, closed=True, facecolor=pcol, edgecolor=ivory, linewidth=1.1, alpha=0.92, zorder=2))

    palette = [vermilion, magenta, teal, saffron]
    for r in range(rows - 1):
        for c in range(cols - 1):
            x0, y0 = dots[r][c]
            x1, y1 = dots[r + 1][c + 1]
            mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            sym_r = min(r, rows - 2 - r)
            sym_c = min(c, cols - 2 - c)
            fill_c = palette[(sym_r + sym_c) % len(palette)]
            _draw_diamond(ax, mx, my, 0.42, 0.42, fill_c, ivory, lw=1.4, zorder=2, alpha=0.88)
            _draw_diamond(ax, mx, my, 0.24, 0.24, deep_plum, gold, lw=1.1, zorder=3, alpha=0.95)
            ax.add_patch(Circle((mx, my), 0.085, facecolor=gold, edgecolor=ivory, linewidth=0.8, zorder=4))

    for r in range(rows - 1):
        for c in range(cols - 1):
            x_tl, y_tl = dots[r][c]
            x_tr, y_tr = dots[r][c + 1]
            x_bl, y_bl = dots[r + 1][c]
            x_br, y_br = dots[r + 1][c + 1]
            parity = (min(r, rows - 2 - r) + min(c, cols - 2 - c)) % 2
            c_main = ivory if parity == 0 else gold
            _draw_wave_curve(ax, x_tl, y_tl, x_br, y_br, amp=0.16, color=c_main, lw=2.0, zorder=4, waves=2.0)
            _draw_wave_curve(ax, x_tr, y_tr, x_bl, y_bl, amp=-0.16, color=c_main, lw=2.0, zorder=4, waves=2.0)

    for r in range(rows):
        for c in range(cols - 1):
            x1, y1 = dots[r][c]
            x2, y2 = dots[r][c + 1]
            sym_r = min(r, rows - 1 - r)
            arc_c = teal if sym_r % 2 == 0 else magenta
            _draw_wave_curve(ax, x1, y1, x2, y2, amp=0.22, color=arc_c, lw=1.8, zorder=4)
            _draw_wave_curve(ax, x1, y1, x2, y2, amp=-0.22, color=arc_c, lw=1.8, zorder=4)

    for r in range(rows - 1):
        for c in range(cols):
            x1, y1 = dots[r][c]
            x2, y2 = dots[r + 1][c]
            sym_c = min(c, cols - 1 - c)
            arc_c = saffron if sym_c % 2 == 0 else emerald
            _draw_wave_curve(ax, x1, y1, x2, y2, amp=0.22, color=arc_c, lw=1.8, zorder=4)
            _draw_wave_curve(ax, x1, y1, x2, y2, amp=-0.22, color=arc_c, lw=1.8, zorder=4)

    center_r = min(half_w, half_h) * 0.48
    if center_r >= 0.35:
        for i in range(center_petals):
            ang = i * (2.0 * math.pi / center_petals)
            p_col = magenta if i % 2 == 0 else saffron
            pts = _petal_points(0.0, 0.0, center_r * 1.15, center_r * 0.56, ang)
            ax.add_patch(Polygon(pts, closed=True, facecolor=p_col, edgecolor=ivory, linewidth=1.2, alpha=0.92, zorder=6))
        for i in range(center_petals):
            ang = i * (2.0 * math.pi / center_petals) + math.pi / center_petals
            pts = _petal_points(0.0, 0.0, center_r * 0.72, center_r * 0.38, ang)
            ax.add_patch(Polygon(pts, closed=True, facecolor=gold, edgecolor=vermilion, linewidth=1.0, alpha=0.95, zorder=7))
        ax.add_patch(Circle((0.0, 0.0), center_r * 0.28, facecolor=vermilion, edgecolor=ivory, linewidth=1.6, zorder=8))
        ax.add_patch(Circle((0.0, 0.0), center_r * 0.13, facecolor=gold, edgecolor="none", zorder=9))

    for r in range(rows):
        for c in range(cols):
            x, y = dots[r][c]
            sym_r = min(r, rows - 1 - r)
            sym_c = min(c, cols - 1 - c)
            ring_col = gold if (sym_r + sym_c) % 2 == 0 else ivory
            _draw_loop_around_dot(ax, x, y, 0.22, ring_col, lw=1.7, zorder=10)
            ax.add_patch(Circle((x, y), 0.105, facecolor=deep_plum, edgecolor=ring_col, linewidth=1.0, zorder=11))
            ax.add_patch(Circle((x, y), 0.068, facecolor=ivory, edgecolor="none", zorder=12))

    ax.text(
        0.0, -half_h - 0.76,
        f"Traditional Rangoli (Kolam) — {{rows}} × {{cols}} Dot Grid",
        color=gold, fontsize=11, fontweight="bold", ha="center", va="center", zorder=13,
    )

    ax.set_xlim(-half_w - margin, half_w + margin)
    ax.set_ylim(-half_h - margin, half_h + margin)
    plt.tight_layout(pad=0.3)
    plt.show()


if __name__ == "__main__":
    draw_rangoli({rows}, {cols})
'''


def _build_floral_rangoli_script(
    rows: int,
    cols: int,
    palette: Dict[str, str],
    symmetry_folds: Optional[int] = None,
    petal_count: Optional[int] = None,
    variant: int = 0,
) -> str:
    outer_petals = petal_count if petal_count is not None else (symmetry_folds or (12 if variant % 2 == 0 else 16))
    mid_petals = max(6, outer_petals // 2 if outer_petals >= 12 else outer_petals)
    bg = palette["bg"]
    panel = palette["panel"]
    primary = palette["primary"]
    secondary = palette["secondary"]
    accent1 = palette["accent1"]
    accent2 = palette["accent2"]
    accent3 = palette["accent3"]
    accent4 = palette["accent4"]
    line = palette["line"]

    return f'''import math
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Wedge


def _lotus_petal(cx, cy, r_in, r_out, half_angle, base_angle, n=28):
    """Build a smooth layered lotus petal polygon radiating from r_in to r_out."""
    pts = []
    for i in range(n + 1):
        t = i / n
        r = r_in + (r_out - r_in) * (math.sin(t * math.pi / 2.0) ** 0.85)
        w = half_angle * math.sin(t * math.pi) * (1.0 - 0.18 * t)
        a = base_angle - w
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    for i in range(n, -1, -1):
        t = i / n
        r = r_in + (r_out - r_in) * (math.sin(t * math.pi / 2.0) ** 0.85)
        w = half_angle * math.sin(t * math.pi) * (1.0 - 0.18 * t)
        a = base_angle + w
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def _serrated_marigold_ring(ax, radius, width, teeth, color, edge_color, zorder=2):
    """Draw a serrated marigold garland band."""
    pts = []
    total = teeth * 2
    for i in range(total):
        ang = i * (2.0 * math.pi / total)
        r = radius + (width if i % 2 == 0 else -width * 0.45)
        pts.append((r * math.cos(ang), r * math.sin(ang)))
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor=edge_color, linewidth=1.2, zorder=zorder))


def draw_floral_rangoli(petals={outer_petals}, mid_petals={mid_petals}):
    """Render a radial multi-ring floral lotus and marigold rangoli mandala."""
    bg = {bg!r}
    panel = {panel!r}
    primary = {primary!r}
    secondary = {secondary!r}
    accent1 = {accent1!r}
    accent2 = {accent2!r}
    accent3 = {accent3!r}
    accent4 = {accent4!r}
    line = {line!r}

    fig, ax = plt.subplots(figsize=(7.6, 7.6), facecolor=bg)
    ax.set_facecolor(bg)
    ax.set_aspect("equal")
    ax.axis("off")

    # 1. Outer scalloped circular canvas and bead rim
    ax.add_patch(Circle((0, 0), 4.65, facecolor=panel, edgecolor=secondary, linewidth=2.6, zorder=0))
    for i in range(petals * 2):
        ang = i * (2.0 * math.pi / (petals * 2))
        bx, by = 4.42 * math.cos(ang), 4.42 * math.sin(ang)
        ax.add_patch(Circle((bx, by), 0.14, facecolor=primary if i % 2 == 0 else line, edgecolor="none", zorder=1))

    # 2. Serrated marigold outer garland
    _serrated_marigold_ring(ax, 3.85, 0.42, petals * 2, primary, line, zorder=2)
    ax.add_patch(Circle((0, 0), 3.45, facecolor=bg, edgecolor=secondary, linewidth=1.8, zorder=3))

    # 3. Leafy green outer sepals beneath lotus petals
    for i in range(petals):
        ang = i * (2.0 * math.pi / petals) + math.pi / petals
        pts = _lotus_petal(0, 0, 2.05, 3.65, math.pi / petals * 0.62, ang)
        ax.add_patch(Polygon(pts, closed=True, facecolor=accent4, edgecolor=line, linewidth=1.0, alpha=0.9, zorder=3))

    # 4. Outer lotus petal ring
    for i in range(petals):
        ang = i * (2.0 * math.pi / petals)
        p_col = accent1 if i % 2 == 0 else accent2
        pts = _lotus_petal(0, 0, 1.55, 3.35, math.pi / petals * 0.78, ang)
        ax.add_patch(Polygon(pts, closed=True, facecolor=p_col, edgecolor=line, linewidth=1.4, zorder=4))
        tip_x, tip_y = 2.95 * math.cos(ang), 2.95 * math.sin(ang)
        ax.add_patch(Circle((tip_x, tip_y), 0.11, facecolor=secondary, edgecolor=line, linewidth=0.8, zorder=5))

    # 5. Mid contrasting petal ring
    for i in range(mid_petals):
        ang = i * (2.0 * math.pi / mid_petals) + math.pi / mid_petals
        pts = _lotus_petal(0, 0, 0.85, 2.35, math.pi / mid_petals * 0.72, ang)
        ax.add_patch(Polygon(pts, closed=True, facecolor=accent3 if i % 2 == 0 else secondary, edgecolor=line, linewidth=1.3, zorder=6))

    # 6. Inner teardrop petals around glowing floral core
    inner_n = max(6, petals if petals <= 12 else 10)
    for i in range(inner_n):
        ang = i * (2.0 * math.pi / inner_n)
        pts = _lotus_petal(0, 0, 0.40, 1.48, math.pi / inner_n * 0.68, ang)
        ax.add_patch(Polygon(pts, closed=True, facecolor=primary if i % 2 == 0 else accent1, edgecolor=line, linewidth=1.2, zorder=7))

    # 7. Swirling paisley-inspired dots in mid ring
    for i in range(petals):
        ang = i * (2.0 * math.pi / petals) + math.pi / petals
        wx, wy = 3.92 * math.cos(ang), 3.92 * math.sin(ang)
        ax.add_patch(Wedge((wx, wy), 0.22, math.degrees(ang) - 90, math.degrees(ang) + 90, facecolor=accent3, edgecolor=line, linewidth=0.8, zorder=5))

    # 8. Center blossom core
    ax.add_patch(Circle((0, 0), 0.72, facecolor=accent2, edgecolor=line, linewidth=2.0, zorder=8))
    ax.add_patch(Circle((0, 0), 0.42, facecolor=secondary, edgecolor=primary, linewidth=1.6, zorder=9))
    ax.add_patch(Circle((0, 0), 0.16, facecolor=line, edgecolor="none", zorder=10))

    ax.text(0.0, -5.05, f"Floral Rangoli — {{petals}}-Petal Radial Lotus", color=secondary, fontsize=11, fontweight="bold", ha="center", va="center", zorder=11)
    ax.set_xlim(-5.3, 5.3)
    ax.set_ylim(-5.45, 5.2)
    plt.tight_layout(pad=0.25)
    plt.show()


if __name__ == "__main__":
    draw_floral_rangoli({outer_petals}, {mid_petals})
'''


def _build_sikku_kambi_kolam_script(
    rows: int,
    cols: int,
    palette: Dict[str, str],
    layout: Optional[str] = None,
    variant: int = 0,
) -> str:
    n = _clamp_dim(max(rows, cols) if rows == cols else rows, 3, 11)
    use_diamond = layout == "diamond" or (layout is None and variant % 2 == 1)
    bg = palette["bg"]
    panel = palette["panel"]
    line = palette["line"]
    secondary = palette["secondary"]
    accent1 = palette["accent1"]
    accent2 = palette["accent2"]
    accent4 = palette["accent4"]

    return f'''import math
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch


def _loop_arc(ax, cx, cy, r, a1_deg, a2_deg, color, lw=2.8, zorder=4):
    """Draw a smooth rounded kambi/sikku kolam arc weaving around a pulli dot."""
    steps = 36
    thetas = [math.radians(a1_deg + (a2_deg - a1_deg) * (i / steps)) for i in range(steps + 1)]
    xs = [cx + r * math.cos(t) for t in thetas]
    ys = [cy + r * math.sin(t) for t in thetas]
    ax.plot(xs, ys, color=color, linewidth=lw, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)


def _figure_eight(ax, x1, y1, x2, y2, r, color, lw=2.6, zorder=4):
    """Draw an interlaced figure-eight loop wrapping smoothly around two adjacent dots."""
    dx, dy = x2 - x1, y2 - y1
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return
    ang = math.atan2(dy, dx)
    deg = math.degrees(ang)
    # Cross-over S-curve connecting opposite tangents around the two dots
    _loop_arc(ax, x1, y1, r, deg + 65, deg + 295, color, lw=lw, zorder=zorder)
    _loop_arc(ax, x2, y2, r, deg - 115, deg + 115, color, lw=lw, zorder=zorder)
    ca, sa = math.cos(ang), math.sin(ang)
    perp_x, perp_y = -sa, ca
    t1x = x1 + r * math.cos(math.radians(deg + 65))
    t1y = y1 + r * math.sin(math.radians(deg + 65))
    t2x = x2 + r * math.cos(math.radians(deg - 115))
    t2y = y2 + r * math.sin(math.radians(deg - 115))
    t3x = x1 + r * math.cos(math.radians(deg + 295))
    t3y = y1 + r * math.sin(math.radians(deg + 295))
    t4x = x2 + r * math.cos(math.radians(deg + 115))
    t4y = y2 + r * math.sin(math.radians(deg + 115))
    ax.plot([t1x, t2x], [t1y, t2y], color=color, linewidth=lw, solid_capstyle="round", zorder=zorder)
    ax.plot([t3x, t4x], [t3y, t4y], color=color, linewidth=lw, solid_capstyle="round", zorder=zorder)


def draw_sikku_kolam(rows={rows}, cols={cols}, diamond={use_diamond!r}):
    """Render an interlaced Sikku/Kambi Kolam weaving continuous rounded loops around pulli dots."""
    bg = {bg!r}
    panel = {panel!r}
    line = {line!r}
    secondary = {secondary!r}
    accent1 = {accent1!r}
    accent2 = {accent2!r}
    accent4 = {accent4!r}

    spacing = 1.0
    dots = []
    if diamond:
        n = {n}
        mid = n // 2
        for r in range(n):
            count = n - abs(r - mid) * 2
            if count <= 0:
                count = 1
            y = (mid - r) * spacing
            row_start = -(count - 1) * spacing / 2.0
            for c in range(count):
                dots.append((row_start + c * spacing, y))
        span = max(2.2, mid * spacing + 1.15)
        grid_label = f"Diamond Pulli ({n})"
    else:
        half_w = (cols - 1) * spacing / 2.0
        half_h = (rows - 1) * spacing / 2.0
        for r in range(rows):
            y = half_h - r * spacing
            for c in range(cols):
                dots.append((-half_w + c * spacing, y))
        span = max(half_w, half_h) + 1.25
        grid_label = f"{{rows}} × {{cols}} Pulli Grid"

    fig, ax = plt.subplots(figsize=(7.4, 7.4), facecolor=bg)
    ax.set_facecolor(bg)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.add_patch(FancyBboxPatch(
        (-span, -span), span * 2.0, span * 2.0,
        boxstyle="round,pad=0.12,rounding_size=0.55",
        facecolor=panel, edgecolor=secondary, linewidth=2.4, zorder=0,
    ))

    dot_set = set((round(x, 3), round(y, 3)) for x, y in dots)
    # 1. Underlay shadow stroke for depth where loops cross over/under
    for x, y in dots:
        for dx, dy in ((1.0, 0.0), (0.0, 1.0)):
            nx, ny = round(x + dx, 3), round(y + dy, 3)
            if (nx, ny) in dot_set:
                _figure_eight(ax, x, y, nx, ny, 0.34, panel, lw=5.6, zorder=2)

    # 2. Primary interlaced chalk-white kambi loops weaving around neighboring dots
    for x, y in dots:
        for dx, dy in ((1.0, 0.0), (0.0, 1.0)):
            nx, ny = round(x + dx, 3), round(y + dy, 3)
            if (nx, ny) in dot_set:
                stroke_c = line if int(round(x + y)) % 2 == 0 else secondary
                _figure_eight(ax, x, y, nx, ny, 0.34, stroke_c, lw=2.5, zorder=3)

    # 3. Diagonal sikku weaving ribbon connecting diagonal neighbors
    for x, y in dots:
        for dx, dy in ((1.0, 1.0), (1.0, -1.0)):
            nx, ny = round(x + dx, 3), round(y + dy, 3)
            if (nx, ny) in dot_set:
                mx, my = (x + nx) / 2.0, (y + ny) / 2.0
                ang = math.degrees(math.atan2(dy, dx))
                _loop_arc(ax, mx, my, 0.28, ang - 55, ang + 55, accent2, lw=2.0, zorder=4)
                _loop_arc(ax, mx, my, 0.28, ang + 125, ang + 235, accent4, lw=2.0, zorder=4)

    # 4. Corner/boundary teardrop return loops around every exposed dot
    for x, y in dots:
        for dx, dy, base_a in ((1, 0, 0), (-1, 0, 180), (0, 1, 90), (0, -1, 270)):
            if (round(x + dx, 3), round(y + dy, 3)) not in dot_set:
                _loop_arc(ax, x, y, 0.42, base_a - 55, base_a + 55, line, lw=2.6, zorder=5)
                tx = x + 0.50 * math.cos(math.radians(base_a))
                ty = y + 0.50 * math.sin(math.radians(base_a))
                ax.add_patch(Circle((tx, ty), 0.06, facecolor=accent1, edgecolor=line, linewidth=0.7, zorder=6))

    # 5. Crisp pulli dots centered inside every loop cell
    for x, y in dots:
        ax.add_patch(Circle((x, y), 0.13, facecolor=panel, edgecolor=secondary, linewidth=1.2, zorder=7))
        ax.add_patch(Circle((x, y), 0.075, facecolor=line, edgecolor="none", zorder=8))

    ax.text(0.0, -span - 0.36, f"Sikku / Kambi Kolam — {{grid_label}}", color=secondary, fontsize=11, fontweight="bold", ha="center", va="center", zorder=9)
    ax.set_xlim(-span - 0.55, span + 0.55)
    ax.set_ylim(-span - 0.65, span + 0.45)
    plt.tight_layout(pad=0.25)
    plt.show()


if __name__ == "__main__":
    draw_sikku_kolam({rows}, {cols}, diamond={use_diamond!r})
'''


def _build_geometric_symmetrical_script(
    rows: int,
    cols: int,
    palette: Dict[str, str],
    symmetry_folds: Optional[int] = None,
    petal_count: Optional[int] = None,
    variant: int = 0,
) -> str:
    folds = symmetry_folds or (petal_count if petal_count is not None and 4 <= petal_count <= 16 else (8 if variant % 2 == 0 else 6))
    bg = palette["bg"]
    panel = palette["panel"]
    primary = palette["primary"]
    secondary = palette["secondary"]
    accent1 = palette["accent1"]
    accent2 = palette["accent2"]
    accent3 = palette["accent3"]
    accent4 = palette["accent4"]
    line = palette["line"]

    return f'''import math
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon


def _regular_polygon(radius, sides, rotation_deg=0.0):
    """Return vertices of a centered regular polygon."""
    rot = math.radians(rotation_deg)
    return [
        (radius * math.cos(rot + 2.0 * math.pi * i / sides), radius * math.sin(rot + 2.0 * math.pi * i / sides))
        for i in range(sides)
    ]


def _star_polygon(r_outer, r_inner, points, rotation_deg=0.0):
    """Return vertices of a symmetrical sharp star polygon."""
    rot = math.radians(rotation_deg)
    verts = []
    for i in range(points * 2):
        r = r_outer if i % 2 == 0 else r_inner
        ang = rot + math.pi * i / points
        verts.append((r * math.cos(ang), r * math.sin(ang)))
    return verts


def draw_geometric_rangoli(folds={folds}):
    """Render a precision sacred-geometry symmetrical rangoli with nested polygons and star facets."""
    bg = {bg!r}
    panel = {panel!r}
    primary = {primary!r}
    secondary = {secondary!r}
    accent1 = {accent1!r}
    accent2 = {accent2!r}
    accent3 = {accent3!r}
    accent4 = {accent4!r}
    line = {line!r}

    fig, ax = plt.subplots(figsize=(7.6, 7.6), facecolor=bg)
    ax.set_facecolor(bg)
    ax.set_aspect("equal")
    ax.axis("off")

    # 1. Outer enclosing ring and ticks
    ax.add_patch(Circle((0, 0), 4.7, facecolor=panel, edgecolor=primary, linewidth=2.6, zorder=0))
    for i in range(folds * 4):
        ang = 2.0 * math.pi * i / (folds * 4)
        ax.plot([4.35 * math.cos(ang), 4.65 * math.cos(ang)], [4.35 * math.sin(ang), 4.65 * math.sin(ang)], color=secondary, linewidth=1.2, zorder=1)

    # 2. Concentric rotated outer polygons (forming crisp geometric lattice)
    outer_a = _regular_polygon(4.25, folds, 0.0)
    outer_b = _regular_polygon(4.25, folds, 180.0 / folds)
    ax.add_patch(Polygon(outer_a, closed=True, facecolor=accent2, edgecolor=line, linewidth=1.8, alpha=0.88, zorder=2))
    ax.add_patch(Polygon(outer_b, closed=True, facecolor=accent3, edgecolor=line, linewidth=1.8, alpha=0.88, zorder=3))

    # 3. Radial triangular facets radiating from center
    facet_colors = [accent1, primary, secondary, accent4]
    for i in range(folds * 2):
        ang1 = math.pi * i / folds
        ang2 = math.pi * (i + 1) / folds
        tri = [(0.0, 0.0), (3.55 * math.cos(ang1), 3.55 * math.sin(ang1)), (3.55 * math.cos(ang2), 3.55 * math.sin(ang2))]
        ax.add_patch(Polygon(tri, closed=True, facecolor=facet_colors[i % len(facet_colors)], edgecolor=line, linewidth=1.1, alpha=0.92, zorder=4))

    # 4. Nested star polygons with alternating rotation
    ax.add_patch(Polygon(_star_polygon(3.35, 1.85, folds, 0.0), closed=True, facecolor=panel, edgecolor=primary, linewidth=2.0, zorder=5))
    ax.add_patch(Polygon(_star_polygon(2.85, 1.45, folds, 180.0 / folds), closed=True, facecolor=accent1, edgecolor=line, linewidth=1.5, alpha=0.92, zorder=6))
    ax.add_patch(Polygon(_star_polygon(2.05, 1.05, folds, 0.0), closed=True, facecolor=secondary, edgecolor=line, linewidth=1.4, zorder=7))

    # 5. Radial spoke lines and vertex jewels
    for i in range(folds):
        ang = 2.0 * math.pi * i / folds
        ax.plot([0.0, 4.25 * math.cos(ang)], [0.0, 4.25 * math.sin(ang)], color=line, linewidth=0.9, alpha=0.75, zorder=8)
        vx, vy = 4.25 * math.cos(ang), 4.25 * math.sin(ang)
        ax.add_patch(Circle((vx, vy), 0.16, facecolor=primary, edgecolor=line, linewidth=1.0, zorder=9))

    # 6. Center nested polygon & jewel core
    ax.add_patch(Polygon(_regular_polygon(0.95, folds, 0.0), closed=True, facecolor=primary, edgecolor=line, linewidth=1.5, zorder=9))
    ax.add_patch(Circle((0, 0), 0.48, facecolor=accent2, edgecolor=line, linewidth=1.5, zorder=10))
    ax.add_patch(Circle((0, 0), 0.20, facecolor=line, edgecolor="none", zorder=11))

    ax.text(0.0, -5.08, f"Geometric Symmetrical Rangoli — {{folds}}-Fold Star Lattice", color=primary, fontsize=11, fontweight="bold", ha="center", va="center", zorder=12)
    ax.set_xlim(-5.25, 5.25)
    ax.set_ylim(-5.45, 5.25)
    plt.tight_layout(pad=0.25)
    plt.show()


if __name__ == "__main__":
    draw_geometric_rangoli({folds})
'''


def build_rangoli_script(
    rows: int = 5,
    cols: int = 7,
    category: Optional[str] = None,
    variant: int = 0,
    petal_count: Optional[int] = None,
    symmetry_folds: Optional[int] = None,
    layout: Optional[str] = None,
    colors: Optional[List[str]] = None,
    design_spec: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Generate a self-contained, executable Matplotlib Python script that draws a
    symmetrical traditional Indian rangoli/kolam/muggu design matching the
    selected category and explicit prompt constraints.

    Backward-compatible with build_rangoli_script(rows, cols).
    When `design_spec` specifies rich motifs (peacock, butterfly, heart, diwali,
    lotus, spiral, mandala, distinct petal colors, multi-layer, etc.), delegates
    to the composable procedural engine.
    """
    if design_spec and design_spec.get("uses_dynamic_engine"):
        return build_rangoli_script_from_spec(design_spec)

    rows = _clamp_dim(rows)
    cols = _clamp_dim(cols)
    chosen_category = category if category in RANGOLI_CATEGORIES else "dot_based_muggu"
    palette = _resolve_palette(chosen_category, variant, colors)

    if chosen_category == "floral_rangoli":
        return _build_floral_rangoli_script(
            rows=rows, cols=cols, palette=palette,
            symmetry_folds=symmetry_folds, petal_count=petal_count, variant=variant,
        )
    if chosen_category == "sikku_kambi_kolam":
        return _build_sikku_kambi_kolam_script(
            rows=rows, cols=cols, palette=palette, layout=layout, variant=variant,
        )
    if chosen_category == "geometric_symmetrical":
        return _build_geometric_symmetrical_script(
            rows=rows, cols=cols, palette=palette,
            symmetry_folds=symmetry_folds, petal_count=petal_count, variant=variant,
        )
    return _build_dot_based_muggu_script(
        rows=rows, cols=cols, palette=palette,
        layout=layout, petal_count=petal_count, variant=variant,
    )
