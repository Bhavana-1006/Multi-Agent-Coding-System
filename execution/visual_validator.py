"""Visual validation for generated Rangoli and graphical PNG images."""

import colorsys
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


def _hex_to_rgb(hex_color: str) -> Optional[Tuple[int, int, int]]:
    if not isinstance(hex_color, str):
        return None
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        return None
    try:
        return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))
    except ValueError:
        return None


def _count_distinct_hue_buckets(rgb_arr: np.ndarray, bg_rgb: np.ndarray, buckets: int = 12) -> int:
    """Count distinct saturated hue buckets among non-background pixels."""
    diffs = np.linalg.norm(rgb_arr.astype(np.float32) - bg_rgb.astype(np.float32), axis=-1)
    fg = rgb_arr[diffs > 28.0]
    if fg.size == 0:
        return 0
    # Subsample for speed
    step = max(1, len(fg) // 8000)
    sample = fg[::step].astype(np.float32) / 255.0
    max_c = sample.max(axis=1)
    min_c = sample.min(axis=1)
    sat = np.where(max_c > 0.0, (max_c - min_c) / np.maximum(max_c, 1e-6), 0.0)
    vivid = sample[(sat > 0.25) & (max_c > 0.18)]
    if vivid.size == 0:
        return 0
    seen = set()
    for r, g, b in vivid:
        h, _, _ = colorsys.rgb_to_hsv(float(r), float(g), float(b))
        seen.add(int(h * buckets) % buckets)
    return len(seen)


def _check_requested_colors_present(
    rgb_arr: np.ndarray, requested_colors: List[str], tol: float = 85.0
) -> Tuple[int, int]:
    """Return (matched_count, total_requested) for hex colors roughly visible in image."""
    if not requested_colors:
        return (0, 0)
    # Downsample for fast distance computation
    small = rgb_arr[::4, ::4].reshape(-1, 3).astype(np.float32)
    matched = 0
    total = 0
    for hc in requested_colors:
        rgb = _hex_to_rgb(hc)
        if rgb is None:
            continue
        total += 1
        target = np.array(rgb, dtype=np.float32)
        dists = np.linalg.norm(small - target, axis=1)
        if np.any(dists <= tol):
            matched += 1
    return (matched, total)


def validate_rangoli_image(
    png_path: Optional[str],
    design_spec: Optional[Dict[str, Any]] = None,
    code: Optional[str] = None,
    min_width: int = 300,
    min_height: int = 300,
    min_foreground_ratio: float = 0.03,
    min_variance: float = 35.0,
) -> Dict[str, Any]:
    """
    Validate that a generated Rangoli PNG image exists, has valid dimensions,
    is not blank, contains meaningful visual content, and reasonably satisfies
    explicitly requested design parameters.
    """
    checks: Dict[str, bool] = {}
    issues: List[str] = []
    report: Dict[str, Any] = {
        "valid": False,
        "png_exists": False,
        "png_path": png_path,
        "file_size_bytes": 0,
        "width": 0,
        "height": 0,
        "unique_colors_quantized": 0,
        "foreground_ratio": 0.0,
        "pixel_variance": 0.0,
        "edge_density": 0.0,
        "distinct_hue_buckets": 0,
        "checks": checks,
        "issues": issues,
        "error_type": None,
        "summary": "",
    }

    # 1. File existence check
    if not png_path or not os.path.isfile(png_path):
        checks["file_exists"] = False
        issues.append("Generated PNG image file does not exist.")
        report["error_type"] = "MissingVisualOutput"
        report["summary"] = "Validation failed: PNG file missing."
        return report

    file_size = os.path.getsize(png_path)
    report["png_exists"] = True
    report["file_size_bytes"] = file_size
    checks["file_exists"] = file_size > 0
    if file_size < 1024:
        checks["non_trivial_file_size"] = False
        issues.append(f"PNG file is too small ({file_size} bytes) to contain a valid Rangoli drawing.")
        report["error_type"] = "InvalidImageError"
        report["summary"] = f"Validation failed: PNG file too small ({file_size} bytes)."
        return report
    checks["non_trivial_file_size"] = True

    # 2. Load image and verify dimensions
    try:
        with Image.open(png_path) as img:
            img_rgb = img.convert("RGB")
            width, height = img_rgb.size
            arr = np.asarray(img_rgb)
    except Exception as exc:
        checks["readable_png"] = False
        issues.append(f"Failed to open generated PNG image: {exc}")
        report["error_type"] = "InvalidImageError"
        report["summary"] = f"Validation failed: unreadable PNG ({exc})."
        return report

    checks["readable_png"] = True
    report["width"] = int(width)
    report["height"] = int(height)

    dim_ok = width >= min_width and height >= min_height
    checks["valid_dimensions"] = dim_ok
    if not dim_ok:
        issues.append(
            f"Image dimensions ({width}x{height}) are below minimum {min_width}x{min_height}."
        )

    # 3. Blank / variance / foreground coverage check
    arr_f = arr.astype(np.float32)
    variance = float(np.var(arr_f))
    report["pixel_variance"] = round(variance, 2)

    # Estimate background color as median of border pixels
    top = arr[0, :, :]
    bottom = arr[-1, :, :]
    left = arr[:, 0, :]
    right = arr[:, -1, :]
    border = np.concatenate([top, bottom, left, right], axis=0)
    bg_rgb = np.median(border, axis=0)

    diffs = np.linalg.norm(arr_f - bg_rgb.astype(np.float32), axis=-1)
    fg_ratio = float(np.mean(diffs > 18.0))
    report["foreground_ratio"] = round(fg_ratio, 4)

    # Quantized unique colors (4-bit per channel -> fast & robust against anti-aliasing noise)
    quant = (arr[::2, ::2] // 24).reshape(-1, 3)
    unique_quant = int(len(np.unique(quant, axis=0)))
    report["unique_colors_quantized"] = unique_quant

    # Simple Sobel-like gradient edge density on luminance
    gray = 0.299 * arr_f[:, :, 0] + 0.587 * arr_f[:, :, 1] + 0.114 * arr_f[:, :, 2]
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    edge_density = float(0.5 * (np.mean(gx > 12.0) + np.mean(gy > 12.0)))
    report["edge_density"] = round(edge_density, 4)

    not_blank = variance >= min_variance and fg_ratio >= min_foreground_ratio and unique_quant >= 3
    checks["not_blank"] = not_blank
    if not not_blank:
        issues.append(
            f"Image appears blank or nearly empty (variance={variance:.1f}, "
            f"foreground_ratio={fg_ratio:.3f}, quantized_colors={unique_quant})."
        )

    has_meaningful_content = fg_ratio >= min_foreground_ratio and edge_density >= 0.005 and unique_quant >= 4
    checks["meaningful_content"] = has_meaningful_content
    if not has_meaningful_content and not_blank:
        issues.append(
            f"Image lacks meaningful drawn detail (edge_density={edge_density:.4f}, "
            f"quantized_colors={unique_quant})."
        )

    # 4. Design-constraint checks (soft/reasonable checks)
    hue_buckets = _count_distinct_hue_buckets(arr, bg_rgb)
    report["distinct_hue_buckets"] = hue_buckets

    if design_spec:
        if design_spec.get("distinct_petal_colors"):
            min_hues = 4
            if design_spec.get("petal_count") and int(design_spec["petal_count"]) < 4:
                min_hues = int(design_spec["petal_count"])
            hue_ok = hue_buckets >= min_hues
            checks["distinct_colors_present"] = hue_ok
            if not hue_ok:
                issues.append(
                    f"Prompt requested distinct/different petal colors, but only {hue_buckets} "
                    f"distinct vivid hue buckets were detected (expected >= {min_hues})."
                )

        req_colors = design_spec.get("colors") or []
        if req_colors:
            matched, total = _check_requested_colors_present(arr, req_colors)
            if total > 0:
                color_ok = matched >= max(1, (total + 1) // 2)
                checks["requested_colors_present"] = color_ok
                if not color_ok:
                    issues.append(
                        f"Only {matched}/{total} requested colors were visibly detected in the image."
                    )

        # Verify explicit petal count is reasonably reflected in generated script when code is available
        petal_count = design_spec.get("petal_count")
        if petal_count and code:
            # Look for the integer literal or petal variable in code
            found_num = bool(re.search(rf"\b{int(petal_count)}\b", code))
            checks["petal_count_reflected"] = found_num
            if not found_num:
                issues.append(
                    f"Requested petal count ({petal_count}) was not found in the generated drawing code."
                )

    # Determine overall validity
    critical_ok = all(
        checks.get(k, True)
        for k in ("file_exists", "non_trivial_file_size", "readable_png", "valid_dimensions", "not_blank", "meaningful_content")
    )
    all_ok = critical_ok and all(checks.values())
    report["valid"] = critical_ok and all_ok

    if not critical_ok:
        if not checks.get("not_blank", True) or not checks.get("meaningful_content", True):
            report["error_type"] = "BlankImageError"
        elif not checks.get("valid_dimensions", True):
            report["error_type"] = "InvalidImageDimensions"
        else:
            report["error_type"] = "InvalidImageError"
    elif not all_ok:
        report["error_type"] = "DesignConstraintMismatch"

    if report["valid"]:
        report["summary"] = (
            f"Valid PNG ({width}x{height}, {file_size // 1024} KB, "
            f"{fg_ratio * 100:.1f}% drawn coverage, {unique_quant} color clusters, "
            f"{hue_buckets} hue buckets)."
        )
    else:
        report["summary"] = "Validation failed: " + " | ".join(issues)

    return report
