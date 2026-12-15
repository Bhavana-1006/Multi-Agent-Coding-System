"""Composable procedural Python/Matplotlib Rangoli visual generation engine.

Generates self-contained, executable Matplotlib + NumPy scripts dynamically
from a structured Rangoli design specification (shape, primary motif,
secondary motifs, petal count, distinct multicolor flags, symmetry folds,
layers, grid dimensions, colors, and decorations).
"""

import colorsys
import json
from typing import Any, Dict, List, Optional


def _generate_distinct_colors(count: int, seed_colors: Optional[List[str]] = None) -> List[str]:
    """Return `count` maximally distinct vibrant hex colors, honoring any seed colors first."""
    n = max(1, int(count))
    curated_rainbow = [
        "#FF3B5C", "#FF8C1A", "#FFD926", "#39D353",
        "#00B4D8", "#4361EE", "#9B5DE5", "#FF4D94",
        "#06D6A0", "#F72585", "#FFBE0B", "#00F5D4",
        "#FF6B6B", "#72EFDD", "#B5179E", "#FB5607",
    ]
    out: List[str] = []
    if seed_colors:
        for c in seed_colors:
            if c and c not in out:
                out.append(c)
    if len(out) >= n:
        return out[:n]

    if n <= len(curated_rainbow) and not seed_colors:
        # Evenly sample curated vibrant palette for harmonious visual contrast
        indices = [int(round(i * len(curated_rainbow) / n)) % len(curated_rainbow) for i in range(n)]
        used = []
        for idx in indices:
            col = curated_rainbow[idx]
            if col not in used:
                used.append(col)
        for col in curated_rainbow:
            if len(used) >= n:
                break
            if col not in used:
                used.append(col)
        return used[:n]

    # HSV wheel sampling for arbitrary counts or remaining slots
    needed = n - len(out)
    for i in range(needed):
        hue = (i / max(1, needed) + 0.03) % 1.0
        sat = 0.86 if i % 2 == 0 else 0.78
        val = 0.98 if i % 2 == 0 else 0.90
        r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
        hx = f"#{int(r * 255):02X}{int(g * 255):02X}{int(b * 255):02X}"
        if hx not in out:
            out.append(hx)
    while len(out) < n:
        out.append(curated_rainbow[len(out) % len(curated_rainbow)])
    return out[:n]


def build_dynamic_rangoli_script(spec: Dict[str, Any], palette: Dict[str, str]) -> str:
    """
    Build a self-contained Matplotlib + NumPy script that dynamically composes
    the requested Rangoli design from `spec` and `palette`.
    """
    petal_count = int(spec.get("petal_count") or 8)
    distinct_colors = bool(spec.get("distinct_petal_colors", False))
    requested_colors = list(spec.get("colors") or [])
    layers = int(spec.get("layers") or 3)
    symmetry_folds = int(spec.get("symmetry_folds") or petal_count or 8)
    primary_motif = str(spec.get("primary_motif") or "flower")
    shape = str(spec.get("shape") or "circle")
    decorations = list(spec.get("decorations") or [])
    secondary_motifs = list(spec.get("secondary_motifs") or [])
    rows = int(spec.get("rows") or 5)
    cols = int(spec.get("cols") or 7)
    layout = spec.get("layout")
    diya_count = int(spec.get("diya_count") or (8 if "diwali" in primary_motif else 6))
    title = str(spec.get("display_title") or "AI-Generated Rangoli Design")

    if distinct_colors:
        petal_palette = _generate_distinct_colors(petal_count, requested_colors)
    elif requested_colors:
        if len(requested_colors) >= 2:
            petal_palette = requested_colors
        else:
            petal_palette = requested_colors + [
                palette["secondary"], palette["accent1"], palette["accent2"], palette["accent3"]
            ]
    else:
        petal_palette = [
            palette["accent1"], palette["accent2"], palette["primary"],
            palette["secondary"], palette["accent3"], palette["accent4"],
        ]

    # Embed spec & palette safely as JSON literals inside generated Python script
    cfg = {
        "primary_motif": primary_motif,
        "secondary_motifs": secondary_motifs,
        "shape": shape,
        "petal_count": petal_count,
        "distinct_petal_colors": distinct_colors,
        "petal_palette": petal_palette,
        "layers": max(1, min(6, layers)),
        "symmetry_folds": max(3, min(24, symmetry_folds)),
        "decorations": decorations,
        "rows": max(2, min(15, rows)),
        "cols": max(2, min(15, cols)),
        "layout": layout,
        "is_chukkala_muggu": bool(spec.get("is_chukkala_muggu", False)),
        "dot_arrangement": spec.get("dot_arrangement") or ("diamond" if layout == "diamond" else ("square" if rows == cols else "rectangular")),
        "dot_row_counts": list(spec.get("dot_row_counts") or [cols] * rows),
        "dot_spacing": float(spec.get("dot_spacing") or 1.0),
        "muggu_pattern": spec.get("muggu_pattern") or "interlocking_curved",
        "line_style": spec.get("line_style") or "curved",
        "continuous_loop": bool(spec.get("continuous_loop", False)),
        "diya_count": max(2, min(16, diya_count)),
        "title": title,
        "palette": palette,
    }
    cfg_json = json.dumps(cfg, indent=2)

    return f'''import hashlib
import json
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon, Wedge

DESIGN = json.loads({cfg_json!r})


def _petal_points(cx, cy, r_in, r_out, half_angle, base_angle, pointed=False, n=36):
    pts = []
    for i in range(n + 1):
        t = i / n
        if pointed:
            r = r_in + (r_out - r_in) * (t ** 0.92)
            w = half_angle * math.sin(t * math.pi) * (1.0 - 0.36 * (t ** 1.4))
        else:
            r = r_in + (r_out - r_in) * (math.sin(t * math.pi / 2.0) ** 0.85)
            w = half_angle * (math.sin(t * math.pi) ** 0.78) * (1.0 - 0.08 * t)
        a = base_angle - w
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    for i in range(n, -1, -1):
        t = i / n
        if pointed:
            r = r_in + (r_out - r_in) * (t ** 0.92)
            w = half_angle * math.sin(t * math.pi) * (1.0 - 0.36 * (t ** 1.4))
        else:
            r = r_in + (r_out - r_in) * (math.sin(t * math.pi / 2.0) ** 0.85)
            w = half_angle * (math.sin(t * math.pi) ** 0.78) * (1.0 - 0.08 * t)
        a = base_angle + w
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def _heart_points(scale=1.0, cx=0.0, cy=0.0, n=240):
    ts = np.linspace(0.0, 2.0 * np.pi, n)
    xs = 16.0 * np.sin(ts) ** 3
    ys = 13.0 * np.cos(ts) - 5.0 * np.cos(2.0 * ts) - 2.0 * np.cos(3.0 * ts) - np.cos(4.0 * ts)
    return [(cx + float(x) * scale, cy + (float(y) + 1.5) * scale) for x, y in zip(xs, ys)]


def _regular_polygon(radius, sides, rotation_deg=0.0, cx=0.0, cy=0.0):
    rot = math.radians(rotation_deg)
    return [
        (cx + radius * math.cos(rot + 2.0 * math.pi * i / sides),
         cy + radius * math.sin(rot + 2.0 * math.pi * i / sides))
        for i in range(sides)
    ]


def _star_polygon(r_outer, r_inner, points, rotation_deg=0.0, cx=0.0, cy=0.0):
    rot = math.radians(rotation_deg)
    verts = []
    for i in range(points * 2):
        r = r_outer if i % 2 == 0 else r_inner
        ang = rot + math.pi * i / points
        verts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return verts


def _draw_mini_flower(ax, cx, cy, radius, petals, colors, edge_color, zorder=10):
    for i in range(petals):
        ang = i * (2.0 * math.pi / petals)
        pts = _petal_points(cx, cy, radius * 0.12, radius, min(0.32, math.pi / petals * 0.62), ang, pointed=False, n=16)
        ax.add_patch(Polygon(pts, closed=True, facecolor=colors[i % len(colors)], edgecolor=edge_color, linewidth=0.75, zorder=zorder))
    ax.add_patch(Circle((cx, cy), radius * 0.24, facecolor="#FFD166", edgecolor=edge_color, linewidth=0.7, zorder=zorder + 1))


def _draw_diya(ax, cx, cy, scale=0.45, angle_rad=0.0, zorder=12):
    # Soft warm radial glow
    for gr, ga in ((1.35, 0.12), (0.95, 0.20), (0.62, 0.30)):
        ax.add_patch(Circle((cx, cy + 0.15 * scale), gr * scale, facecolor="#FFBE0B", edgecolor="none", alpha=ga, zorder=zorder - 1))
    # Bowl base oriented nicely upright
    bowl = Wedge((cx, cy), 0.72 * scale, 190, 350, facecolor="#B54822", edgecolor="#FFD166", linewidth=1.2, zorder=zorder)
    ax.add_patch(bowl)
    rim = Ellipse((cx, cy - 0.10 * scale), 1.40 * scale, 0.34 * scale, facecolor="#E07A5F", edgecolor="#FFE066", linewidth=1.1, zorder=zorder + 1)
    ax.add_patch(rim)
    oil = Ellipse((cx, cy - 0.10 * scale), 1.05 * scale, 0.20 * scale, facecolor="#3A1C12", edgecolor="none", zorder=zorder + 2)
    ax.add_patch(oil)
    # Teardrop multi-layered flame
    outer_flame = _petal_points(cx, cy - 0.04 * scale, 0.02 * scale, 0.95 * scale, 0.42, math.pi / 2.0, pointed=True, n=18)
    inner_flame = _petal_points(cx, cy + 0.02 * scale, 0.02 * scale, 0.56 * scale, 0.30, math.pi / 2.0, pointed=True, n=14)
    ax.add_patch(Polygon(outer_flame, closed=True, facecolor="#FF7B00", edgecolor="#FFD166", linewidth=0.6, zorder=zorder + 3))
    ax.add_patch(Polygon(inner_flame, closed=True, facecolor="#FFF3B0", edgecolor="none", zorder=zorder + 4))


def _draw_sparkle(ax, cx, cy, r, color, zorder=11):
    pts = _star_polygon(r, r * 0.26, 4, 0.0, cx, cy)
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="none", alpha=0.95, zorder=zorder))


def _draw_serrated_ring(ax, radius, width, teeth, color, edge_color, zorder=2):
    pts = []
    total = teeth * 2
    for i in range(total):
        ang = i * (2.0 * math.pi / total)
        r = radius + (width if i % 2 == 0 else -width * 0.42)
        pts.append((r * math.cos(ang), r * math.sin(ang)))
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor=edge_color, linewidth=1.1, zorder=zorder))


def _draw_scalloped_ring(ax, radius, count, color, line_color, zorder=2):
    step = 2.0 * math.pi / count
    arc_r = radius * math.sin(step / 2.0) * 1.04
    for i in range(count):
        ang = i * step + step / 2.0
        cx = radius * math.cos(ang)
        cy = radius * math.sin(ang)
        deg = math.degrees(ang)
        thetas = np.linspace(math.radians(deg - 90), math.radians(deg + 90), 20)
        xs = cx + arc_r * np.cos(thetas)
        ys = cy + arc_r * np.sin(thetas)
        ax.plot(xs, ys, color=color, linewidth=3.0, solid_capstyle="round", zorder=zorder)
        ax.plot(xs, ys, color=line_color, linewidth=1.0, solid_capstyle="round", zorder=zorder + 1)


def _draw_circular_backdrop(ax, pal, petals, decorations, radius=4.65):
    ax.add_patch(Circle((0, 0), radius, facecolor=pal["panel"], edgecolor=pal["secondary"], linewidth=2.8, zorder=0))
    ax.add_patch(Circle((0, 0), radius - 0.18, facecolor="none", edgecolor=pal["primary"], linewidth=1.2, linestyle="--", zorder=1))
    bead_n = max(24, petals * 3)
    for i in range(bead_n):
        ang = i * (2.0 * math.pi / bead_n)
        bx, by = (radius - 0.24) * math.cos(ang), (radius - 0.24) * math.sin(ang)
        col = pal["primary"] if i % 2 == 0 else pal["line"]
        ax.add_patch(Circle((bx, by), 0.10, facecolor=col, edgecolor="none", zorder=2))
    if "border" in decorations or "scallop" in decorations:
        _draw_scalloped_ring(ax, radius - 0.48, max(12, petals * 2), pal["accent1"], pal["line"], zorder=1)
    if "garland" in decorations or "marigold" in decorations or "diwali" in DESIGN["primary_motif"]:
        _draw_serrated_ring(ax, radius - 0.78, 0.36, max(16, petals * 2), pal["primary"], pal["line"], zorder=2)
        ax.add_patch(Circle((0, 0), radius - 1.12, facecolor=pal["bg"], edgecolor=pal["secondary"], linewidth=1.6, zorder=2))


def _render_floral_or_lotus(ax, pal, petal_count, layers, petal_colors, is_lotus, decorations):
    _draw_circular_backdrop(ax, pal, petal_count, decorations)
    base_r = 3.55 if "garland" in decorations or "marigold" in decorations else 3.85

    # Outer green leaves/sepals
    if is_lotus or "leaves" in decorations or "vines" in decorations or layers >= 3:
        for i in range(petal_count):
            ang = i * (2.0 * math.pi / petal_count) + math.pi / petal_count
            pts = _petal_points(0, 0, base_r * 0.48, base_r * 1.04, math.pi / petal_count * 0.56, ang, pointed=True, n=26)
            ax.add_patch(Polygon(pts, closed=True, facecolor=pal["accent4"], edgecolor=pal["line"], linewidth=0.9, alpha=0.92, zorder=3))

    # Dynamic multi-layer petals
    actual_layers = max(1, min(4, layers))
    for layer_idx in range(actual_layers):
        frac_out = 1.0 - layer_idx * 0.22
        frac_in = max(0.08, frac_out - 0.52)
        r_out = base_r * frac_out
        r_in = base_r * frac_in
        rot_offset = (layer_idx % 2) * (math.pi / petal_count)
        z = 4 + layer_idx * 2
        half_ang = math.pi / petal_count * (0.82 if not is_lotus else 0.74)
        for i in range(petal_count):
            ang = i * (2.0 * math.pi / petal_count) + rot_offset
            if DESIGN["distinct_petal_colors"]:
                pcol = petal_colors[(i + layer_idx) % len(petal_colors)]
            elif layer_idx == 0:
                pcol = petal_colors[i % len(petal_colors)]
            elif layer_idx == 1:
                pcol = pal["secondary"] if i % 2 == 0 else petal_colors[(i + 1) % len(petal_colors)]
            elif layer_idx == 2:
                pcol = pal["accent3"] if i % 2 == 0 else pal["primary"]
            else:
                pcol = pal["line"] if i % 2 == 0 else pal["accent1"]
            pts = _petal_points(0, 0, r_in, r_out, half_ang, ang, pointed=is_lotus, n=28)
            ax.add_patch(Polygon(pts, closed=True, facecolor=pcol, edgecolor=pal["line"], linewidth=1.25, alpha=0.96, zorder=z))
            # Subtle inner vein/highlight
            inner_pts = _petal_points(0, 0, r_in + (r_out - r_in) * 0.14, r_out * 0.86, half_ang * 0.42, ang, pointed=is_lotus, n=18)
            ax.add_patch(Polygon(inner_pts, closed=True, facecolor=pal["line"], edgecolor="none", alpha=0.18, zorder=z + 1))
            # Tip accent dot
            tx, ty = (r_out * 0.84) * math.cos(ang), (r_out * 0.84) * math.sin(ang)
            ax.add_patch(Circle((tx, ty), max(0.05, 0.085 - layer_idx * 0.012), facecolor=pal["primary"], edgecolor=pal["line"], linewidth=0.5, zorder=z + 1))

    # Glowing stamen ring & center core
    core_r = max(0.45, base_r * (0.20 - 0.02 * (actual_layers - 2)))
    ax.add_patch(Circle((0, 0), core_r * 1.18, facecolor=pal["bg"], edgecolor=pal["primary"], linewidth=1.6, zorder=14))
    for i in range(max(10, petal_count * 2)):
        ang = i * (2.0 * math.pi / max(10, petal_count * 2))
        ax.add_patch(Circle((core_r * 0.92 * math.cos(ang), core_r * 0.92 * math.sin(ang)), 0.055, facecolor=pal["secondary"], edgecolor="none", zorder=15))
    ax.add_patch(Circle((0, 0), core_r * 0.72, facecolor=pal["primary"], edgecolor=pal["line"], linewidth=1.4, zorder=15))
    ax.add_patch(Circle((0, 0), core_r * 0.36, facecolor=pal["accent1"], edgecolor=pal["line"], linewidth=1.0, zorder=16))
    ax.add_patch(Circle((0, 0), core_r * 0.16, facecolor=pal["line"], edgecolor="none", zorder=17))


def _render_peacock(ax, pal, petal_count, decorations):
    _draw_circular_backdrop(ax, pal, max(12, petal_count), decorations, radius=4.8)
    # Detailed fanned tail feathers
    n_feathers = max(9, min(17, petal_count if petal_count >= 9 else 13))
    angles = np.linspace(math.radians(16), math.radians(164), n_feathers)
    # Outer feather halo arcs
    for row_idx, (r_len, f_w, base_c, eye_c) in enumerate((
        (4.15, 0.24, "#0D9488", "#2563EB"),
        (3.15, 0.22, "#10B981", "#7C3AED"),
    )):
        for idx, ang in enumerate(angles):
            if row_idx == 1 and idx % 2 == 1:
                continue
            ca, sa = math.cos(ang), math.sin(ang)
            # Shaft
            ax.plot([0.0, r_len * 0.92 * ca], [-1.05, -1.05 + r_len * 0.92 * sa], color="#F4C430", linewidth=1.5, zorder=3 + row_idx * 2)
            # Feather barb plume
            plume = _petal_points(0.0, -1.05, r_len * 0.36, r_len, f_w * 0.78, ang, pointed=False, n=22)
            ax.add_patch(Polygon(plume, closed=True, facecolor=base_c, edgecolor="#A7F3D0", linewidth=0.9, alpha=0.94, zorder=4 + row_idx * 2))
            # Eye-spot (ocellus) near tip
            ex, ey = r_len * 0.80 * ca, -1.05 + r_len * 0.80 * sa
            ax.add_patch(Circle((ex, ey), 0.30 if row_idx == 0 else 0.24, facecolor="#F59E0B", edgecolor="#FEF08A", linewidth=0.9, zorder=5 + row_idx * 2))
            ax.add_patch(Circle((ex, ey), 0.21 if row_idx == 0 else 0.16, facecolor="#06B6D4", edgecolor="#047857", linewidth=0.8, zorder=6 + row_idx * 2))
            ax.add_patch(Circle((ex, ey), 0.12 if row_idx == 0 else 0.09, facecolor=eye_c, edgecolor="none", zorder=7 + row_idx * 2))
            ax.add_patch(Circle((ex + 0.03, ey + 0.03), 0.04, facecolor="#FFFFFF", edgecolor="none", zorder=8 + row_idx * 2))

    # Lower decorative lotus skirt beneath peacock
    for i in range(9):
        ang = math.radians(200 + i * 17.5)
        pts = _petal_points(0.0, -1.25, 0.75, 2.35, 0.16, ang, pointed=True, n=20)
        pcol = pal["accent1"] if i % 2 == 0 else pal["primary"]
        ax.add_patch(Polygon(pts, closed=True, facecolor=pcol, edgecolor=pal["line"], linewidth=1.0, zorder=5))

    # Peacock body (graceful teardrop)
    body = Ellipse((0.0, -1.20), 1.55, 2.05, facecolor="#1D4ED8", edgecolor="#93C5FD", linewidth=1.8, zorder=10)
    ax.add_patch(body)
    belly = Ellipse((0.0, -1.35), 1.05, 1.45, facecolor="#0284C7", edgecolor="none", alpha=0.85, zorder=11)
    ax.add_patch(belly)
    # Wing flourishes
    for sx in (-1, 1):
        wing = _petal_points(sx * 0.42, -1.25, 0.1, 1.25, 0.35, math.radians(250 if sx == -1 else 290), pointed=False, n=18)
        ax.add_patch(Polygon(wing, closed=True, facecolor="#0F766E", edgecolor="#FDE68A", linewidth=1.1, zorder=12))
    # Graceful neck & head
    neck_pts = [
        (-0.28, -0.35), (-0.34, 0.45), (-0.18, 1.05), (0.05, 1.18),
        (0.28, 1.02), (0.30, 0.42), (0.28, -0.35)
    ]
    ax.add_patch(Polygon(neck_pts, closed=True, facecolor="#1E40AF", edgecolor="#93C5FD", linewidth=1.4, zorder=12))
    ax.add_patch(Circle((0.02, 1.05), 0.36, facecolor="#1D4ED8", edgecolor="#FDE68A", linewidth=1.2, zorder=13))
    # Beak
    beak = [(0.34, 1.08), (0.76, 0.96), (0.34, 0.88)]
    ax.add_patch(Polygon(beak, closed=True, facecolor="#F59E0B", edgecolor="#FEF3C7", linewidth=0.9, zorder=14))
    # Eye
    ax.add_patch(Circle((0.12, 1.12), 0.11, facecolor="#FFFFFF", edgecolor="none", zorder=14))
    ax.add_patch(Circle((0.15, 1.12), 0.06, facecolor="#0F172A", edgecolor="none", zorder=15))
    # Crown crest (3 regal plumes)
    for deg in (100, 125, 150):
        rad = math.radians(deg)
        tx, ty = 0.02 + 0.78 * math.cos(rad), 1.32 + 0.78 * math.sin(rad)
        ax.plot([-0.04, tx], [1.32, ty], color="#FDE68A", linewidth=1.5, zorder=13)
        ax.add_patch(Circle((tx, ty), 0.095, facecolor="#06B6D4", edgecolor="#FEF08A", linewidth=0.9, zorder=14))


def _render_butterfly(ax, pal, petal_colors, decorations):
    _draw_circular_backdrop(ax, pal, 12, decorations, radius=4.8)
    wing_cols = petal_colors if len(petal_colors) >= 4 else ["#FF4D94", "#FFD166", "#00B4D8", "#9B5DE5", "#06D6A0", "#FF7F11"]

    def _wing_poly(sx, angles_rad, radii, cy_off=0.0):
        pts = [(sx * 0.16, cy_off)]
        for ang, rad in zip(angles_rad, radii):
            pts.append((sx * rad * math.cos(ang), cy_off + rad * math.sin(ang)))
        pts.append((sx * 0.16, cy_off - 0.15))
        return pts

    fore_t = np.linspace(0.0, 1.0, 72)
    fore_ang = np.radians(72.0 - 78.0 * fore_t)
    fore_r = 3.85 * np.sin(fore_t * math.pi) ** 0.48 * (0.72 + 0.34 * np.cos((fore_t - 0.28) * np.pi * 1.1))
    fore_in_r = fore_r * 0.74

    hind_t = np.linspace(0.0, 1.0, 64)
    hind_ang = np.radians(-6.0 - 78.0 * hind_t)
    hind_r = 2.95 * np.sin(hind_t * math.pi) ** 0.46 * (0.86 + 0.14 * np.sin(hind_t * np.pi * 5.0))
    hind_in_r = hind_r * 0.72

    for sx in (-1, 1):
        # Broad upper forewing
        ax.add_patch(Polygon(_wing_poly(sx, fore_ang, fore_r, 0.22), closed=True, facecolor=wing_cols[0], edgecolor=pal["line"], linewidth=2.2, alpha=0.96, zorder=4))
        ax.add_patch(Polygon(_wing_poly(sx, fore_ang, fore_in_r, 0.22), closed=True, facecolor=wing_cols[1 % len(wing_cols)], edgecolor=pal["line"], linewidth=1.2, alpha=0.92, zorder=5))

        # Colorful wing eyespots and panels on forewing
        ax.add_patch(Ellipse((sx * 2.15, 1.48), 1.42, 0.90, angle=sx * 24, facecolor=wing_cols[2 % len(wing_cols)], edgecolor=pal["line"], linewidth=1.2, zorder=6))
        ax.add_patch(Circle((sx * 2.40, 1.65), 0.30, facecolor=wing_cols[3 % len(wing_cols)], edgecolor="#FFFFFF", linewidth=1.0, zorder=7))
        ax.add_patch(Circle((sx * 2.48, 1.72), 0.12, facecolor="#FFFFFF", edgecolor="none", zorder=8))
        ax.add_patch(Circle((sx * 1.38, 1.02), 0.28, facecolor=wing_cols[4 % len(wing_cols)], edgecolor="#FFFFFF", linewidth=0.9, zorder=7))
        ax.add_patch(Circle((sx * 3.10, 1.98), 0.17, facecolor="#FFF8E7", edgecolor=wing_cols[0], linewidth=0.8, zorder=7))

        # Broad scalloped lower hindwing
        ax.add_patch(Polygon(_wing_poly(sx, hind_ang, hind_r, -0.05), closed=True, facecolor=wing_cols[3 % len(wing_cols)], edgecolor=pal["line"], linewidth=2.1, alpha=0.96, zorder=3))
        ax.add_patch(Polygon(_wing_poly(sx, hind_ang, hind_in_r, -0.05), closed=True, facecolor=wing_cols[4 % len(wing_cols)], edgecolor=pal["line"], linewidth=1.2, alpha=0.92, zorder=4))

        # Jewel spots on hindwing
        for jx, jy, jr, jc in ((1.38, -1.15, 0.34, wing_cols[1 % len(wing_cols)]),
                               (1.92, -1.68, 0.22, "#FFF8E7"),
                               (0.95, -1.88, 0.21, wing_cols[0]),
                               (2.22, -0.82, 0.18, wing_cols[2 % len(wing_cols)])):
            ax.add_patch(Circle((sx * jx, jy), jr, facecolor=jc, edgecolor=pal["line"], linewidth=0.9, zorder=6))

        # Subtle wing veins
        for ang_deg, vlen in ((50, 3.05), (30, 3.25), (12, 2.75), (-18, 2.35), (-42, 2.30), (-64, 2.05)):
            rad = math.radians(ang_deg)
            ax.plot([sx * 0.20, sx * vlen * math.cos(rad)], [0.08, vlen * math.sin(rad)], color=pal["line"], linewidth=0.9, alpha=0.45, zorder=7)

        # Graceful antennae with curled tips
        at = np.linspace(0, 1, 30)
        ax_x = sx * (0.10 + 0.78 * at + 0.20 * np.sin(at * np.pi))
        ax_y = 1.25 + 1.55 * at - 0.18 * (at ** 2)
        ax.plot(ax_x, ax_y, color=pal["primary"], linewidth=2.4, solid_capstyle="round", zorder=11)
        ax.add_patch(Circle((ax_x[-1], ax_y[-1]), 0.13, facecolor=pal["secondary"], edgecolor=pal["line"], linewidth=0.8, zorder=12))

    # Segmented body & head
    for sy_off, rw, rh in ((-1.25, 0.38, 0.72), (-0.50, 0.46, 0.78), (0.35, 0.52, 0.86)):
        ax.add_patch(Ellipse((0.0, sy_off), rw, rh, facecolor="#1E1B4B", edgecolor=pal["primary"], linewidth=1.4, zorder=10))
    ax.add_patch(Circle((0.0, 1.08), 0.31, facecolor="#1E1B4B", edgecolor=pal["primary"], linewidth=1.4, zorder=11))
    ax.add_patch(Circle((-0.10, 1.15), 0.065, facecolor="#FFFFFF", edgecolor="none", zorder=12))
    ax.add_patch(Circle((0.10, 1.15), 0.065, facecolor="#FFFFFF", edgecolor="none", zorder=12))


def _render_heart(ax, pal, petal_count, petal_colors, decorations):
    # Outer ornate heart backdrop
    outer_h = _heart_points(scale=0.255, cy=0.10)
    ax.add_patch(Polygon(outer_h, closed=True, facecolor=pal["panel"], edgecolor=pal["primary"], linewidth=3.0, zorder=1))

    # Decorative beaded & scalloped border along exact heart contour
    border_pts = _heart_points(scale=0.242, cy=0.10, n=72)
    for idx, (bx, by) in enumerate(border_pts):
        col = pal["secondary"] if idx % 2 == 0 else pal["line"]
        ax.add_patch(Circle((bx, by), 0.105 if idx % 2 == 0 else 0.072, facecolor=col, edgecolor="none", zorder=3))

    # Concentric layered inner hearts
    for scale, fcol, ecol, z in (
        (0.218, pal["accent1"], pal["line"], 4),
        (0.180, pal["accent2"], pal["primary"], 5),
        (0.138, pal["primary"], pal["line"], 6),
        (0.095, pal["bg"], pal["secondary"], 7),
    ):
        pts = _heart_points(scale=scale, cy=0.10)
        ax.add_patch(Polygon(pts, closed=True, facecolor=fcol, edgecolor=ecol, linewidth=1.6, zorder=z))

    # Interior floral rosette centered inside the heart
    _draw_mini_flower(ax, 0.0, 0.28, 1.25, max(8, petal_count), petal_colors, pal["line"], zorder=9)
    # Symmetrical mini flower rosettes along both lobes
    for sx in (-1, 1):
        _draw_mini_flower(ax, sx * 1.85, 1.65, 0.62, 8, petal_colors, pal["line"], zorder=8)
        _draw_mini_flower(ax, sx * 2.55, 0.25, 0.48, 6, petal_colors, pal["line"], zorder=8)
        _draw_mini_flower(ax, sx * 1.32, -1.35, 0.48, 6, petal_colors, pal["line"], zorder=8)

    # Bottom tip lotus flourish
    for deg in (-30, 0, 30):
        pts = _petal_points(0.0, -3.55, 0.08, 0.95, 0.20, math.radians(-90 + deg), pointed=True, n=18)
        ax.add_patch(Polygon(pts, closed=True, facecolor=pal["accent4"] if deg != 0 else pal["primary"], edgecolor=pal["line"], linewidth=0.9, zorder=8))


def _render_diwali(ax, pal, petal_count, diya_count, petal_colors, decorations):
    _draw_circular_backdrop(ax, pal, max(12, petal_count), set(decorations) | {{"garland", "border"}}, radius=4.8)
    # Outer lotus layers
    for i in range(petal_count):
        ang = i * (2.0 * math.pi / petal_count)
        pts = _petal_points(0, 0, 1.50, 3.20, math.pi / petal_count * 0.78, ang, pointed=True, n=26)
        ax.add_patch(Polygon(pts, closed=True, facecolor=petal_colors[i % len(petal_colors)], edgecolor=pal["line"], linewidth=1.2, zorder=4))
    for i in range(petal_count):
        ang = i * (2.0 * math.pi / petal_count) + math.pi / petal_count
        pts = _petal_points(0, 0, 0.80, 2.15, math.pi / petal_count * 0.70, ang, pointed=False, n=24)
        ax.add_patch(Polygon(pts, closed=True, facecolor=pal["accent2"] if i % 2 == 0 else pal["secondary"], edgecolor=pal["line"], linewidth=1.1, zorder=6))
    # Glowing center blossom
    ax.add_patch(Circle((0, 0), 0.78, facecolor=pal["primary"], edgecolor=pal["line"], linewidth=1.8, zorder=8))
    ax.add_patch(Circle((0, 0), 0.44, facecolor=pal["accent1"], edgecolor=pal["line"], linewidth=1.2, zorder=9))
    ax.add_patch(Circle((0, 0), 0.18, facecolor="#FFF3B0", edgecolor="none", zorder=10))
    # Symmetrical ring of glowing diyas
    for i in range(diya_count):
        ang = i * (2.0 * math.pi / diya_count) + math.pi / 2.0
        dx, dy = 3.55 * math.cos(ang), 3.55 * math.sin(ang)
        _draw_diya(ax, dx, dy, scale=0.46, zorder=12)
        # Sparkles between diyas
        sang = ang + math.pi / diya_count
        _draw_sparkle(ax, 3.92 * math.cos(sang), 3.92 * math.sin(sang), 0.24, "#FFF3B0", zorder=11)


def _render_geometric(ax, pal, folds, layers, decorations):
    ax.add_patch(Circle((0, 0), 4.75, facecolor=pal["panel"], edgecolor=pal["primary"], linewidth=2.8, zorder=0))
    for i in range(folds * 4):
        ang = 2.0 * math.pi * i / (folds * 4)
        ax.plot([4.35 * math.cos(ang), 4.68 * math.cos(ang)], [4.35 * math.sin(ang), 4.68 * math.sin(ang)], color=pal["secondary"], linewidth=1.2, zorder=1)
    outer_a = _regular_polygon(4.25, folds, 0.0)
    outer_b = _regular_polygon(4.25, folds, 180.0 / folds)
    ax.add_patch(Polygon(outer_a, closed=True, facecolor=pal["accent2"], edgecolor=pal["line"], linewidth=1.8, alpha=0.88, zorder=2))
    ax.add_patch(Polygon(outer_b, closed=True, facecolor=pal["accent3"], edgecolor=pal["line"], linewidth=1.8, alpha=0.88, zorder=3))
    facet_cols = [pal["accent1"], pal["primary"], pal["secondary"], pal["accent4"]]
    for i in range(folds * 2):
        a1 = math.pi * i / folds
        a2 = math.pi * (i + 1) / folds
        tri = [(0.0, 0.0), (3.55 * math.cos(a1), 3.55 * math.sin(a1)), (3.55 * math.cos(a2), 3.55 * math.sin(a2))]
        ax.add_patch(Polygon(tri, closed=True, facecolor=facet_cols[i % len(facet_cols)], edgecolor=pal["line"], linewidth=1.0, alpha=0.92, zorder=4))
    for li in range(max(2, min(4, layers))):
        r_out = 3.35 - li * 0.72
        r_in = r_out * 0.54
        rot = (li % 2) * (180.0 / folds)
        scol = [pal["panel"], pal["accent1"], pal["secondary"], pal["primary"]][li % 4]
        ax.add_patch(Polygon(_star_polygon(r_out, r_in, folds, rot), closed=True, facecolor=scol, edgecolor=pal["line"], linewidth=1.4, zorder=5 + li))
    for i in range(folds):
        ang = 2.0 * math.pi * i / folds
        ax.plot([0.0, 4.25 * math.cos(ang)], [0.0, 4.25 * math.sin(ang)], color=pal["line"], linewidth=0.9, alpha=0.72, zorder=9)
        ax.add_patch(Circle((4.25 * math.cos(ang), 4.25 * math.sin(ang)), 0.16, facecolor=pal["primary"], edgecolor=pal["line"], linewidth=1.0, zorder=10))
    ax.add_patch(Polygon(_regular_polygon(0.88, folds, 0.0), closed=True, facecolor=pal["primary"], edgecolor=pal["line"], linewidth=1.5, zorder=10))
    ax.add_patch(Circle((0, 0), 0.42, facecolor=pal["accent2"], edgecolor=pal["line"], linewidth=1.4, zorder=11))
    ax.add_patch(Circle((0, 0), 0.18, facecolor=pal["line"], edgecolor="none", zorder=12))


def _render_dot_grid_or_kolam(ax, pal, rows, cols, layout, is_sikku):
    spacing = 1.0
    dots = []
    if layout == "diamond":
        n = max(3, min(11, max(rows, cols)))
        mid = n // 2
        for r in range(n):
            cnt = max(1, n - abs(r - mid) * 2)
            y = (mid - r) * spacing
            xs = -(cnt - 1) * spacing / 2.0
            for c in range(cnt):
                dots.append((xs + c * spacing, y))
        span = max(2.8, mid * spacing + 1.35)
    else:
        hw = (cols - 1) * spacing / 2.0
        hh = (rows - 1) * spacing / 2.0
        for r in range(rows):
            y = hh - r * spacing
            for c in range(cols):
                dots.append((-hw + c * spacing, y))
        span = max(hw, hh) + 1.45

    ax.add_patch(FancyBboxPatch(
        (-span, -span), span * 2.0, span * 2.0,
        boxstyle="round,pad=0.14,rounding_size=0.50",
        facecolor=pal["panel"], edgecolor=pal["primary"], linewidth=2.6, zorder=0,
    ))
    ax.add_patch(FancyBboxPatch(
        (-span + 0.24, -span + 0.24), (span - 0.24) * 2.0, (span - 0.24) * 2.0,
        boxstyle="round,pad=0.08,rounding_size=0.40",
        facecolor="none", edgecolor=pal["secondary"], linewidth=1.4, linestyle="--", zorder=1,
    ))

    dot_set = {{(round(x, 3), round(y, 3)) for x, y in dots}}
    # Interlaced figure-eight kambi loops
    def _arc(cx, cy, r, a1, a2, color, lw, z):
        th = np.linspace(math.radians(a1), math.radians(a2), 32)
        ax.plot(cx + r * np.cos(th), cy + r * np.sin(th), color=color, linewidth=lw, solid_capstyle="round", zorder=z)

    def _fig8(x1, y1, x2, y2, r, color, lw, z):
        ang = math.atan2(y2 - y1, x2 - x1)
        deg = math.degrees(ang)
        _arc(x1, y1, r, deg + 65, deg + 295, color, lw, z)
        _arc(x2, y2, r, deg - 115, deg + 115, color, lw, z)
        for o1, o2 in ((65, -115), (295, 115)):
            t1x, t1y = x1 + r * math.cos(math.radians(deg + o1)), y1 + r * math.sin(math.radians(deg + o1))
            t2x, t2y = x2 + r * math.cos(math.radians(deg + o2)), y2 + r * math.sin(math.radians(deg + o2))
            ax.plot([t1x, t2x], [t1y, t2y], color=color, linewidth=lw, solid_capstyle="round", zorder=z)

    # Background diamonds inside cells
    if not is_sikku:
        for x, y in dots:
            if (round(x + 1.0, 3), round(y, 3)) in dot_set and (round(x, 3), round(y - 1.0, 3)) in dot_set and (round(x + 1.0, 3), round(y - 1.0, 3)) in dot_set:
                mx, my = x + 0.5, y - 0.5
                fcol = [pal["accent1"], pal["accent2"], pal["accent3"], pal["secondary"]][int(abs(round(x)) + abs(round(y))) % 4]
                ax.add_patch(Polygon([(mx, my + 0.40), (mx + 0.40, my), (mx, my - 0.40), (mx - 0.40, my)], closed=True, facecolor=fcol, edgecolor=pal["line"], linewidth=1.2, alpha=0.86, zorder=2))
                ax.add_patch(Circle((mx, my), 0.10, facecolor=pal["primary"], edgecolor=pal["line"], linewidth=0.7, zorder=3))

    for x, y in dots:
        for dx, dy in ((1.0, 0.0), (0.0, 1.0)):
            nx, ny = round(x + dx, 3), round(y + dy, 3)
            if (nx, ny) in dot_set:
                _fig8(x, y, nx, ny, 0.32, pal["panel"], 5.2, 4)
                sc = pal["line"] if (int(round(x + y)) % 2 == 0) else pal["secondary"]
                _fig8(x, y, nx, ny, 0.32, sc, 2.3 if is_sikku else 2.0, 5)

    for x, y in dots:
        for dx, dy in ((1.0, 1.0), (1.0, -1.0)):
            nx, ny = round(x + dx, 3), round(y + dy, 3)
            if (nx, ny) in dot_set:
                mx, my = (x + nx) / 2.0, (y + ny) / 2.0
                ang = math.degrees(math.atan2(dy, dx))
                _arc(mx, my, 0.25, ang - 55, ang + 55, pal["accent2"], 1.9, 6)
                _arc(mx, my, 0.25, ang + 125, ang + 235, pal["accent4"], 1.9, 6)

    for x, y in dots:
        for dx, dy, ba in ((1, 0, 0), (-1, 0, 180), (0, 1, 90), (0, -1, 270)):
            if (round(x + dx, 3), round(y + dy, 3)) not in dot_set:
                _arc(x, y, 0.42, ba - 55, ba + 55, pal["line"], 2.3, 7)
                ax.add_patch(Circle((x + 0.50 * math.cos(math.radians(ba)), y + 0.50 * math.sin(math.radians(ba))), 0.06, facecolor=pal["accent1"], edgecolor=pal["line"], linewidth=0.6, zorder=8))

    for x, y in dots:
        ax.add_patch(Circle((x, y), 0.14, facecolor=pal["panel"], edgecolor=pal["primary"], linewidth=1.2, zorder=9))
        ax.add_patch(Circle((x, y), 0.075, facecolor=pal["line"], edgecolor="none", zorder=10))
    return span


def _render_spiral_or_mandala(ax, pal, folds, layers, petal_colors, decorations):
    _draw_circular_backdrop(ax, pal, max(8, folds), decorations, radius=4.75)
    # Logarithmic golden spirals radiating symmetrically
    ts = np.linspace(0.0, 2.2 * np.pi, 180)
    for i in range(folds):
        base_a = i * (2.0 * math.pi / folds)
        rs = 0.25 + 3.65 * (ts / (2.2 * np.pi)) ** 1.15
        xs = rs * np.cos(ts + base_a)
        ys = rs * np.sin(ts + base_a)
        col = petal_colors[i % len(petal_colors)]
        ax.plot(xs, ys, color=col, linewidth=2.6, solid_capstyle="round", alpha=0.92, zorder=4)
        ax.add_patch(Circle((float(xs[-1]), float(ys[-1])), 0.14, facecolor=pal["primary"], edgecolor=pal["line"], linewidth=0.8, zorder=6))
    # Nested mandala floral ring inside
    for i in range(folds):
        ang = i * (2.0 * math.pi / folds)
        pts = _petal_points(0, 0, 0.45, 2.15, math.pi / folds * 0.65, ang, pointed=True, n=22)
        ax.add_patch(Polygon(pts, closed=True, facecolor=petal_colors[(i + 1) % len(petal_colors)], edgecolor=pal["line"], linewidth=1.1, alpha=0.90, zorder=5))
    ax.add_patch(Circle((0, 0), 0.56, facecolor=pal["primary"], edgecolor=pal["line"], linewidth=1.6, zorder=8))
    ax.add_patch(Circle((0, 0), 0.24, facecolor=pal["accent1"], edgecolor="none", zorder=9))


def _render_chukkala_muggu(ax, pal):
    """Unified dynamic traditional Telugu Chukkala Muggu renderer with 7 distinct geometric engines."""
    spacing = float(DESIGN.get("dot_spacing") or 1.0)
    row_counts = list(DESIGN.get("dot_row_counts") or [DESIGN["cols"]] * DESIGN["rows"])
    arrangement = DESIGN.get("dot_arrangement") or "square"
    pattern = DESIGN.get("muggu_pattern") or "interlocking_curved"
    line_style = DESIGN.get("line_style") or "curved"
    continuous_loop = bool(DESIGN.get("continuous_loop", False))

    n_rows = len(row_counts)
    max_cols = max(row_counts)
    # Keep tall consecutive diamonds (e.g. 5-4-3-2-1, 7-6-5-4-3-2-1) symmetrically balanced
    y_spacing = spacing * (max_cols / n_rows) * 1.15 if (arrangement == "diamond" and n_rows > max_cols * 1.25) else spacing
    half_h = (n_rows - 1) * y_spacing / 2.0
    half_w = (max_cols - 1) * spacing / 2.0
    span = max(half_w, half_h) + 1.55

    # Generate exact centered dot coordinates row by row
    dot_rows = []
    all_dots = []
    for r, cnt in enumerate(row_counts):
        y = half_h - r * y_spacing
        row_hw = (cnt - 1) * spacing / 2.0
        rpts = []
        for c in range(cnt):
            x = -row_hw + c * spacing
            pt = (round(x, 4), round(y, 4))
            rpts.append(pt)
            all_dots.append(pt)
        dot_rows.append(rpts)

    dot_set = {{(round(x, 3), round(y, 3)) for x, y in all_dots}}
    path_records = []
    unique_coords = set()

    def _record_path(pts, closed=False):
        if not pts:
            return
        qpts = [(round(float(px), 2), round(float(py), 2)) for px, py in pts]
        unique_coords.update(qpts)
        path_records.append((len(qpts), bool(closed), qpts[0], qpts[len(qpts) // 2], qpts[-1]))

    def _draw_line(p1, p2, color, lw=2.3, z=4, ls="-"):
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", zorder=z)
        _record_path([p1, p2], closed=False)

    def _draw_poly_line(pts, color, lw=2.2, z=4, closed=True):
        if len(pts) < 2:
            return
        seq = list(pts) + ([pts[0]] if closed else [])
        ax.plot([p[0] for p in seq], [p[1] for p in seq], color=color, linewidth=lw, solid_capstyle="round", solid_joinstyle="round", zorder=z)
        _record_path(seq, closed=closed)

    def _draw_qbezier(p0, p1, p2, color, lw=2.2, z=5, steps=28):
        ts = np.linspace(0.0, 1.0, steps)
        xs = (1 - ts) ** 2 * p0[0] + 2 * (1 - ts) * ts * p1[0] + ts ** 2 * p2[0]
        ys = (1 - ts) ** 2 * p0[1] + 2 * (1 - ts) * ts * p1[1] + ts ** 2 * p2[1]
        ax.plot(xs, ys, color=color, linewidth=lw, solid_capstyle="round", zorder=z)
        _record_path(list(zip(xs, ys)), closed=False)

    def _draw_arc(cx, cy, r, a1_deg, a2_deg, color, lw=2.4, z=5, steps=28):
        th = np.linspace(math.radians(a1_deg), math.radians(a2_deg), steps)
        xs = cx + r * np.cos(th)
        ys = cy + r * np.sin(th)
        ax.plot(xs, ys, color=color, linewidth=lw, solid_capstyle="round", zorder=z)
        _record_path(list(zip(xs, ys)), closed=False)

    def _has_dot(x, y):
        return (round(x, 3), round(y, 3)) in dot_set

    # Authentic themed backdrop (traditional terracotta/deep indigo/dark maroon floor)
    bg_map = {{
        "straight_line": ("#1B2432", "#233044", "#FFF8E7", "#FFD166"),
        "diamond_muggu": ("#3B151D", "#4D1C26", "#FFF8E7", "#FFD166"),
        "floral_muggu": ("#142822", "#1D3A31", "#FFF8E7", "#FF9F1C"),
        "star_muggu": ("#1C1436", "#2A1F4F", "#FFF8E7", "#00F5D4"),
        "sikku_continuous": ("#5A1F18", "#6E261E", "#FFF8E7", "#FFD166"),
        "interlocking_curved": ("#182238", "#223152", "#FFF8E7", "#FF9F1C"),
        "sankranti": ("#421822", "#59222E", "#FFF8E7", "#FFD166"),
    }}
    bg_c, panel_c, chalk, accent = bg_map.get(pattern, (pal["bg"], pal["panel"], pal["line"], pal["primary"]))
    fig = ax.get_figure()
    fig.patch.set_facecolor(bg_c)
    ax.set_facecolor(bg_c)

    # Outer traditional floor border frame
    ax.add_patch(FancyBboxPatch(
        (-span, -span), span * 2.0, span * 2.0,
        boxstyle="round,pad=0.14,rounding_size=0.45",
        facecolor=panel_c, edgecolor=accent, linewidth=2.6, zorder=0,
    ))
    ax.add_patch(FancyBboxPatch(
        (-span + 0.22, -span + 0.22), (span - 0.22) * 2.0, (span - 0.22) * 2.0,
        boxstyle="round,pad=0.06,rounding_size=0.35",
        facecolor="none", edgecolor=chalk, linewidth=1.2, linestyle="--" if pattern != "sankranti" else "-", zorder=1,
    ))

    # --- PATTERN 1: Simple Chukkala Muggu with crisp straight connecting lines ---
    if pattern == "straight_line":
        # Outer square/rectangular connecting frame passing through boundary dots
        for r in range(n_rows):
            for c in range(len(dot_rows[r]) - 1):
                _draw_line(dot_rows[r][c], dot_rows[r][c + 1], chalk, lw=2.2, z=4)
        for x, y in all_dots:
            if _has_dot(x, y - spacing):
                _draw_line((x, y), (x, y - spacing), chalk, lw=2.2, z=4)
        # Diagonal diamond lattice connecting dot pairs
        for x, y in all_dots:
            if _has_dot(x + spacing, y - spacing):
                _draw_line((x, y), (x + spacing, y - spacing), accent, lw=2.0, z=5)
            if _has_dot(x - spacing, y - spacing):
                _draw_line((x, y), (x - spacing, y - spacing), pal["accent3"], lw=2.0, z=5)
        # Concentric rotated diamond rings anchored on cardinal edge dots
        rad = min(half_w, half_h)
        while rad >= 0.8:
            dpts = [(0.0, rad), (rad, 0.0), (0.0, -rad), (-rad, 0.0)]
            _draw_poly_line(dpts, pal["accent1"], lw=2.6, z=6, closed=True)
            rad -= spacing
        # Corner triangle accents
        for sx in (-1, 1):
            for sy in (-1, 1):
                cx, cy = sx * half_w, sy * half_h
                tri = [(cx, cy), (cx - sx * spacing, cy), (cx, cy - sy * spacing)]
                _draw_poly_line(tri, chalk, lw=2.0, z=6, closed=True)

    # --- PATTERN 2: Symmetrical Diamond-Shaped Chukkala Muggu ---
    elif pattern == "diamond_muggu":
        # Connect immediate diamond neighbors in crisp chalk white
        for r, rpts in enumerate(dot_rows):
            for c in range(len(rpts) - 1):
                _draw_line(rpts[c], rpts[c + 1], chalk, lw=1.6, z=3)
        for r in range(n_rows - 1):
            for p1 in dot_rows[r]:
                for p2 in dot_rows[r + 1]:
                    dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                    if dist <= spacing * 1.25:
                        _draw_line(p1, p2, chalk, lw=1.8, z=4)
        # Nested diamond perimeter polygons spanning exact diamond rings
        for ring in range(0, (n_rows + 1) // 2):
            top = dot_rows[ring][len(dot_rows[ring]) // 2]
            bot = dot_rows[n_rows - 1 - ring][len(dot_rows[n_rows - 1 - ring]) // 2]
            mid_row = dot_rows[n_rows // 2]
            inset = min(ring, len(mid_row) // 2)
            left = mid_row[inset]
            right = mid_row[len(mid_row) - 1 - inset]
            col = accent if ring % 2 == 0 else pal["accent2"]
            _draw_poly_line([top, right, bot, left], col, lw=2.8 - ring * 0.2, z=5, closed=True)
        # Cardinal decorative diamond wings
        for dx, dy in ((0, half_h), (half_w, 0), (0, -half_h), (-half_w, 0)):
            ang = math.atan2(dy, dx)
            px, py = dx + 0.55 * math.cos(ang), dy + 0.55 * math.sin(ang)
            nx, ny = -math.sin(ang) * 0.36, math.cos(ang) * 0.36
            _draw_poly_line([(px, py), (dx + nx, dy + ny), (dx - 0.15 * math.cos(ang), dy - 0.15 * math.sin(ang)), (dx - nx, dy - ny)], accent, lw=2.1, z=6, closed=True)
        # Soft center lotus diamond
        cr = min(0.85, spacing * 0.85)
        for i in range(8):
            a = i * math.pi / 4.0
            pts = _petal_points(0, 0, 0.12, cr, 0.26, a, pointed=True, n=16)
            ax.add_patch(Polygon(pts, closed=True, facecolor=pal["accent1"] if i % 2 == 0 else accent, edgecolor=chalk, linewidth=1.0, zorder=6))
            _record_path(pts, closed=True)

    # --- PATTERN 3: Floral Chukkala Muggu anchored directly on the dot grid ---
    elif pattern == "floral_muggu":
        # Light reference grid connecting adjacent dots
        for x, y in all_dots:
            for dx, dy in ((spacing, 0.0), (0.0, spacing)):
                if _has_dot(x + dx, y + dy):
                    _draw_line((x, y), (x + dx, y + dy), chalk, lw=1.0, z=2, ls=":")
        # Bezier flower petals radiating from center through outer dot coordinates
        outer_r = max(1.8, min(half_w, half_h))
        for ring_i, (r_frac, n_pet, pcol) in enumerate(((1.02, 8, pal["accent2"]), (0.72, 8, pal["accent1"]), (0.42, 8, accent))):
            rr = outer_r * r_frac
            for i in range(n_pet):
                a = i * (2.0 * math.pi / n_pet) + (math.pi / n_pet if ring_i % 2 == 1 else 0.0)
                tip = (rr * math.cos(a), rr * math.sin(a))
                ctrl_r = rr * 0.65
                w = math.pi / n_pet * 0.92
                c1 = (ctrl_r * math.cos(a - w), ctrl_r * math.sin(a - w))
                c2 = (ctrl_r * math.cos(a + w), ctrl_r * math.sin(a + w))
                _draw_qbezier((0.0, 0.0), c1, tip, pcol, lw=2.8, z=4 + ring_i)
                _draw_qbezier(tip, c2, (0.0, 0.0), chalk, lw=2.1, z=4 + ring_i)
        # Small Bezier leaf loops anchored around boundary dots
        for x, y in all_dots:
            if abs(x) >= half_w - 0.1 or abs(y) >= half_h - 0.1:
                ang = math.atan2(y, x)
                tip = (x + 0.48 * math.cos(ang), y + 0.48 * math.sin(ang))
                c1 = (x + 0.30 * math.cos(ang - 0.7), y + 0.30 * math.sin(ang - 0.7))
                c2 = (x + 0.30 * math.cos(ang + 0.7), y + 0.30 * math.sin(ang + 0.7))
                _draw_qbezier((x, y), c1, tip, pal["accent4"], lw=1.9, z=5)
                _draw_qbezier(tip, c2, (x, y), chalk, lw=1.4, z=5)

    # --- PATTERN 4: Star-Shaped Traditional Muggu on dot grid ---
    elif pattern == "star_muggu":
        # Anchor star vertices to exact grid radius
        r_outer = min(half_w, half_h)
        r_inner = max(0.8, r_outer * 0.45)
        # Two overlapping rotated squares/polygons forming an 8-point yantra star
        for rot, col in ((0.0, accent), (45.0, pal["accent3"])):
            pts = _regular_polygon(r_outer, 4, rot)
            _draw_poly_line(pts, col, lw=2.8, z=4, closed=True)
        # Sharp 8-pointed traditional star passing through inner & outer dot rings
        s_pts = _star_polygon(r_outer * 1.06, r_inner, 8, 22.5)
        _draw_poly_line(s_pts, chalk, lw=2.4, z=5, closed=True)
        # Secondary smaller star inside
        s2_pts = _star_polygon(r_outer * 0.68, r_outer * 0.30, 8, 0.0)
        _draw_poly_line(s2_pts, pal["accent1"], lw=2.2, z=6, closed=True)
        # Radial lines from center dot to outer grid star tips
        for i in range(8):
            a = i * math.pi / 4.0
            _draw_line((0.0, 0.0), (r_outer * 1.02 * math.cos(a), r_outer * 1.02 * math.sin(a)), chalk, lw=1.3, z=3)
        # Connect diagonal neighboring dots to reinforce star geometry
        for x, y in all_dots:
            for dx, dy in ((spacing, spacing), (spacing, -spacing)):
                if _has_dot(x + dx, y + dy):
                    _draw_line((x, y), (x + dx, y + dy), pal["accent2"], lw=1.0, z=2, ls="--")

    # --- PATTERN 5: Continuous-Loop Sikku Kolam (authentic kambi weaving around pulli dots) ---
    elif pattern == "sikku_continuous":
        def _fig8(x1, y1, x2, y2, r, color, lw, z):
            ang = math.atan2(y2 - y1, x2 - x1)
            deg = math.degrees(ang)
            _draw_arc(x1, y1, r, deg + 68, deg + 292, color, lw, z)
            _draw_arc(x2, y2, r, deg - 112, deg + 112, color, lw, z)
            for o1, o2 in ((68, -112), (292, 112)):
                p1 = (x1 + r * math.cos(math.radians(deg + o1)), y1 + r * math.sin(math.radians(deg + o1)))
                p2 = (x2 + r * math.cos(math.radians(deg + o2)), y2 + r * math.sin(math.radians(deg + o2)))
                _draw_line(p1, p2, color, lw, z)

        # Underlay shadow stroke creates authentic over/under weave illusion
        for x, y in all_dots:
            for dx, dy in ((spacing, 0.0), (0.0, spacing)):
                if _has_dot(x + dx, y + dy):
                    _fig8(x, y, x + dx, y + dy, 0.34 * spacing, panel_c, 6.2, 2)
        for x, y in all_dots:
            for dx, dy in ((spacing, 0.0), (0.0, spacing)):
                if _has_dot(x + dx, y + dy):
                    _fig8(x, y, x + dx, y + dy, 0.34 * spacing, chalk, 2.5, 3)
        # Smooth continuous return arcs closing every exposed perimeter dot
        for x, y in all_dots:
            for dx, dy, ba in ((spacing, 0, 0), (-spacing, 0, 180), (0, spacing, 90), (0, -spacing, 270)):
                if not _has_dot(x + dx, y + dy):
                    _draw_arc(x, y, 0.42 * spacing, ba - 58, ba + 58, chalk, 2.6, 5)
                    ax.add_patch(Circle((x + 0.50 * math.cos(math.radians(ba)), y + 0.50 * math.sin(math.radians(ba))), 0.055, facecolor=accent, edgecolor=chalk, linewidth=0.6, zorder=6))

    # --- PATTERN 6: Interlocking Curved-Line Muggu (braided wave ribbons & eye loops) ---
    elif pattern == "interlocking_curved":
        # Horizontal & vertical sinusoidal vesica-piscis eye braids across every dot pair
        for x, y in all_dots:
            if _has_dot(x + spacing, y):
                p1, p2 = (x, y), (x + spacing, y)
                mid = (x + 0.5 * spacing, y)
                _draw_qbezier(p1, (mid[0], mid[1] + 0.40 * spacing), p2, pal["accent3"], lw=2.3, z=4)
                _draw_qbezier(p1, (mid[0], mid[1] - 0.40 * spacing), p2, accent, lw=2.3, z=4)
            if _has_dot(x, y + spacing):
                p1, p2 = (x, y), (x, y + spacing)
                mid = (x, y + 0.5 * spacing)
                _draw_qbezier(p1, (mid[0] + 0.40 * spacing, mid[1]), p2, pal["accent2"], lw=2.3, z=4)
                _draw_qbezier(p1, (mid[0] - 0.40 * spacing, mid[1]), p2, chalk, lw=2.1, z=4)
        # Diagonal connecting petal curves inside every 2x2 dot square
        for x, y in all_dots:
            if _has_dot(x + spacing, y + spacing):
                mx, my = x + 0.5 * spacing, y + 0.5 * spacing
                _draw_qbezier((x, y), (mx - 0.25, my + 0.25), (x + spacing, y + spacing), chalk, lw=1.6, z=5)
                _draw_qbezier((x, y + spacing), (mx + 0.25, my + 0.25), (x + spacing, y), pal["accent1"], lw=1.6, z=5)

    # --- PATTERN 7: Traditional Telugu Sankranti Muggu ---
    else:
        # Outer double-line Sankranti border framing the dot grid
        b_pad = 0.58
        outer_sq = [(-half_w - b_pad, -half_h - b_pad), (half_w + b_pad, -half_h - b_pad), (half_w + b_pad, half_h + b_pad), (-half_w - b_pad, half_h + b_pad)]
        _draw_poly_line(outer_sq, chalk, lw=2.8, z=2, closed=True)
        # Straight grid scaffold + curved cell arcs
        for x, y in all_dots:
            if _has_dot(x + spacing, y):
                _draw_qbezier((x, y), (x + 0.5 * spacing, y + 0.28 * spacing), (x + spacing, y), chalk, lw=1.9, z=3)
                _draw_qbezier((x, y), (x + 0.5 * spacing, y - 0.28 * spacing), (x + spacing, y), accent, lw=1.9, z=3)
            if _has_dot(x, y + spacing):
                _draw_qbezier((x, y), (x + 0.28 * spacing, y + 0.5 * spacing), (x, y + spacing), chalk, lw=1.9, z=3)
                _draw_qbezier((x, y), (x - 0.28 * spacing, y + 0.5 * spacing), (x, y + spacing), pal["accent2"], lw=1.9, z=3)
        # Central festive lotus star anchored to the inner dots
        cr = min(half_w, half_h) * 0.72
        for i in range(8):
            a = i * math.pi / 4.0
            pts = _petal_points(0, 0, cr * 0.16, cr, 0.26, a, pointed=True, n=20)
            ax.add_patch(Polygon(pts, closed=True, facecolor=pal["accent1"] if i % 2 == 0 else accent, edgecolor=chalk, linewidth=1.2, alpha=0.92, zorder=5))
            _record_path(pts, closed=True)
        # Corner floral gopuram flourishes
        for sx in (-1, 1):
            for sy in (-1, 1):
                cx, cy = sx * (half_w + 0.12), sy * (half_h + 0.12)
                base_a = math.atan2(sy, sx)
                for off_deg, plen in ((0.0, 0.92), (-28.0, 0.68), (28.0, 0.68)):
                    pts = _petal_points(cx, cy, 0.08, plen, 0.24, base_a + math.radians(off_deg), pointed=True, n=16)
                    ax.add_patch(Polygon(pts, closed=True, facecolor=accent if off_deg == 0 else pal["accent1"], edgecolor=chalk, linewidth=1.0, zorder=6))
                    _record_path(pts, closed=True)
        # Small gobbemma-inspired turmeric & kumkum center accent
        ax.add_patch(Circle((0, 0), 0.30, facecolor="#FFD166", edgecolor=chalk, linewidth=1.4, zorder=8))
        ax.add_patch(Circle((0, 0), 0.15, facecolor="#E71D36", edgecolor="none", zorder=9))

    # Draw crisp reference pulli dots on top of every Chukkala Muggu
    for x, y in all_dots:
        ax.add_patch(Circle((x, y), 0.125, facecolor=panel_c, edgecolor=accent, linewidth=1.0, zorder=11))
        ax.add_patch(Circle((x, y), 0.072, facecolor=chalk, edgecolor="none", zorder=12))

    # Emit mathematical geometry telemetry for validation & duplicate-detection tests
    topo_payload = json.dumps({{
        "dots": all_dots,
        "paths": [(n, c, p0, pm, pe) for (n, c, p0, pm, pe) in path_records[:120]],
        "path_count": len(path_records),
        "pattern": pattern,
        "arrangement": arrangement,
    }}, sort_keys=True)
    geom_sig = hashlib.sha256(topo_payload.encode("utf-8")).hexdigest()[:16]
    meta = {{
        "dot_count": len(all_dots),
        "dot_row_counts": row_counts,
        "dot_arrangement": arrangement,
        "muggu_pattern": pattern,
        "line_style": line_style,
        "continuous_loop": continuous_loop,
        "path_count": len(path_records),
        "unique_coord_count": len(unique_coords),
        "geometry_signature": geom_sig,
    }}
    print("__MUGGU_META__:" + json.dumps(meta))
    return span


def draw_rangoli():
    pal = DESIGN["palette"]
    motif = DESIGN["primary_motif"]
    decorations = set(DESIGN["decorations"])
    secondary = set(DESIGN["secondary_motifs"])
    petal_count = DESIGN["petal_count"]
    layers = DESIGN["layers"]
    folds = DESIGN["symmetry_folds"]
    petal_colors = DESIGN["petal_palette"]

    fig, ax = plt.subplots(figsize=(8.0, 8.0), facecolor=pal["bg"])
    ax.set_facecolor(pal["bg"])
    ax.set_aspect("equal")
    ax.axis("off")

    lim = 5.35
    if motif == "chukkala_muggu" or DESIGN.get("is_chukkala_muggu"):
        span = _render_chukkala_muggu(ax, pal)
        lim = span + 0.72
    elif motif == "peacock":
        _render_peacock(ax, pal, petal_count, decorations)
    elif motif == "butterfly":
        _render_butterfly(ax, pal, petal_colors, decorations)
    elif motif == "heart" or DESIGN["shape"] == "heart":
        _render_heart(ax, pal, petal_count, petal_colors, decorations)
    elif motif == "diwali":
        _render_diwali(ax, pal, petal_count, DESIGN["diya_count"], petal_colors, decorations)
    elif motif == "geometric":
        _render_geometric(ax, pal, folds, layers, decorations)
    elif motif == "dot_grid_muggu":
        span = _render_dot_grid_or_kolam(ax, pal, DESIGN["rows"], DESIGN["cols"], DESIGN["layout"], is_sikku=False)
        lim = span + 0.72
    elif motif == "sikku_kolam":
        span = _render_dot_grid_or_kolam(ax, pal, DESIGN["rows"], DESIGN["cols"], DESIGN["layout"], is_sikku=True)
        lim = span + 0.72
    elif motif in ("spiral", "mandala", "sun"):
        _render_spiral_or_mandala(ax, pal, folds, layers, petal_colors, decorations)
    elif motif == "lotus":
        _render_floral_or_lotus(ax, pal, petal_count, layers, petal_colors, is_lotus=True, decorations=decorations)
    else:
        _render_floral_or_lotus(ax, pal, petal_count, layers, petal_colors, is_lotus=False, decorations=decorations)

    # Composable additive decorations across motifs
    if ("diyas" in decorations or "lamps" in decorations) and motif != "diwali":
        n_d = min(8, max(4, DESIGN["diya_count"]))
        r_d = lim - 1.10
        for i in range(n_d):
            ang = i * (2.0 * math.pi / n_d) + math.pi / 4.0
            _draw_diya(ax, r_d * math.cos(ang), r_d * math.sin(ang), scale=0.38, zorder=13)

    if ("stars" in decorations or "sparkles" in decorations) and motif != "diwali":
        r_s = lim - 0.85
        for i in range(max(8, folds)):
            ang = i * (2.0 * math.pi / max(8, folds)) + math.pi / max(8, folds)
            _draw_sparkle(ax, r_s * math.cos(ang), r_s * math.sin(ang), 0.20, "#FFF3B0", zorder=12)

    if "flowers" in secondary and motif not in ("flower", "lotus", "diwali"):
        r_f = lim - 1.05
        for i in range(6):
            ang = i * (2.0 * math.pi / 6)
            _draw_mini_flower(ax, r_f * math.cos(ang), r_f * math.sin(ang), 0.42, 6, petal_colors, pal["line"], zorder=12)

    ax.text(0.0, -lim + 0.22, DESIGN["title"], color=pal["primary"], fontsize=11, fontweight="bold", ha="center", va="center", zorder=20)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim - 0.15, lim)
    plt.tight_layout(pad=0.25)
    plt.show()


if __name__ == "__main__":
    draw_rangoli()
'''
