"""Generate 100 original, diverse Rangoli/Kolam/Muggu reference images (25 per category)
with complete structured blueprints in data/rangoli_dataset/metadata.json.

Every image is programmatically generated at 640x640 PNG with distinct geometry,
symmetry, grid layout, motif combination, and color palette.
"""

import json
import math
import os
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Wedge

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(OUT_DIR, "images")
META_PATH = os.path.join(OUT_DIR, "metadata.json")

PALETTES = [
    ("#1B0B2E", "#2D124D", "#FFD166", "#FF9F1C", "#E71D36", "#FF4D8D", "#2EC4B6", "#FFF8E7"),
    ("#14213D", "#1D3557", "#FCA311", "#FF6B6B", "#4ECDC4", "#FFE66D", "#F72585", "#F8F9FA"),
    ("#2B0F1E", "#4A1530", "#FFD166", "#06D6A0", "#EF476F", "#118AB2", "#FF9F1C", "#FFFDF7"),
    ("#102820", "#1A3E32", "#FFD166", "#FF7F11", "#FF5D8F", "#F4A261", "#A7C957", "#FFF8E7"),
    ("#5A1F18", "#6E261E", "#FFF8E7", "#FFD166", "#E76F51", "#F4A261", "#E9C46A", "#FFFFFF"),
    ("#1E293B", "#0F172A", "#38BDF8", "#FBBF24", "#F472B6", "#34D399", "#A78BFA", "#F8FAFC"),
    ("#220C2B", "#371546", "#00F5D4", "#FEE440", "#F15BB5", "#00BBF9", "#FF6B6B", "#FFFFFF"),
    ("#2F1B12", "#402418", "#FAF3DD", "#FF9F1C", "#E63946", "#2A9D8F", "#FFD166", "#FFFDF7"),
    ("#0D1B2A", "#1B263B", "#E9C46A", "#2A9D8F", "#E76F51", "#9B5DE5", "#4CC9F0", "#F8F9FA"),
    ("#3A0CA3", "#240046", "#FFD60A", "#FF5D8F", "#00BBF9", "#00F5D4", "#FF9F1C", "#FFFFFF"),
]


def _new_canvas(bg: str):
    fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=100, facecolor=bg)
    ax.set_facecolor(bg)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    return fig, ax


def _save_canvas(fig, filename: str):
    path = os.path.join(IMAGES_DIR, filename)
    fig.savefig(path, dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)


def _petal_pts(cx, cy, length, width, angle_rad, shape="lotus", n=28):
    pts = []
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    for i in range(n + 1):
        t = (i / n) * math.pi
        if shape == "pointed":
            lx = length * (math.sin(t) ** 0.75)
            ly = width * math.sin(2.0 * t) * 0.42
        elif shape == "rounded":
            lx = length * math.sin(t)
            ly = width * math.sin(2.0 * t) * 0.68
        elif shape == "tulip":
            lx = length * (math.sin(t) ** 0.9)
            ly = width * math.sin(2.0 * t) * (0.48 + 0.18 * math.sin(3.0 * t))
        else:
            lx = length * math.sin(t)
            ly = width * math.sin(2.0 * t) * 0.55 * (math.sin(t) ** 0.35)
        pts.append((cx + lx * ca - ly * sa, cy + lx * sa + ly * ca))
    return pts


def _wave(ax, x1, y1, x2, y2, amp, color, lw=2.0, waves=1.0, zorder=4):
    dx, dy = x2 - x1, y2 - y1
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return
    nx, ny = -dy / dist, dx / dist
    xs, ys = [], []
    for i in range(37):
        t = i / 36.0
        off = amp * math.sin(t * math.pi * waves)
        xs.append(x1 + dx * t + nx * off)
        ys.append(y1 + dy * t + ny * off)
    ax.plot(xs, ys, color=color, linewidth=lw, solid_capstyle="round", zorder=zorder)


def _regular_poly(r, sides, rot_deg=0.0):
    rot = math.radians(rot_deg)
    return [(r * math.cos(rot + 2 * math.pi * i / sides), r * math.sin(rot + 2 * math.pi * i / sides)) for i in range(sides)]


def _star_poly(r_out, r_in, pts, rot_deg=0.0):
    rot = math.radians(rot_deg)
    out = []
    for i in range(pts * 2):
        r = r_out if i % 2 == 0 else r_in
        a = rot + math.pi * i / pts
        out.append((r * math.cos(a), r * math.sin(a)))
    return out


# ---------------- 1. DOT-BASED MUGGU (25) ----------------
def _render_muggu(idx: int) -> Dict[str, Any]:
    grid_choices = [
        (3, 3), (3, 5), (3, 7), (4, 4), (4, 6), (5, 5), (5, 7), (5, 9),
        (6, 6), (6, 8), (7, 7), (7, 5), (4, 5), (5, 3), (6, 4), (8, 8),
        (7, 9), (4, 8), (5, 6), (6, 7), (3, 4), (7, 3), (8, 6), (5, 8), (9, 7),
    ]
    rows, cols = grid_choices[idx]
    layouts = ["rectangular", "square", "diamond"]
    layout = "square" if rows == cols and idx % 3 == 0 else ("diamond" if idx % 3 == 2 else "rectangular")
    borders = ["scallop", "frame", "diamond_fringe", "beads", "petal_rim"]
    border = borders[idx % len(borders)]
    connectors = ["wave", "diamond_cell", "cross_weave", "double_arc", "star_cell"]
    connector = connectors[(idx // 2) % len(connectors)]
    center_petals = [4, 6, 8, 10, 12][idx % 5]
    pal = PALETTES[idx % len(PALETTES)]
    bg, panel, c1, c2, c3, c4, c5, line = pal

    fig, ax = _new_canvas(bg)
    sp = 1.0
    hw, hh = (cols - 1) * sp / 2.0, (rows - 1) * sp / 2.0
    pad = 1.15
    ax.add_patch(FancyBboxPatch((-hw - pad, -hh - pad), (hw + pad) * 2, (hh + pad) * 2,
                                boxstyle="round,pad=0.1,rounding_size=0.4", facecolor=panel, edgecolor=c1, linewidth=2.4, zorder=0))

    dots = []
    for r in range(rows):
        y = hh - r * sp
        stag = 0.25 if (layout == "diamond" and r % 2 == 1) else 0.0
        dots.append([(-hw + c * sp + stag, y) for c in range(cols)])

    # Border variations
    if border == "scallop":
        thetas = [math.radians(a) for a in range(0, 181, 10)]
        for c in range(cols):
            xt, yt = dots[0][c]
            xb, yb = dots[-1][c]
            ax.plot([xt + 0.42 * math.cos(t) for t in thetas], [yt + 0.42 * math.sin(t) for t in thetas], color=c2, lw=2.6, zorder=2)
            ax.plot([xb + 0.42 * math.cos(t) for t in thetas], [yb - 0.42 * math.sin(t) for t in thetas], color=c2, lw=2.6, zorder=2)
    elif border == "beads":
        for c in range(cols):
            ax.add_patch(Circle((dots[0][c][0], hh + 0.65), 0.14, facecolor=c2, edgecolor=line, lw=0.8, zorder=2))
            ax.add_patch(Circle((dots[-1][c][0], -hh - 0.65), 0.14, facecolor=c2, edgecolor=line, lw=0.8, zorder=2))
    elif border == "diamond_fringe":
        for c in range(cols):
            x, _ = dots[0][c]
            ax.add_patch(Polygon([(x, hh + 0.85), (x + 0.22, hh + 0.55), (x, hh + 0.28), (x - 0.22, hh + 0.55)], closed=True, facecolor=c3, edgecolor=line, lw=0.9, zorder=2))
            ax.add_patch(Polygon([(x, -hh - 0.85), (x + 0.22, -hh - 0.55), (x, -hh - 0.28), (x - 0.22, -hh - 0.55)], closed=True, facecolor=c3, edgecolor=line, lw=0.9, zorder=2))
    elif border == "petal_rim":
        for sx in (-1, 1):
            for sy in (-1, 1):
                pts = _petal_pts(sx * hw, sy * hh, 0.85, 0.42, math.atan2(sy, sx), "pointed")
                ax.add_patch(Polygon(pts, closed=True, facecolor=c3, edgecolor=line, lw=1.0, zorder=2))
    else:
        ax.add_patch(FancyBboxPatch((-hw - 0.72, -hh - 0.72), (hw + 0.72) * 2, (hh + 0.72) * 2,
                                    boxstyle="round,pad=0.05,rounding_size=0.25", facecolor="none", edgecolor=c2, lw=1.8, linestyle="--", zorder=2))

    # Cell & connector variations
    for r in range(rows - 1):
        for c in range(cols - 1):
            x0, y0 = dots[r][c]
            x1, y1 = dots[r + 1][c + 1]
            xt, yt = dots[r][c + 1]
            xb, yb = dots[r + 1][c]
            mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            col = [c3, c4, c5, c2][(min(r, rows - 2 - r) + min(c, cols - 2 - c)) % 4]
            if connector in ("diamond_cell", "star_cell"):
                ax.add_patch(Polygon([(mx, my + 0.40), (mx + 0.40, my), (mx, my - 0.40), (mx - 0.40, my)], closed=True, facecolor=col, edgecolor=line, lw=1.1, alpha=0.88, zorder=3))
            if connector == "star_cell":
                ax.add_patch(Polygon(_star_poly(0.28, 0.12, 4, 45), closed=True, facecolor=c1, edgecolor=line, lw=0.7, zorder=4))
                # Shift star to cell center
                ax.patches[-1].set_xy([(mx + px, my + py) for px, py in _star_poly(0.28, 0.12, 4, 45)])
            if connector in ("wave", "double_arc"):
                _wave(ax, x0, y0, x1, y1, 0.18, line, lw=1.8, waves=2.0, zorder=4)
                _wave(ax, xt, yt, xb, yb, -0.18, c1, lw=1.8, waves=2.0, zorder=4)
            if connector in ("cross_weave", "double_arc"):
                ax.plot([x0, xt], [y0, yt], color=c5, lw=1.6, zorder=4)
                ax.plot([x0, xb], [y0, yb], color=c2, lw=1.6, zorder=4)

    # Center medallion
    cr = min(hw, hh) * 0.46
    if cr >= 0.35:
        for i in range(center_petals):
            a = i * 2 * math.pi / center_petals
            pts = _petal_pts(0, 0, cr * 1.15, cr * 0.52, a, "lotus")
            ax.add_patch(Polygon(pts, closed=True, facecolor=c4 if i % 2 == 0 else c2, edgecolor=line, lw=1.0, zorder=5))
        ax.add_patch(Circle((0, 0), cr * 0.28, facecolor=c3, edgecolor=line, lw=1.3, zorder=6))

    # Pulli dots
    for r in range(rows):
        for c in range(cols):
            x, y = dots[r][c]
            ax.add_patch(Circle((x, y), 0.19, fill=False, edgecolor=c1 if (r + c) % 2 == 0 else line, lw=1.5, zorder=7))
            ax.add_patch(Circle((x, y), 0.08, facecolor=line, edgecolor="none", zorder=8))

    margin = 1.45
    ax.set_xlim(-hw - margin, hw + margin)
    ax.set_ylim(-hh - margin, hh + margin)
    fname = f"muggu_{idx + 1:03d}.png"
    _save_canvas(fig, fname)
    return {
        "id": f"muggu_{idx + 1:03d}",
        "filename": fname,
        "category": "dot_based_muggu",
        "pattern_description": (
            f"Symmetrical {rows}x{cols} {layout} dot-based Muggu featuring {connector.replace('_', ' ')} "
            f"connectors, a {border.replace('_', ' ')} border, and a {center_petals}-petal center medallion."
        ),
        "symmetry_type": "4-fold_rotational" if rows == cols else "bilateral",
        "dot_grid": {"applicable": True, "layout": layout, "dimensions": f"{rows}x{cols}"},
        "motifs": [connector, border, f"{center_petals}_petal_medallion", "pulli_dots"],
        "suggested_renderer": "matplotlib",
        "palette": [bg, c1, c2, c3, line],
        "construction_steps": [
            f"Create a centered {rows}x{cols} {layout} pulli dot grid.",
            f"Draw the outer {border.replace('_', ' ')} border around the grid perimeter.",
            f"Fill interior cells using {connector.replace('_', ' ')} motifs and add a {center_petals}-petal medallion.",
            "Overlay crisp pulli dots with halo rings.",
        ],
        "source_url": "generated_original_script",
        "license": "Original-Project-Generated",
    }


# ---------------- 2. FLORAL RANGOLI (25) ----------------
def _render_floral(idx: int) -> Dict[str, Any]:
    petal_counts = [6, 8, 9, 10, 12, 14, 15, 16, 18, 20, 24]
    petals = petal_counts[idx % len(petal_counts)]
    rings = [2, 3, 4][idx % 3]
    shapes = ["lotus", "pointed", "rounded", "tulip"]
    shape = shapes[(idx // 2) % len(shapes)]
    centers = ["sunburst", "rosette", "jewel_ring", "star_core"]
    center_style = centers[idx % len(centers)]
    pal = PALETTES[(idx + 3) % len(PALETTES)]
    bg, panel, c1, c2, c3, c4, c5, line = pal

    fig, ax = _new_canvas(bg)
    ax.add_patch(Circle((0, 0), 4.65, facecolor=panel, edgecolor=c1, lw=2.4, zorder=0))

    # Optional serrated outer marigold band
    if idx % 2 == 0:
        pts = []
        tot = petals * 2
        for i in range(tot):
            a = i * 2 * math.pi / tot
            r = 4.2 + (0.32 if i % 2 == 0 else -0.18)
            pts.append((r * math.cos(a), r * math.sin(a)))
        ax.add_patch(Polygon(pts, closed=True, facecolor=c2, edgecolor=line, lw=1.0, zorder=1))
    else:
        for i in range(petals * 2):
            a = i * 2 * math.pi / (petals * 2)
            ax.add_patch(Circle((4.25 * math.cos(a), 4.25 * math.sin(a)), 0.16, facecolor=c1 if i % 2 == 0 else line, edgecolor="none", zorder=1))

    # Concentric layered petal rings
    ring_colors = [c3, c4, c5, c1, c2]
    for r_i in range(rings):
        r_len = 3.7 - r_i * (2.2 / rings)
        r_wid = (1.15 - r_i * 0.18) * (12.0 / max(8, petals))
        p_n = petals if r_i % 2 == 0 else max(6, petals // 2 if petals >= 12 else petals)
        offset = (math.pi / p_n) if r_i % 2 == 1 else 0.0
        for i in range(p_n):
            a = offset + i * 2 * math.pi / p_n
            pcol = ring_colors[(r_i + i) % len(ring_colors)]
            pts = _petal_pts(0, 0, r_len, max(0.32, r_wid), a, shape)
            ax.add_patch(Polygon(pts, closed=True, facecolor=pcol, edgecolor=line, lw=1.1, alpha=0.93, zorder=2 + r_i))
            if r_i == 0 and idx % 3 == 0:
                ax.add_patch(Circle((r_len * 0.8 * math.cos(a), r_len * 0.8 * math.sin(a)), 0.10, facecolor=c1, edgecolor=line, lw=0.6, zorder=2 + r_i))

    # Center style
    if center_style == "star_core":
        ax.add_patch(Polygon(_star_poly(1.05, 0.48, max(6, petals // 2)), closed=True, facecolor=c1, edgecolor=line, lw=1.3, zorder=10))
    elif center_style == "sunburst":
        for i in range(16):
            a = i * 2 * math.pi / 16
            ax.plot([0, 1.05 * math.cos(a)], [0, 1.05 * math.sin(a)], color=c1, lw=2.0, zorder=10)
        ax.add_patch(Circle((0, 0), 0.62, facecolor=c3, edgecolor=line, lw=1.4, zorder=11))
    elif center_style == "jewel_ring":
        ax.add_patch(Circle((0, 0), 0.78, facecolor=c5, edgecolor=line, lw=1.6, zorder=10))
        for i in range(8):
            a = i * math.pi / 4
            ax.add_patch(Circle((0.55 * math.cos(a), 0.55 * math.sin(a)), 0.10, facecolor=c1, edgecolor="none", zorder=11))
    else:
        for i in range(8):
            a = i * math.pi / 4
            ax.add_patch(Wedge((0.36 * math.cos(a), 0.36 * math.sin(a)), 0.36, math.degrees(a) - 90, math.degrees(a) + 90, facecolor=c2, edgecolor=line, lw=0.8, zorder=10))
    ax.add_patch(Circle((0, 0), 0.24, facecolor=line, edgecolor=c1, lw=1.2, zorder=12))

    ax.set_xlim(-5.1, 5.1)
    ax.set_ylim(-5.1, 5.1)
    fname = f"floral_{idx + 1:03d}.png"
    _save_canvas(fig, fname)
    return {
        "id": f"floral_{idx + 1:03d}",
        "filename": fname,
        "category": "floral_rangoli",
        "pattern_description": (
            f"Radial floral Rangoli with {rings} concentric rings of {petals} {shape} petals "
            f"and a {center_style.replace('_', ' ')} center medallion."
        ),
        "symmetry_type": f"{petals}-fold_radial",
        "dot_grid": {"applicable": False, "layout": "circular", "dimensions": None},
        "motifs": [f"{shape}_petals", f"{rings}_layer_mandala", center_style],
        "suggested_renderer": "matplotlib",
        "palette": [bg, c1, c2, c3, c4, line],
        "construction_steps": [
            "Draw circular base with serrated marigold or beaded rim.",
            f"Layer {rings} concentric rings using {shape} petals ({petals} outer petals).",
            f"Finish with a {center_style.replace('_', ' ')} core.",
        ],
        "source_url": "generated_original_script",
        "license": "Original-Project-Generated",
    }


# ---------------- 3. SIKKU / KAMBI KOLAM (25) ----------------
def _render_sikku(idx: int) -> Dict[str, Any]:
    grids = [
        ("diamond", 5), ("square", 5), ("diamond", 7), ("square", 4), ("rect", 3),
        ("diamond", 9), ("square", 6), ("square", 3), ("rect", 5), ("diamond", 5),
        ("square", 7), ("diamond", 7), ("rect", 4), ("square", 5), ("diamond", 9),
        ("square", 6), ("diamond", 5), ("rect", 6), ("square", 4), ("diamond", 7),
        ("square", 8), ("diamond", 5), ("rect", 3), ("square", 6), ("diamond", 9),
    ]
    gtype, n = grids[idx]
    loop_styles = ["figure_eight", "halo_braid", "diamond_knot", "double_loop", "cardioid_weave"]
    loop_style = loop_styles[idx % len(loop_styles)]
    corners = ["teardrop", "dot_bud", "double_arc"]
    corner_style = corners[(idx // 2) % len(corners)]
    pal = PALETTES[(idx + 4) % len(PALETTES)]
    bg, panel, line, c1, c2, c3, c4, _ = pal
    if idx % 2 == 0:
        line = "#FFF8E7"

    fig, ax = _new_canvas(bg)
    dots: List[Tuple[float, float]] = []
    if gtype == "diamond":
        mid = n // 2
        for r in range(n):
            cnt = max(1, n - abs(r - mid) * 2)
            y = mid - r
            x0 = -(cnt - 1) / 2.0
            for c in range(cnt):
                dots.append((x0 + c, y))
        span = mid + 1.25
        dims = f"diamond-{n}"
    elif gtype == "rect":
        rows, cols = n, n + 2
        hw, hh = (cols - 1) / 2.0, (rows - 1) / 2.0
        for r in range(rows):
            for c in range(cols):
                dots.append((-hw + c, hh - r))
        span = max(hw, hh) + 1.3
        dims = f"{rows}x{cols}"
    else:
        half = (n - 1) / 2.0
        for r in range(n):
            for c in range(n):
                dots.append((-half + c, half - r))
        span = half + 1.3
        dims = f"{n}x{n}"

    ax.add_patch(FancyBboxPatch((-span, -span), span * 2, span * 2,
                                boxstyle="round,pad=0.12,rounding_size=0.5", facecolor=panel, edgecolor=c1, lw=2.2, zorder=0))

    dot_set = {(round(x, 3), round(y, 3)) for x, y in dots}
    thetas = [math.radians(a) for a in range(0, 361, 10)]

    # Draw weaving loops
    for x, y in dots:
        r_loop = 0.34 if loop_style != "double_loop" else 0.38
        if loop_style in ("halo_braid", "double_loop"):
            ax.plot([x + r_loop * math.cos(t) for t in thetas], [y + r_loop * math.sin(t) for t in thetas], color=line, lw=2.3, zorder=3)
            if loop_style == "double_loop":
                ax.plot([x + 0.25 * math.cos(t) for t in thetas], [y + 0.25 * math.sin(t) for t in thetas], color=c1, lw=1.6, zorder=4)
        for dx, dy in ((1.0, 0.0), (0.0, 1.0)):
            nx, ny = round(x + dx, 3), round(y + dy, 3)
            if (nx, ny) in dot_set:
                if loop_style in ("figure_eight", "cardioid_weave"):
                    _wave(ax, x, y, nx, ny, 0.28, panel, lw=5.0, waves=2.0, zorder=2)
                    _wave(ax, x, y, nx, ny, 0.28, line, lw=2.4, waves=2.0, zorder=3)
                    _wave(ax, x, y, nx, ny, -0.28, c1 if loop_style == "cardioid_weave" else line, lw=2.2, waves=2.0, zorder=3)
                elif loop_style == "diamond_knot":
                    mx, my = (x + nx) / 2.0, (y + ny) / 2.0
                    px, py = -dy * 0.32, dx * 0.32
                    ax.plot([x, mx + px, nx, mx - px, x], [y, my + py, ny, my - py, y], color=line, lw=2.2, zorder=3)
                else:
                    ax.plot([x, nx], [y, ny], color=c2, lw=1.8, zorder=2)

    # Corner/boundary return arcs
    for x, y in dots:
        for dx, dy, ba in ((1, 0, 0), (-1, 0, 180), (0, 1, 90), (0, -1, 270)):
            if (round(x + dx, 3), round(y + dy, 3)) not in dot_set:
                arc_t = [math.radians(ba - 55 + 110 * i / 20) for i in range(21)]
                r_arc = 0.44 if corner_style == "double_arc" else 0.40
                ax.plot([x + r_arc * math.cos(t) for t in arc_t], [y + r_arc * math.sin(t) for t in arc_t], color=line, lw=2.2, zorder=4)
                if corner_style == "dot_bud":
                    ax.add_patch(Circle((x + 0.52 * math.cos(math.radians(ba)), y + 0.52 * math.sin(math.radians(ba))), 0.07, facecolor=c2, edgecolor=line, lw=0.7, zorder=5))

    # Pulli dots
    for x, y in dots:
        ax.add_patch(Circle((x, y), 0.11, facecolor=panel, edgecolor=c1, lw=1.0, zorder=6))
        ax.add_patch(Circle((x, y), 0.06, facecolor=line, edgecolor="none", zorder=7))

    ax.set_xlim(-span - 0.35, span + 0.35)
    ax.set_ylim(-span - 0.35, span + 0.35)
    fname = f"sikku_{idx + 1:03d}.png"
    _save_canvas(fig, fname)
    layout_name = "diamond" if gtype == "diamond" else ("rectangular" if gtype == "rect" else "square")
    return {
        "id": f"sikku_{idx + 1:03d}",
        "filename": fname,
        "category": "sikku_kambi_kolam",
        "pattern_description": (
            f"Interlaced Sikku/Kambi Kolam with {loop_style.replace('_', ' ')} loops and "
            f"{corner_style.replace('_', ' ')} boundary arcs woven around a {dims} {layout_name} pulli lattice."
        ),
        "symmetry_type": "4-fold_rotational",
        "dot_grid": {"applicable": True, "layout": layout_name, "dimensions": dims},
        "motifs": [loop_style, corner_style, "interlaced_kambi", "pulli_dots"],
        "suggested_renderer": "matplotlib",
        "palette": [bg, panel, line, c1, c2],
        "construction_steps": [
            f"Place pulli dots in a {dims} {layout_name} lattice.",
            f"Weave continuous {loop_style.replace('_', ' ')} strokes around adjacent dots with depth underlays.",
            f"Close exposed edges with {corner_style.replace('_', ' ')} return arcs.",
        ],
        "source_url": "generated_original_script",
        "license": "Original-Project-Generated",
    }


# ---------------- 4. GEOMETRIC & SYMMETRICAL (25) ----------------
def _render_geometric(idx: int) -> Dict[str, Any]:
    folds_list = [3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16]
    folds = folds_list[idx % len(folds_list)]
    modes = ["nested_polygons", "interlocking_stars", "radial_facets", "concentric_spokes", "layered_hexagrams"]
    mode = modes[idx % len(modes)]
    frames = ["circle", "polygon", "double_ring", "tick_compass"]
    frame = frames[(idx // 2) % len(frames)]
    depth = [0.42, 0.55, 0.68][idx % 3]
    pal = PALETTES[(idx + 6) % len(PALETTES)]
    bg, panel, c1, c2, c3, c4, c5, line = pal

    fig, ax = _new_canvas(bg)
    ax.add_patch(Circle((0, 0), 4.7, facecolor=panel, edgecolor=c1, lw=2.4, zorder=0))

    if frame == "tick_compass":
        for i in range(folds * 4):
            a = 2 * math.pi * i / (folds * 4)
            ax.plot([4.3 * math.cos(a), 4.65 * math.cos(a)], [4.3 * math.sin(a), 4.65 * math.sin(a)], color=c2, lw=1.2, zorder=1)
    elif frame == "double_ring":
        ax.add_patch(Circle((0, 0), 4.35, facecolor="none", edgecolor=c2, lw=1.8, linestyle="--", zorder=1))
    elif frame == "polygon":
        ax.add_patch(Polygon(_regular_poly(4.55, folds), closed=True, facecolor="none", edgecolor=c2, lw=2.0, zorder=1))

    if mode == "nested_polygons":
        for k in range(5):
            r = 4.2 - k * 0.72
            ax.add_patch(Polygon(_regular_poly(r, folds, k * 180.0 / folds), closed=True,
                                 facecolor=[c3, c4, c5, c1, c2][k % 5], edgecolor=line, lw=1.5, alpha=0.92, zorder=2 + k))
    elif mode == "interlocking_stars":
        for k in range(3):
            ro = 4.1 - k * 0.85
            ax.add_patch(Polygon(_star_poly(ro, ro * depth, folds, k * 180.0 / folds), closed=True,
                                 facecolor=[c3, c1, c2][k], edgecolor=line, lw=1.6, alpha=0.92, zorder=2 + k))
    elif mode == "radial_facets":
        cols = [c3, c1, c2, c4]
        for i in range(folds * 2):
            a1 = math.pi * i / folds
            a2 = math.pi * (i + 1) / folds
            ax.add_patch(Polygon([(0, 0), (4.1 * math.cos(a1), 4.1 * math.sin(a1)), (4.1 * math.cos(a2), 4.1 * math.sin(a2))],
                                 closed=True, facecolor=cols[i % 4], edgecolor=line, lw=1.1, zorder=2))
        ax.add_patch(Polygon(_star_poly(2.6, 2.6 * depth, folds, 0), closed=True, facecolor=panel, edgecolor=c1, lw=1.8, zorder=4))
    elif mode == "concentric_spokes":
        for r, col in ((4.0, c5), (3.1, c4), (2.2, c3), (1.3, c2)):
            ax.add_patch(Circle((0, 0), r, facecolor="none", edgecolor=col, lw=3.2, zorder=2))
        for i in range(folds):
            a = 2 * math.pi * i / folds
            ax.plot([0, 4.1 * math.cos(a)], [0, 4.1 * math.sin(a)], color=line, lw=1.6, zorder=3)
            ax.add_patch(Circle((4.0 * math.cos(a), 4.0 * math.sin(a)), 0.18, facecolor=c1, edgecolor=line, lw=1.0, zorder=4))
        ax.add_patch(Polygon(_star_poly(2.2, 1.0, folds, 0), closed=True, facecolor=c1, edgecolor=line, lw=1.4, zorder=5))
    else:
        ax.add_patch(Polygon(_regular_poly(4.0, folds, 0), closed=True, facecolor=c4, edgecolor=line, lw=1.7, alpha=0.88, zorder=2))
        ax.add_patch(Polygon(_regular_poly(4.0, folds, 180.0 / folds), closed=True, facecolor=c5, edgecolor=line, lw=1.7, alpha=0.88, zorder=3))
        ax.add_patch(Polygon(_star_poly(3.2, 3.2 * depth, folds, 0), closed=True, facecolor=c3, edgecolor=line, lw=1.5, zorder=4))
        ax.add_patch(Polygon(_star_poly(2.0, 2.0 * depth, folds, 180.0 / folds), closed=True, facecolor=c1, edgecolor=line, lw=1.4, zorder=5))

    ax.add_patch(Circle((0, 0), 0.55, facecolor=c3, edgecolor=line, lw=1.4, zorder=9))
    ax.add_patch(Circle((0, 0), 0.22, facecolor=line, edgecolor="none", zorder=10))

    ax.set_xlim(-5.15, 5.15)
    ax.set_ylim(-5.15, 5.15)
    fname = f"geo_{idx + 1:03d}.png"
    _save_canvas(fig, fname)
    return {
        "id": f"geo_{idx + 1:03d}",
        "filename": fname,
        "category": "geometric_symmetrical",
        "pattern_description": (
            f"Precision {folds}-fold geometric symmetrical Rangoli built with {mode.replace('_', ' ')} "
            f"and a {frame.replace('_', ' ')} outer frame."
        ),
        "symmetry_type": f"{folds}-fold_rotational",
        "dot_grid": {"applicable": False, "layout": "circular", "dimensions": None},
        "motifs": [mode, frame, f"{folds}_fold_star"],
        "suggested_renderer": "matplotlib",
        "palette": [bg, c1, c2, c3, c4, line],
        "construction_steps": [
            f"Draw the outer {frame.replace('_', ' ')} enclosing ring.",
            f"Construct {folds}-fold {mode.replace('_', ' ')} geometry centered at the origin.",
            "Accent with crisp outlines and central jewel core.",
        ],
        "source_url": "generated_original_script",
        "license": "Original-Project-Generated",
    }


def main():
    os.makedirs(IMAGES_DIR, exist_ok=True)
    entries: List[Dict[str, Any]] = []
    for i in range(25):
        entries.append(_render_muggu(i))
    for i in range(25):
        entries.append(_render_floral(i))
    for i in range(25):
        entries.append(_render_sikku(i))
    for i in range(25):
        entries.append(_render_geometric(i))

    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)
    print(f"Generated {len(entries)} original Rangoli images in {IMAGES_DIR}")
    print(f"Saved metadata to {META_PATH}")


if __name__ == "__main__":
    main()
