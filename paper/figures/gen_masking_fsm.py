"""
Generate the Action Masking Finite-State Machine diagram for the paper.
Output: paper/figures/action_masking_fsm.png
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

fig, ax = plt.subplots(figsize=(12, 7))
ax.set_xlim(0, 12)
ax.set_ylim(0, 7)
ax.axis('off')
fig.patch.set_facecolor('#FAFBFC')

# ── Color palette ──────────────────────────────────────────────────────────────
C_DEV    = '#4C6EF5'   # blue  – Development Phase
C_FAIL   = '#E03131'   # red   – Failing state
C_PASS   = '#2F9E44'   # green – Passing state
C_EDGE   = '#495057'
C_TEXT   = '#212529'
C_ARROW  = '#868E96'
BG       = '#FFFFFF'

BOX_W, BOX_H = 2.9, 1.35

def draw_box(ax, cx, cy, title, lines, color, text_color='white'):
    """Draw a rounded-rectangle state box."""
    x, y = cx - BOX_W / 2, cy - BOX_H / 2
    box = FancyBboxPatch(
        (x, y), BOX_W, BOX_H,
        boxstyle="round,pad=0.08",
        facecolor=color, edgecolor=C_EDGE, linewidth=1.6, zorder=3
    )
    ax.add_patch(box)
    ax.text(cx, cy + 0.28, title,
            ha='center', va='center', fontsize=10, fontweight='bold',
            color=text_color, zorder=4)
    for i, line in enumerate(lines):
        ax.text(cx, cy - 0.08 - i * 0.28, line,
                ha='center', va='center', fontsize=7.5,
                color=text_color, alpha=0.93, zorder=4)

def arrow(ax, x1, y1, x2, y2, label='', color=C_ARROW, lw=1.6, rad=0.0):
    """Draw a curved arrow with an optional label."""
    ax.annotate('',
        xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle='->', color=color, lw=lw,
            connectionstyle=f'arc3,rad={rad}'
        ), zorder=5
    )
    if label:
        mx = (x1 + x2) / 2 + 0.35 * rad * (y2 - y1)
        my = (y1 + y2) / 2 - 0.35 * rad * (x2 - x1)
        ax.text(mx, my, label, ha='center', va='center',
                fontsize=7.5, color=C_EDGE,
                bbox=dict(boxstyle='round,pad=0.15', fc='#F1F3F5', ec='none', alpha=0.9),
                zorder=6)

# ── State boxes ────────────────────────────────────────────────────────────────
# Development Phase  (left)
draw_box(ax, 2.5, 4.2, 'Development Phase',
         ['Allowed: Plan ($a_0$), Retrieve ($a_1$)',
          'Code ($a_2$) if no code yet',
          r'Block: Test/Review without code'],
         C_DEV)

# Failing State  (right)
draw_box(ax, 9.5, 4.2, 'Failing Verification',
         ['Allowed: Diagnose ($a_5$) → Repair ($a_6$)',
          r'Block: re-test without repair ($m_4\!=\!0$)',
          r'Force Terminate if $n_\mathrm{repairs}\!\geq\!3$'],
         C_FAIL)

# Passing State  (bottom-center)
draw_box(ax, 6.0, 1.6, 'Verified Passing',
         ['Allowed: Review ($a_3$) if unreviewed',
          'Terminate ($a_7$) ← only exit',
          r'Block: all synthesis / test actions'],
         C_PASS)

# ── Initial state dot ──────────────────────────────────────────────────────────
ax.plot(2.5, 6.3, 'o', color=C_EDGE, ms=10, zorder=5)
ax.annotate('', xy=(2.5, 4.88), xytext=(2.5, 6.2),
            arrowprops=dict(arrowstyle='->', color=C_EDGE, lw=1.8))
ax.text(2.9, 5.8, 'Start\n(new task)', fontsize=8, color=C_EDGE, va='center')

# ── Dev → Failing  (code synthesized, tests fail) ─────────────────────────────
arrow(ax, 3.86, 4.55, 8.13, 4.55,
      label='Code synthesized\n→ Tests FAIL', color=C_FAIL, lw=1.8, rad=-0.18)

# ── Dev → Passing  (code synthesized, tests pass) ─────────────────────────────
arrow(ax, 3.2, 3.55, 4.65, 2.18,
      label='Tests PASS', color=C_PASS, lw=1.8, rad=0.18)

# ── Failing → Passing  (repair succeeds) ──────────────────────────────────────
arrow(ax, 8.13, 3.55, 7.35, 2.18,
      label='Repair → Tests PASS', color=C_PASS, lw=1.8, rad=-0.15)

# ── Failing → Failing self-loop  (diagnose then repair) ───────────────────────
arrow(ax, 10.05, 5.0, 10.95, 5.4, color=C_FAIL, lw=1.4, rad=-0.8)
arrow(ax, 10.95, 5.4, 10.05, 5.55, color=C_FAIL, lw=1.4, rad=-0.8)
ax.text(11.55, 5.22, 'Diagnose\n→ Repair\n(≤ 3×)', fontsize=7.5,
        color=C_FAIL, ha='center', va='center')

# ── Failing → Terminal (max repairs reached) ──────────────────────────────────
arrow(ax, 9.5, 3.52, 6.32, 0.42,
      label='$n_{\\mathrm{repairs}} \\geq 3$ (max cap)', color=C_FAIL, lw=1.4, rad=-0.28)

# ── Passing → Terminal ─────────────────────────────────────────────────────────
ax.annotate('', xy=(6.0, 0.42), xytext=(6.0, 0.93),
            arrowprops=dict(arrowstyle='->', color=C_PASS, lw=1.8))
# Terminal state (double circle)
circle_o = plt.Circle((6.0, 0.28), 0.28, color=C_PASS, ec=C_EDGE, lw=1.8, zorder=5)
circle_i = plt.Circle((6.0, 0.28), 0.20, color='white', ec=C_PASS, lw=1.4, zorder=6)
ax.add_patch(circle_o)
ax.add_patch(circle_i)
ax.text(6.0, 0.28, '✓', ha='center', va='center', fontsize=9,
        color=C_PASS, fontweight='bold', zorder=7)
ax.text(6.0, -0.18, 'Terminate  ($a_7$)', ha='center', va='center',
        fontsize=8.5, color=C_EDGE)

# ── Masking formula annotation ─────────────────────────────────────────────────
ax.text(6.0, 6.65, 'Action Masking FSM:  $\\mathbf{m}(\\mathbf{s}) \\in \\{0,1\\}^8$',
        ha='center', va='center', fontsize=12, fontweight='bold', color=C_TEXT)
ax.text(6.0, 6.2,
        'Invalid action logits set to $-\\infty$ before softmax → zero probability mass on illegal actions',
        ha='center', va='center', fontsize=8.5, color='#495057', style='italic')

# ── Legend ────────────────────────────────────────────────────────────────────
legend_patches = [
    mpatches.Patch(color=C_DEV,  label='Development Phase  ($s^{(7)}\\!=\\!0,\\;\\neg\\mathrm{tests\\_failed}$)'),
    mpatches.Patch(color=C_FAIL, label='Failing Verification  ($s^{(7)}\\!=\\!0,\\;\\mathrm{tests\\_failed}$)'),
    mpatches.Patch(color=C_PASS, label='Verified Passing  ($s^{(7)}\\!=\\!1$)'),
]
ax.legend(handles=legend_patches, loc='lower left', fontsize=8,
          framealpha=0.95, edgecolor=C_EDGE, bbox_to_anchor=(0.0, 0.0))

plt.tight_layout()
plt.savefig('paper/figures/action_masking_fsm.png', dpi=200, bbox_inches='tight',
            facecolor='#FAFBFC')
print("Saved: paper/figures/action_masking_fsm.png")
