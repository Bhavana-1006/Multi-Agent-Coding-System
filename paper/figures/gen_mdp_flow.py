"""
Generate the MDP System-Flow diagram for the paper (Section 3 header figure).
Output: paper/figures/mdp_system_flow.png
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as pe

fig, ax = plt.subplots(figsize=(14, 5.5))
ax.set_xlim(0, 14)
ax.set_ylim(0, 5.5)
ax.axis('off')
fig.patch.set_facecolor('#FAFBFC')

# ── Palette ────────────────────────────────────────────────────────────────────
C_ENV    = '#4C6EF5'
C_POLICY = '#7950F2'
C_AGENTS = '#E67700'
C_REWARD = '#2F9E44'
C_STATE  = '#1971C2'
C_EDGE   = '#495057'
C_BG     = '#FFFFFF'

def rbox(ax, cx, cy, w, h, color, title, subtitle='', text_color='white'):
    x, y = cx - w/2, cy - h/2
    p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.1',
                       facecolor=color, edgecolor=C_EDGE, linewidth=1.8, zorder=3)
    ax.add_patch(p)
    ax.text(cx, cy + (0.18 if subtitle else 0), title,
            ha='center', va='center', fontsize=9.5, fontweight='bold',
            color=text_color, zorder=4)
    if subtitle:
        ax.text(cx, cy - 0.32, subtitle, ha='center', va='center',
                fontsize=7.5, color=text_color, alpha=0.88, zorder=4)

def harrow(ax, x1, x2, y, label='', color=C_EDGE, lw=1.8, up=True):
    ax.annotate('', xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw))
    if label:
        dy = 0.28 if up else -0.28
        ax.text((x1+x2)/2, y+dy, label, ha='center', va='center',
                fontsize=7.5, color=C_EDGE,
                bbox=dict(boxstyle='round,pad=0.12', fc='#F1F3F5', ec='none', alpha=0.92))

def varrow(ax, x, y1, y2, label='', color=C_EDGE, lw=1.8, right=True):
    ax.annotate('', xy=(x, y2), xytext=(x, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw))
    if label:
        dx = 0.28 if right else -0.28
        ax.text(x+dx, (y1+y2)/2, label, ha='left' if right else 'right',
                va='center', fontsize=7.5, color=C_EDGE,
                bbox=dict(boxstyle='round,pad=0.12', fc='#F1F3F5', ec='none', alpha=0.92))

# ── Title ─────────────────────────────────────────────────────────────────────
ax.text(7.0, 5.25, 'Multi-Agent Coding MDP: Orchestration Flow',
        ha='center', va='center', fontsize=13, fontweight='bold', color='#212529')

# ── Row 1: Environment state → Policy → Action ────────────────────────────────
# Environment / Project State  (left)
rbox(ax, 1.8, 3.2, 3.0, 1.5, C_STATE,
     'Gymnasium Environment',
     '$\\mathbf{s}_t \\in [0,1]^{15}$  (15-dim state)',
     text_color='white')

# Policy Network  (center)
rbox(ax, 5.6, 3.2, 2.6, 1.5, C_POLICY,
     'RL Policy  $\\pi_\\theta$',
     'Maskable PPO · Actor-Critic MLP',
     text_color='white')

# Agent Pool  (right)
rbox(ax, 9.8, 3.2, 3.2, 1.5, C_AGENTS,
     'Agent Pool  ($\\mathcal{A}$)',
     'Plan · Retrieve · Code · Review\nTest · Diagnose · Repair · Terminate',
     text_color='white')

# Arrows row 1
harrow(ax, 3.3, 4.3, 3.2, label='$\\mathbf{s}_t$  (observation)', color=C_STATE)
harrow(ax, 6.9, 8.2, 3.2, label='$a_t$  (selected action)', color=C_POLICY)

# Mask feeds into Policy  (from env to policy, top)
ax.annotate('', xy=(5.6, 3.97), xytext=(3.3, 3.97),
            arrowprops=dict(arrowstyle='->', color='#868E96', lw=1.4,
                            connectionstyle='arc3,rad=-0.3'))
ax.text(4.45, 4.52, '$\\mathbf{m}(\\mathbf{s}_t)$  (action mask)',
        ha='center', fontsize=7.5, color='#868E96',
        bbox=dict(boxstyle='round,pad=0.12', fc='#F8F9FA', ec='none', alpha=0.92))

# ── Row 2: Agent executes → New state + Reward ────────────────────────────────
# Execution  (right, below agent pool)
rbox(ax, 9.8, 1.4, 3.2, 1.1, '#C92A2A',
     'Isolated Sandbox',
     'Subprocess · 5s timeout · 0 FP guarantee',
     text_color='white')

# Reward signal  (center, below policy)
rbox(ax, 5.6, 1.4, 2.6, 1.1, C_REWARD,
     'Reward  $r_t$',
     '$r_{\\text{step}} + r_{\\text{action}} + r_{\\text{cost}} + r_{\\text{terminal}}$',
     text_color='white')

# Updated state  (left, below env)
rbox(ax, 1.8, 1.4, 3.0, 1.1, C_STATE,
     'Next State  $\\mathbf{s}_{t+1}$',
     'Updated project state vector',
     text_color='white')

# Arrows row 2
varrow(ax, 9.8, 2.45, 1.95, color='#C92A2A')
harrow(ax, 8.4, 6.9, 1.4, label='$r_t$  (reward)', color=C_REWARD, up=False)
harrow(ax, 4.3, 3.3, 1.4, label='$\\mathbf{s}_{t+1}$', color=C_STATE, up=False)

# Loop-back arrow: s_{t+1} → Policy (next step)
ax.annotate('', xy=(1.8, 2.45), xytext=(1.8, 1.95),
            arrowprops=dict(arrowstyle='->', color=C_STATE, lw=1.6))
ax.annotate('', xy=(3.3, 3.2), xytext=(1.8, 3.2),
            arrowprops=dict(arrowstyle='->', color=C_STATE, lw=1.4,
                            connectionstyle='arc3,rad=0.0'))

# Terminate exit
ax.text(12.3, 2.95, 'Terminate\n$a_7$  →  episode\nends, collect\nfull return',
        ha='center', va='center', fontsize=7.5, color='#495057',
        bbox=dict(boxstyle='round,pad=0.2', fc='#EBFBEE', ec=C_REWARD, alpha=0.9))
ax.annotate('', xy=(12.0, 2.58), xytext=(11.4, 2.45),
            arrowprops=dict(arrowstyle='->', color=C_REWARD, lw=1.4))

# ── Legend ────────────────────────────────────────────────────────────────────
patches = [
    mpatches.Patch(color=C_STATE,  label='State / Observation'),
    mpatches.Patch(color=C_POLICY, label='RL Policy (Maskable PPO)'),
    mpatches.Patch(color=C_AGENTS, label='Agent Pool  ($\\mathcal{A}$)'),
    mpatches.Patch(color='#C92A2A',label='Isolated Execution Sandbox'),
    mpatches.Patch(color=C_REWARD, label='Cost-Aware Reward Signal'),
]
ax.legend(handles=patches, loc='lower left', fontsize=7.8, framealpha=0.95,
          edgecolor=C_EDGE, ncol=3, bbox_to_anchor=(0.0, -0.02))

plt.tight_layout()
plt.savefig('paper/figures/mdp_system_flow.png', dpi=200, bbox_inches='tight',
            facecolor='#FAFBFC')
print("Saved: paper/figures/mdp_system_flow.png")
