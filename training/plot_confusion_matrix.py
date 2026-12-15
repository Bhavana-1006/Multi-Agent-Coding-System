import os
import json
import matplotlib.pyplot as plt
import numpy as np

def generate_metrics_plots():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    metrics_path = os.path.join(root, "logs", "performance_metrics.json")
    logs_dir = os.path.join(root, "logs")
    paper_figs_dir = os.path.join(root, "paper", "figures")
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(paper_figs_dir, exist_ok=True)

    if not os.path.exists(metrics_path):
        print(f"Metrics file not found at {metrics_path}")
        return

    with open(metrics_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    dataset_stats = data.get("dataset_metrics", {}).get("full_stats", {})
    buggy_count = dataset_stats.get("buggy_solutions_count", 0)

    sim = data.get("simulated_rl_metrics", {})
    live = data.get("live_metrics", {})
    diff_data = sim.get("difficulty_breakdown", {})
    cat_data = sim.get("category_breakdown", {})

    total_probs = sim.get("total_evaluated", 0)
    passed_count = sim.get("passed_count", 0)
    failed_count = total_probs - passed_count
    sim_accuracy = sim.get("accuracy_pct", 0.0)
    mean_steps_sim = sim.get("mean_steps", 0.0)

    live_base = live.get("baseline", {})
    live_rl = live.get("rl_orchestrator", {})
    live_comp = live.get("comparison", {})
    live_n = len(live_rl.get("records", []))
    live_assert_passed = live_rl.get("assertions_passed", 0)
    live_assert_total = live_rl.get("assertions_total", 0)
    live_assert_rate = live_rl.get("assertion_pass_rate_pct", 0.0)
    live_task_acc = live_rl.get("accuracy_pct", 0.0)

    # -------------------------------------------------------------
    # 1. STANDALONE SIMULATED VERIFICATION OUTCOME MATRIX (N = total_probs)
    # -------------------------------------------------------------
    cm_fig, ax = plt.subplots(figsize=(8.4, 7), facecolor="#FAFBFC")
    ax.set_facecolor("#FAFBFC")

    # No hardcoded TN=93 or empirical FP claim: only the N=229 simulated outcomes
    # are plotted quantitatively; defect-seeded TN/FP live evaluation is N/A.
    norm_matrix = np.array([
        [passed_count / max(1, total_probs), failed_count / max(1, total_probs)],
        [0.0, 0.0]
    ])

    cmap = plt.cm.Purples
    cax = ax.imshow(norm_matrix, interpolation="nearest", cmap=cmap, vmin=0, vmax=1.0)

    ax.set_title(
        f"Simulated MDP Verification Matrix (N = {total_probs})\n"
        f"(Excludes Unrun Live Defect-Seeded Evaluation)",
        fontsize=13, fontweight="bold", pad=15, color="#1D1D2C"
    )
    x_classes = ["Passed / Verified", "Failed / Unsolved"]
    y_classes = [f"Simulated MDP\n(N = {total_probs})", f"Defect-Seeded\n({buggy_count} Tasks)"]
    ax.set_xticks(np.arange(len(x_classes)))
    ax.set_xticklabels(x_classes, fontsize=11, fontweight="bold", color="#2D3748")
    ax.set_yticks(np.arange(len(y_classes)))
    ax.set_yticklabels(y_classes, fontsize=11, fontweight="bold", color="#2D3748")
    ax.set_xlabel("\nVerification Outcome", fontsize=12, fontweight="bold", color="#1D1D2C")
    ax.set_ylabel("Evaluation Subset\n", fontsize=12, fontweight="bold", color="#1D1D2C")

    labels = [
        [
            f"Simulated Pass\n\n{passed_count}\n({passed_count / max(1, total_probs) * 100:.2f}%)",
            f"Simulated Fail\n\n{failed_count}\n({failed_count / max(1, total_probs) * 100:.2f}%)"
        ],
        [
            f"False Pass (FP)\n\n0*\n(*by simulator rule;\nnot measured live)",
            f"True Negative (TN)\n\nN/A\n({buggy_count} seeded tasks\nnot evaluated live)"
        ]
    ]

    thresh = 0.5
    for i in range(2):
        for j in range(2):
            color = "white" if norm_matrix[i, j] > thresh else "#2D3748"
            ax.text(j, i, labels[i][j], ha="center", va="center", color=color, fontsize=10.5, fontweight="bold")

    summary_text = (
        f"Simulated MDP (N={total_probs}): {passed_count} Passed ({sim_accuracy:.2f}%)  |  "
        f"{failed_count} Failed ({failed_count / max(1, total_probs) * 100:.2f}%)  |  "
        f"Mean Steps: {mean_steps_sim:.2f}"
    )
    plt.figtext(0.5, 0.03, summary_text, ha="center", fontsize=10, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#ECEBFA", edgecolor="#7952B3", alpha=0.9))

    cbar = cm_fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=10)
    cbar.set_label("Share of Simulated Tasks", rotation=270, labelpad=15, fontweight="bold")

    plt.tight_layout(rect=[0, 0.06, 1, 0.96])
    for out_dir in (logs_dir, paper_figs_dir):
        cm_path = os.path.join(out_dir, "confusion_matrix.png")
        cm_fig.savefig(cm_path, dpi=300, facecolor=cm_fig.get_facecolor(), edgecolor="none")
        print(f"[Saved] Confusion Matrix plot written to: {cm_path}")
    plt.close(cm_fig)

    # -------------------------------------------------------------
    # 2. COMPREHENSIVE PERFORMANCE DASHBOARD (4 PANELS, NO HARDCODED METRICS)
    # -------------------------------------------------------------
    dash_fig = plt.figure(figsize=(16, 11), facecolor="#F8F9FA")
    gs = dash_fig.add_gridspec(2, 2, hspace=0.32, wspace=0.25)

    # Subplot 1: Measured Pass Rates (no hardcoded 94.24 or fake FP/TN precision/F1)
    ax1 = dash_fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("#FFFFFF")
    metrics_names = [
        f"Sim. Pass Rate\n(N={total_probs})",
        f"Live Task Pass\n(n={live_n})",
        f"Live Assert. Rate\n({live_assert_passed}/{live_assert_total})"
    ]
    metrics_vals = [sim_accuracy, live_task_acc, live_assert_rate]
    palette = ["#4C6EF5", "#12B886", "#FAB005"]

    bars1 = ax1.bar(metrics_names, metrics_vals, color=palette, width=0.5, edgecolor="#2D3748", linewidth=0.8)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Pass Rate (%)", fontsize=11, fontweight="bold")
    ax1.set_title("Measured Pass Rates (Simulated MDP vs. Live Pilot)", fontsize=12.5, fontweight="bold", pad=12)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    for bar in bars1:
        h = bar.get_height()
        ax1.annotate(f"{h:.1f}%",
                     xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 4), textcoords="offset points",
                     ha="center", va="bottom", fontsize=10.5, fontweight="bold")

    # Subplot 2: Stratification by Difficulty (Simulated MDP)
    ax2 = dash_fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("#FFFFFF")
    diff_keys = ["Easy", "Medium", "Hard"]
    diff_accs = [diff_data.get(k, {}).get("accuracy_pct", 0) for k in diff_keys]
    diff_counts = [f"{diff_data.get(k, {}).get('passed', 0)}/{diff_data.get(k, {}).get('total', 0)}" for k in diff_keys]
    diff_colors = ["#20C997", "#339AF0", "#FF6B6B"]

    bars2 = ax2.bar(diff_keys, diff_accs, color=diff_colors, width=0.48, edgecolor="#2D3748", linewidth=0.8)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Simulated Pass Rate (%)", fontsize=11, fontweight="bold")
    ax2.set_title(f"Simulated MDP Performance by Difficulty (N={total_probs})", fontsize=12.5, fontweight="bold", pad=12)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    for bar, count in zip(bars2, diff_counts):
        h = bar.get_height()
        ax2.annotate(f"{h:.1f}%\n({count})",
                     xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 4), textcoords="offset points",
                     ha="center", va="bottom", fontsize=10, fontweight="bold")

    # Subplot 3: Performance Across Algorithmic Domains (Simulated MDP)
    ax3 = dash_fig.add_subplot(gs[1, 0])
    ax3.set_facecolor("#FFFFFF")
    cat_names = sorted(list(cat_data.keys()), key=lambda c: cat_data[c].get("accuracy_pct", 0))
    cat_accs = [cat_data[c].get("accuracy_pct", 0) for c in cat_names]

    y_pos = np.arange(len(cat_names))
    bars3 = ax3.barh(y_pos, cat_accs, color="#4DABF7", height=0.6, edgecolor="#2D3748", linewidth=0.7)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(cat_names, fontsize=10, fontweight="bold")
    ax3.set_xlim(0, 118)
    ax3.set_xlabel("Simulated Pass Rate (%)", fontsize=11, fontweight="bold")
    ax3.set_title(f"Simulated MDP Accuracy by Domain (N={total_probs})", fontsize=12.5, fontweight="bold", pad=12)
    ax3.grid(axis="x", linestyle="--", alpha=0.5)

    for bar in bars3:
        w = bar.get_width()
        ax3.annotate(f" {w:.1f}%",
                     xy=(w, bar.get_y() + bar.get_height() / 2),
                     xytext=(2, 0), textcoords="offset points",
                     ha="left", va="center", fontsize=9.5, fontweight="bold")

    # Subplot 4: Live Pilot Efficiency (n=4 Custom Tasks)
    ax4 = dash_fig.add_subplot(gs[1, 1])
    ax4.set_facecolor("#FFFFFF")

    comp_labels = ["Mean Steps\n(Invocations)", "Mean Latency\n(Seconds / 10)"]
    base_vals = [live_base.get("mean_steps", 0.0), live_base.get("mean_time_seconds", 0.0) / 10.0]
    rl_vals = [live_rl.get("mean_steps", 0.0), live_rl.get("mean_time_seconds", 0.0) / 10.0]

    step_red = live_comp.get("step_reduction_pct", 0.0)
    lat_red = live_comp.get("latency_reduction_pct", 0.0)
    lat_label = f"-{lat_red:.1f}%" if lat_red >= 0 else f"+{abs(lat_red):.1f}%"

    x_idx = np.arange(len(comp_labels))
    w_val = 0.32
    b_bars = ax4.bar(x_idx - w_val/2, base_vals, w_val, label="Fixed Baseline", color="#E64980", edgecolor="#2D3748", linewidth=0.8)
    r_bars = ax4.bar(x_idx + w_val/2, rl_vals, w_val, label="RL Orchestrator (PPO)", color="#12B886", edgecolor="#2D3748", linewidth=0.8)

    ax4.set_xticks(x_idx)
    ax4.set_xticklabels(comp_labels, fontsize=10.5, fontweight="bold")
    ax4.set_ylabel("Quantity", fontsize=11, fontweight="bold")
    ax4.set_title(f"Live Pilot (n={live_n}): -{step_red:.1f}% Steps, {lat_label} Latency", fontsize=12.5, fontweight="bold", pad=12)
    ax4.legend(frameon=True, facecolor="#FFFFFF", fontsize=10)
    ax4.grid(axis="y", linestyle="--", alpha=0.5)
    ax4.set_ylim(0, max(base_vals + rl_vals + [1.0]) * 1.3)

    for i, bar in enumerate(b_bars):
        h = bar.get_height()
        txt = f"{h:.1f}" if i == 0 else f"{h * 10:.1f}s"
        ax4.annotate(txt, xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                     textcoords="offset points", ha="center", va="bottom", fontsize=10, fontweight="bold")
    for i, bar in enumerate(r_bars):
        h = bar.get_height()
        txt = f"{h:.1f}" if i == 0 else f"{h * 10:.1f}s"
        ax4.annotate(txt, xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                     textcoords="offset points", ha="center", va="bottom", fontsize=10, fontweight="bold")

    dash_fig.suptitle("Multi-Agent Coding System: Simulated MDP & Live Pilot Dashboard", fontsize=16, fontweight="bold", y=0.98, color="#1D1D2C")

    dash_fig.tight_layout(rect=[0, 0, 1, 0.96])
    for out_dir in (logs_dir, paper_figs_dir):
        dash_path = os.path.join(out_dir, "performance_metrics_dashboard.png")
        dash_fig.savefig(dash_path, dpi=300, facecolor=dash_fig.get_facecolor(), edgecolor="none")
        print(f"[Saved] Metrics Dashboard plot written to: {dash_path}")
    plt.close(dash_fig)

if __name__ == "__main__":
    generate_metrics_plots()
