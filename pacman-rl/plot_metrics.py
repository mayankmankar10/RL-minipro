"""
plot_metrics.py
---------------
Visualizes training curves from the saved metrics .npy file.
Usage:
    python plot_metrics.py
    python plot_metrics.py --file results/metrics_v4.npy
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── Argument Parsing ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--file", type=str, default=None,
                    help="Path to the .npy metrics file (auto-detected if not set)")
args = parser.parse_args()

# ── Auto-detect metrics file ──────────────────────────────────────────────────
SEARCH_PATHS = [
    "results/metrics_v4.npy",
    "results/metrics_v3.npy",
    "results/metrics_v2.npy",
    "results/metrics.npy",
]

if args.file:
    metrics_path = args.file
else:
    metrics_path = None
    for p in SEARCH_PATHS:
        if os.path.exists(p):
            metrics_path = p
            break

if metrics_path is None or not os.path.exists(metrics_path):
    print("ERROR: No metrics file found. Searched:")
    for p in SEARCH_PATHS:
        print(f"  {p}")
    sys.exit(1)

print(f"Loading metrics from: {metrics_path}")
m = np.load(metrics_path, allow_pickle=True).item()
print(f"Keys found: {list(m.keys())}")

# ── Helpers ───────────────────────────────────────────────────────────────────
def rolling(arr, w=50):
    """Compute rolling average with window w."""
    out = np.zeros(len(arr))
    for i in range(len(arr)):
        out[i] = np.mean(arr[max(0, i - w + 1): i + 1])
    return out

episodes = np.arange(1, len(m["rewards"]) + 1)
n_ep     = len(episodes)

# Curriculum trigger lines (if applicable)
CURRIC = {1500: "2 Ghosts", 3000: "3 Ghosts", 4500: "4 Ghosts"}

# ── Color palette ─────────────────────────────────────────────────────────────
BLUE   = "#58a6ff"
GREEN  = "#3fb950"
YELLOW = "#d29922"
PURPLE = "#bc8cff"
RED    = "#f85149"
ORANGE = "#e3833d"
TEAL   = "#39d0d8"

# ── Figure Layout ─────────────────────────────────────────────────────────────
plt.style.use("dark_background")
fig = plt.figure(figsize=(20, 11), facecolor="#0d1117")
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.52, wspace=0.35)

BG = "#0d1117"

def style_ax(ax, title, xlabel="Episode", ylabel=""):
    ax.set_title(title, color="white", fontsize=11, pad=8, fontweight="bold")
    ax.set_facecolor(BG)
    ax.tick_params(colors="#8b949e", labelsize=8)
    ax.set_xlabel(xlabel, color="#8b949e", fontsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, color="#8b949e", fontsize=8)
    for spine in ax.spines.values():
        spine.set_color("#30363d")

def add_curriculum_lines(ax):
    for ep, label in CURRIC.items():
        if n_ep > ep:
            ax.axvline(ep, color=ORANGE, linestyle="--", linewidth=1.1, alpha=0.75)
            ax.text(ep + n_ep * 0.005, ax.get_ylim()[1] * 0.95,
                    label, color=ORANGE, fontsize=7, alpha=0.9)

def plot_with_avg(ax, y, raw_color, avg_color, window=50, label=""):
    ax.plot(episodes, y, color=raw_color, alpha=0.18, linewidth=0.6)
    avg = rolling(y, window)
    ax.plot(episodes, avg, color=avg_color, linewidth=2.0, label=f"Avg({window})" if label == "" else label)
    ax.fill_between(episodes, avg, alpha=0.08, color=avg_color)

# ── 1. Reward (wide, top-left 2 cols) ─────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, :2])
plot_with_avg(ax1, m["rewards"], BLUE, GREEN, label="Rolling Avg Reward (50 ep)")
ax1.legend(fontsize=9, facecolor="#161b22", edgecolor="#30363d", labelcolor="white", loc="upper left")
add_curriculum_lines(ax1)
style_ax(ax1, "Episode Reward", ylabel="Total Reward")

# ── 2. Epsilon Decay (top-right) ───────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 2])
ax2.plot(episodes, m["epsilons"], color=YELLOW, linewidth=1.8)
ax2.fill_between(episodes, m["epsilons"], alpha=0.12, color=YELLOW)
style_ax(ax2, "Exploration Rate (ε)", ylabel="Epsilon")
ax2.set_ylim(0, 1.05)

# ── 3. Game Score ──────────────────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, :2])
plot_with_avg(ax3, m["scores"], RED, RED, label="Rolling Avg Score (50 ep)")
ax3.legend(fontsize=9, facecolor="#161b22", edgecolor="#30363d", labelcolor="white", loc="upper left")
add_curriculum_lines(ax3)
style_ax(ax3, "Game Score", ylabel="Score")

# ── 4. Survival Steps ─────────────────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 2])
plot_with_avg(ax4, m["steps"], PURPLE, PURPLE)
style_ax(ax4, "Survival Steps per Episode", ylabel="Steps")

# ── 5. TD Error ───────────────────────────────────────────────────────────────
ax5 = fig.add_subplot(gs[2, 0])
if "td_errors" in m:
    plot_with_avg(ax5, m["td_errors"], TEAL, TEAL)
    style_ax(ax5, "TD Error", ylabel="Avg |TD|")
else:
    ax5.text(0.5, 0.5, "No td_errors key", ha="center", va="center",
             transform=ax5.transAxes, color="#8b949e")
    style_ax(ax5, "TD Error")

# ── 6. Huber Loss ─────────────────────────────────────────────────────────────
ax6 = fig.add_subplot(gs[2, 1])
if "losses" in m:
    plot_with_avg(ax6, m["losses"], BLUE, BLUE)
    style_ax(ax6, "Huber Loss", ylabel="Loss")
else:
    ax6.text(0.5, 0.5, "No losses key", ha="center", va="center",
             transform=ax6.transAxes, color="#8b949e")
    style_ax(ax6, "Huber Loss")

# ── 7. Summary Stats (text box) ───────────────────────────────────────────────
ax7 = fig.add_subplot(gs[2, 2])
ax7.set_facecolor("#0d1117")
ax7.axis("off")

best_rew  = float(np.max(m["rewards"]))
avg100    = float(np.mean(m["rewards"][-100:]))
best_sc   = int(np.max(m["scores"]))
avg_sc100 = float(np.mean(m["scores"][-100:]))
total_ep  = n_ep

summary_lines = [
    ("Total Episodes",   f"{total_ep:,}"),
    ("Best Reward",      f"{best_rew:.1f}"),
    ("Avg Reward (100)", f"{avg100:.1f}"),
    ("Best Score",       f"{best_sc:,}"),
    ("Avg Score (100)",  f"{avg_sc100:.1f}"),
    ("Final ε",          f"{m['epsilons'][-1]:.4f}"),
]

ax7.text(0.5, 0.97, "Summary", ha="center", va="top",
         transform=ax7.transAxes, color="white", fontsize=12, fontweight="bold")

y_pos = 0.82
for key, val in summary_lines:
    ax7.text(0.1, y_pos, key, transform=ax7.transAxes, color="#8b949e", fontsize=9)
    ax7.text(0.9, y_pos, val, transform=ax7.transAxes, color=GREEN,
             fontsize=9, fontweight="bold", ha="right")
    y_pos -= 0.13

for spine in ax7.spines.values():
    spine.set_color("#30363d")

# ── Title & Save ──────────────────────────────────────────────────────────────
version = os.path.basename(metrics_path).replace("metrics", "").replace(".npy", "").strip("_") or "v1"
fig.suptitle(
    f"Pac-Man Dueling DDQN + PER — Training Curves ({version})",
    color="white", fontsize=15, fontweight="bold", y=0.995
)

save_path = os.path.join(os.path.dirname(metrics_path), f"training_curves_{version}.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
print(f"Saved -> {save_path}")
plt.show()
