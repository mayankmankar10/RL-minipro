"""
Evaluate & Plot — v2
Loads v2 training metrics (metrics_v2.npy) and generates rich plots.
Also runs greedy eval with the upgraded DDQN agent.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RESULTS_DIR  = "results"
METRICS_PATH = os.path.join(RESULTS_DIR, "metrics_v2.npy")
FINAL_MODEL  = os.path.join(RESULTS_DIR, "ddqn_final.pt")

# Fall back to v1 model if v2 not found
if not os.path.exists(FINAL_MODEL):
    FINAL_MODEL = os.path.join(RESULTS_DIR, "dqn_final.pt")


def rolling_mean(arr, w=50):
    out = np.zeros(len(arr))
    for i in range(len(arr)):
        out[i] = np.mean(arr[max(0, i-w+1):i+1])
    return out


def plot_metrics(m: dict):
    eps      = np.arange(1, len(m["rewards"]) + 1)
    rew      = m["rewards"]
    steps    = m["steps"]
    losses   = m["losses"]
    scores   = m["scores"]
    epsilons = m["epsilons"]
    td_errs  = m.get("td_errors", np.zeros_like(rew))

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(18, 10), facecolor="#0d1117")
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

    BLUE   = "#58a6ff"
    GREEN  = "#3fb950"
    YELLOW = "#d29922"
    PURPLE = "#bc8cff"
    RED    = "#f85149"
    ORANGE = "#e3833d"

    def styled_ax(ax, title):
        ax.set_title(title, color="white", fontsize=12, pad=8)
        ax.set_facecolor("#0d1117")
        ax.tick_params(colors="#8b949e", labelsize=8)
        ax.spines[:].set_color("#30363d")

    def plot_line(ax, x, y, raw_c, avg_c, label_raw="", label_avg="Rolling(50)", w=50):
        ax.plot(x, y, color=raw_c, alpha=0.2, linewidth=0.7, label=label_raw)
        ax.plot(x, rolling_mean(y, w), color=avg_c, linewidth=2.0, label=label_avg)
        ax.legend(fontsize=8, facecolor="#161b22", edgecolor="#30363d", labelcolor="white")

    # 1. Reward
    ax1 = fig.add_subplot(gs[0, :2])
    plot_line(ax1, eps, rew, BLUE, GREEN, label_raw="Episode")
    # Shade curriculum switch at ep 800
    if len(eps) > 800:
        ax1.axvline(800, color=ORANGE, linestyle="--", alpha=0.7, linewidth=1.2, label="2-Ghost start")
        ax1.legend(fontsize=8, facecolor="#161b22", edgecolor="#30363d", labelcolor="white")
    styled_ax(ax1, "Reward per Episode (with Rolling Avg)")
    ax1.set_xlabel("Episode", color="#8b949e", fontsize=9)
    ax1.set_ylabel("Total Reward", color="#8b949e", fontsize=9)

    # 2. Epsilon
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.plot(eps, epsilons, color=YELLOW, linewidth=1.5)
    ax2.fill_between(eps, epsilons, alpha=0.12, color=YELLOW)
    styled_ax(ax2, "Epsilon Decay")
    ax2.set_xlabel("Episode", color="#8b949e", fontsize=9)
    ax2.set_ylabel("ε", color="#8b949e", fontsize=9)

    # 3. Survival steps
    ax3 = fig.add_subplot(gs[1, 0])
    plot_line(ax3, eps, steps, PURPLE, PURPLE)
    styled_ax(ax3, "Survival Steps")
    ax3.set_xlabel("Episode", color="#8b949e", fontsize=9)
    ax3.set_ylabel("Steps", color="#8b949e", fontsize=9)

    # 4. Game Score
    ax4 = fig.add_subplot(gs[1, 1])
    plot_line(ax4, eps, scores, RED, RED)
    styled_ax(ax4, "Game Score")
    ax4.set_xlabel("Episode", color="#8b949e", fontsize=9)
    ax4.set_ylabel("Score", color="#8b949e", fontsize=9)

    # 5. Loss + TD Error
    ax5 = fig.add_subplot(gs[1, 2])
    nz = [(i, l) for i, l in zip(eps, losses) if l > 0]
    if nz:
        le, lv = zip(*nz)
        ax5.plot(le, lv, color=BLUE, alpha=0.2, linewidth=0.7, label="Loss")
        ax5.plot(le, rolling_mean(np.array(lv)), color=BLUE, linewidth=1.5)
    nz2 = [(i, t) for i, t in zip(eps, td_errs) if t > 0]
    if nz2:
        te, tv = zip(*nz2)
        ax5_r = ax5.twinx()
        ax5_r.plot(te, rolling_mean(np.array(tv)), color=ORANGE, linewidth=1.5, label="TD-err")
        ax5_r.tick_params(colors="#8b949e", labelsize=8)
        ax5_r.spines[:].set_color("#30363d")
        ax5_r.set_ylabel("TD Error", color=ORANGE, fontsize=8)
    styled_ax(ax5, "Training Loss & TD Error")
    ax5.set_xlabel("Episode", color="#8b949e", fontsize=9)
    ax5.set_ylabel("Loss", color="#8b949e", fontsize=9)

    fig.suptitle("Pac-Man Dueling DDQN + PER — Training Metrics v2",
                 color="white", fontsize=15, fontweight="bold", y=0.99)

    out = os.path.join(RESULTS_DIR, "training_metrics_v2.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"✔ Plot saved → {out}")
    plt.close()


def evaluate_agent(n_episodes: int = 10):
    from env.pacman_env import PacManEnv, STATE_SIZE
    from agent.dqn_agent import DQNAgent

    if not os.path.exists(FINAL_MODEL):
        print(f"✘ Model not found at {FINAL_MODEL}. Train first.")
        return

    env   = PacManEnv(n_ghosts=2, render_mode=False)
    env.n_active_ghosts = 2
    agent = DQNAgent(state_size=STATE_SIZE)
    agent.load(FINAL_MODEL)
    agent.epsilon = 0.0

    print(f"\nEvaluating (greedy, 2 ghosts) for {n_episodes} episodes…")
    all_scores, all_rewards, all_steps = [], [], []

    for ep in range(1, n_episodes + 1):
        state = env.reset()
        done  = False
        total_reward = 0.0
        while not done:
            action = agent.act(state, deterministic=True)
            state, reward, done, info = env.step(action)
            total_reward += reward
        all_scores.append(info["score"])
        all_rewards.append(total_reward)
        all_steps.append(info["steps"])
        print(f"  Ep {ep:>3}: Score={info['score']:>5}  "
              f"Reward={total_reward:>8.1f}  Steps={info['steps']:>4}")

    print(f"\n── Evaluation Summary ───────────────────────────")
    print(f"  Avg Score  : {np.mean(all_scores):.1f}")
    print(f"  Avg Reward : {np.mean(all_rewards):.1f}")
    print(f"  Avg Steps  : {np.mean(all_steps):.1f}")
    print(f"  Best Score : {max(all_scores)}")
    print(f"────────────────────────────────────────────────")


if __name__ == "__main__":
    if os.path.exists(METRICS_PATH):
        m = np.load(METRICS_PATH, allow_pickle=True).item()
        plot_metrics(m)
    else:
        # Try v1 metrics
        v1 = os.path.join(RESULTS_DIR, "metrics.npy")
        if os.path.exists(v1):
            print("(v2 metrics not found — plotting v1 metrics)")
            m = np.load(v1, allow_pickle=True).item()
            plot_metrics(m)
        else:
            print(f"✘ No metrics found. Run train.py first.")

    evaluate_agent(n_episodes=10)
