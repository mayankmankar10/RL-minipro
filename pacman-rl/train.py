"""
Training Loop — v5 Fast (1-hour config)
Dueling DDQN + PER + NoisyNet + N-Step Returns + Curriculum Learning

Curriculum schedule (PERFORMANCE-BASED, not episode-based):
  1 ghost  until avg score(100) >= 200
  2 ghosts until avg score(100) >= 500
  3 ghosts until avg score(100) >= 900
  4 ghosts from there on (max difficulty)

New in v5 Fast:
  - 2000 episodes (down from 6000 for ~1-hour training)
  - 10 randomized maps
  - 4 ghost personalities (Blinky, Pinky, Inky, Clyde)
  - NoisyNet replaces epsilon-greedy
  - N-step returns (n=3)
  - Compact network (512 -> 256)
  - Reward shaping: distance bonus + anti-loop penalty
"""

import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from env.pacman_env import PacManEnv, STATE_SIZE
from agent.dqn_agent import DQNAgent

# ─────────────────────────────────────────────────────────────────────
# Hyper-parameters
# ─────────────────────────────────────────────────────────────────────

EPISODES        = 2000
PRINT_EVERY     = 20
SAVE_EVERY      = 200

# Performance-based curriculum thresholds (avg score over last 100 episodes)
# Compressed thresholds for faster curriculum progression
CURRIC_SCORE_2  = 150   # activate 2nd ghost when avg score >= this
CURRIC_SCORE_3  = 350   # activate 3rd ghost
CURRIC_SCORE_4  = 650   # activate 4th ghost (max difficulty)

# Warm-up: fill buffer before any training begins
WARMUP_STEPS    = 2_000

AGENT_PARAMS = dict(
    state_size    = STATE_SIZE,
    action_size   = 4,
    lr            = 5e-4,
    gamma         = 0.99,
    epsilon       = 1.0,
    epsilon_min   = 0.01,
    epsilon_decay = 0.9970,   # faster decay for 2000 eps
    batch_size    = 64,
    buffer_size   = 50_000,   # smaller buffer fits faster run
    target_update = 500,      # sync more frequently
    per_alpha     = 0.6,
    per_beta      = 0.4,
    per_frames    = 100_000,  # beta annealing over 100k steps
    n_step        = 3,
    device        = "cpu",
)

RESULTS_DIR    = "results"
CHECKPOINT_DIR = "results/checkpoints"


def train():
    os.makedirs(RESULTS_DIR,    exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # Build env with 4 ghost slots; start with 1 active
    env   = PacManEnv(n_ghosts=4, render_mode=False)
    env.n_active_ghosts = 1
    agent = DQNAgent(**AGENT_PARAMS)

    ep_rewards, ep_steps, ep_losses  = [], [], []
    ep_td_errors, ep_epsilons, ep_scores = [], [], []

    global_steps  = 0
    warmup_done   = False

    print("=" * 70)
    print("  Pac-Man  |  Dueling DDQN + NoisyNet + N-Step + 4 Ghost Curriculum")
    print(f"  Episodes : {EPISODES}  |  Warm-up steps : {WARMUP_STEPS}")
    print(f"  State dim: {STATE_SIZE}  |  Curriculum: score-based")
    print("=" * 70)

    start_time = time.time()

    for episode in range(1, EPISODES + 1):

        # -- Performance-based curriculum -------------------------------------
        if len(ep_scores) >= 100:
            avg100 = np.mean(ep_scores[-100:])
            if avg100 >= CURRIC_SCORE_4 and env.n_active_ghosts < 4:
                env.n_active_ghosts = 4
                print(f"\n  *** Episode {episode}: 4 ghosts (score avg={avg100:.0f}) ***\n")
            elif avg100 >= CURRIC_SCORE_3 and env.n_active_ghosts < 3:
                env.n_active_ghosts = 3
                print(f"\n  *** Episode {episode}: 3 ghosts (score avg={avg100:.0f}) ***\n")
            elif avg100 >= CURRIC_SCORE_2 and env.n_active_ghosts < 2:
                env.n_active_ghosts = 2
                print(f"\n  *** Episode {episode}: 2 ghosts (score avg={avg100:.0f}) ***\n")

        state = env.reset()
        done  = False
        total_reward = 0.0
        losses, td_errs = [], []

        while not done:
            action = agent.act(state)
            next_state, reward, done, info = env.step(action)
            agent.store(state, action, reward, next_state, done)
            global_steps += 1

            # Only start learning after warm-up
            if global_steps >= WARMUP_STEPS:
                if not warmup_done:
                    print(f"  ✔ Warm-up complete at step {global_steps} — learning starts")
                    warmup_done = True
                loss, td_err = agent.learn()
                if loss is not None:
                    losses.append(loss)
                    td_errs.append(td_err)

            state         = next_state
            total_reward += reward

        # ── End of episode ────────────────────────────────────────────────
        agent.end_episode()
        agent.decay_epsilon()
        agent.step_scheduler()

        avg_loss    = float(np.mean(losses))    if losses    else 0.0
        avg_td_err  = float(np.mean(td_errs))   if td_errs   else 0.0

        ep_rewards.append(total_reward)
        ep_steps.append(info["steps"])
        ep_losses.append(avg_loss)
        ep_td_errors.append(avg_td_err)
        ep_epsilons.append(agent.epsilon)
        ep_scores.append(info["score"])

        # ── Console output ───────────────────────────────────────────────
        if episode % PRINT_EVERY == 0:
            win  = min(50, episode)
            r50  = np.mean(ep_rewards[-win:])
            s50  = np.mean(ep_scores[-win:])
            ghosts_txt = f"{env.n_active_ghosts}G"
            elapsed = time.time() - start_time
            lr_now  = agent.optimizer.param_groups[0]["lr"]
            print(
                f"Ep {episode:>5}/{EPISODES} [{ghosts_txt}]  "
                f"AvgRew(50):{r50:>8.1f}  "
                f"Score(50):{s50:>6.1f}  "
                f"Loss:{avg_loss:>7.4f}  "
                f"TD:{avg_td_err:>6.3f}  "
                f"eps:{agent.epsilon:.3f}  "
                f"beta:{agent.memory.beta:.2f}  "
                f"lr:{lr_now:.2e}  "
                f"time:{elapsed:>6.0f}s"
            )

        # ── Checkpoint ───────────────────────────────────────────────────
        if episode % SAVE_EVERY == 0:
            path = os.path.join(CHECKPOINT_DIR, f"ddqn_ep{episode}.pt")
            agent.save(path)
            print(f"  ✔ Checkpoint → {path}")

    # ── Final save ────────────────────────────────────────────────────────
    final_path = os.path.join(RESULTS_DIR, "ddqn_final.pt")
    agent.save(final_path)
    print(f"\n✔ Final model → {final_path}")

    metrics = {
        "rewards":   np.array(ep_rewards),
        "steps":     np.array(ep_steps),
        "losses":    np.array(ep_losses),
        "td_errors": np.array(ep_td_errors),
        "epsilons":  np.array(ep_epsilons),
        "scores":    np.array(ep_scores),
    }
    np.save(os.path.join(RESULTS_DIR, "metrics_v5.npy"), metrics)
    print(f"Metrics saved to {RESULTS_DIR}/metrics_v5.npy")

    elapsed_total = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"  Training complete in {elapsed_total/60:.1f} minutes")
    print(f"  Final ε        = {agent.epsilon:.4f}")
    print(f"  Best reward    = {max(ep_rewards):.1f}")
    print(f"  Avg rwd(100)   = {np.mean(ep_rewards[-100:]):.1f}")
    print(f"  Best score     = {max(ep_scores)}")
    print(f"  Avg score(100) = {np.mean(ep_scores[-100:]):.1f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    train()
