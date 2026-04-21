# 🟡 Pac-Man Reinforcement Learning

A from-scratch DQN agent that learns to play Pac-Man through trial and error — no hardcoded rules.

## Project Structure

```
pacman-rl/
├── env/
│   └── pacman_env.py       # Phase 1 & 2 – environment, state, rewards
├── agent/
│   └── dqn_agent.py        # Phase 3 & 4 – DQN with target network
├── utils/
│   └── replay_buffer.py    # Phase 4 – experience replay
├── train.py                # Phase 4 – headless training loop
├── evaluate.py             # Phase 5 – metrics & plots
├── render.py               # Phase 6 – Pygame visual playback
└── results/                # Saved checkpoints & plots
```

## Setup

```bash
# Activate virtual environment
venv\Scripts\Activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Train (headless)
```bash
cd pacman-rl
python train.py
```
Trains for 1000 episodes. Saves checkpoints every 100 eps → `results/checkpoints/`

### 2. Evaluate & Plot
```bash
python evaluate.py
```
Generates `results/training_metrics.png` with reward, score, and loss curves.

### 3. Watch the agent play
```bash
python render.py
```
Opens a Pygame window. Controls: **SPACE** = pause, **Q** = quit, **R** = restart episode.

## Architecture

| Component | Detail |
|-----------|--------|
| State | 15×15 grid flattened → 225-dim float32 vector |
| Actions | UP / DOWN / LEFT / RIGHT (discrete 4) |
| Network | FC 225 → 256 → 128 → 64 → 4 |
| Algorithm | Deep Q-Network (DQN) |
| Exploration | ε-greedy, ε: 1.0 → 0.01 (×0.995/ep) |
| Memory | Replay buffer — 100k transitions |
| Stability | Target network (hard update every 1k steps) |
| Loss | Huber (Smooth L1) |
| Grad clip | max_norm = 1.0 |

## Reward Design

| Event | Reward |
|-------|--------|
| Eat pellet | +10 |
| Eat power pellet | +50 |
| Eat scared ghost | +200 |
| Win (all pellets) | +500 |
| Die (ghost collision) | −100 |
| Each step alive | −1 |
| Hit wall | −1 |

## Phases

1. **Environment** — grid, walls, pellets, ghosts (BFS chase)
2. **State/Action/Reward** — flat state encoding + reward shaping
3. **DQN Agent** — neural Q-network with Adam optimizer
4. **Stabilization** — replay buffer, target network, ε-decay, gradient clip
5. **Evaluation** — metric plots, greedy agent evaluation
6. **Enhancements** — multiple ghosts, power mode, Pygame renderer
