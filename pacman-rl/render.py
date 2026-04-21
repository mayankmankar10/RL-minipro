"""
Render — v3
Pygame visual playback of the Dueling DDQN agent.
Auto-detects whether the checkpoint is v4 (512 backbone, standard Linear)
or v5 (1024 backbone, NoisyLinear) and builds the right network accordingly.
Controls: SPACE=pause  R=restart  Q=quit
"""

import os
import sys
import time
import math
import torch
import torch.nn as nn
import pygame

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from env.pacman_env import PacManEnv, STATE_SIZE, GRID_H, GRID_W
from agent.dqn_agent import DQNAgent, DuelingQNetwork, NoisyLinear

FINAL_MODEL = "results/ddqn_final.pt"
if not os.path.exists(FINAL_MODEL):
    FINAL_MODEL = "results/dqn_final.pt"

CELL_SIZE  = 40
FPS        = 16
N_EPISODES = 5


# ── Legacy v4 network (512->256, standard Linear heads) ──────────────────────

class LegacyDuelingQNetwork(nn.Module):
    """Matches the architecture that was saved in the old v4 checkpoint."""
    def __init__(self, state_size=249, action_size=4):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_size, 512), nn.LayerNorm(512), nn.ReLU(),
            nn.Linear(512, 256),        nn.LayerNorm(256), nn.ReLU(),
        )
        self.value = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))
        self.adv   = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, action_size))

    def forward(self, x):
        f = self.shared(x)
        v = self.value(f)
        a = self.adv(f)
        return v + a - a.mean(dim=1, keepdim=True)


def smart_load(model_path, state_size=249, action_size=4):
    """
    Load a checkpoint, auto-detecting v4 vs v5 architecture from the saved keys.
    Returns (net, epsilon) ready for inference.
    """
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    sd   = ckpt.get("online_net", ckpt.get("online", {}))

    # Detect architecture by checking first shared layer width
    first_w = sd.get("shared.0.weight")
    if first_w is None:
        raise RuntimeError("Cannot read 'shared.0.weight' from checkpoint.")

    width = first_w.shape[0]  # 512 = v4, 1024 = v5

    # Detect noisy vs standard heads
    is_noisy = any("weight_mu" in k for k in sd.keys())

    print(f"  Checkpoint width : {width}  |  NoisyNet : {is_noisy}")

    if width == 512 and not is_noisy:
        print("  -> Loading as LEGACY v4 architecture")
        net = LegacyDuelingQNetwork(state_size, action_size)
    else:
        print("  -> Loading as v5 architecture")
        net = DuelingQNetwork(state_size, action_size)

    net.load_state_dict(sd, strict=True)
    net.eval()

    eps = ckpt.get("epsilon", ckpt.get("eps", 0.0))
    return net, eps


def run_visual():
    if not os.path.exists(FINAL_MODEL):
        print(f"Model not found at {FINAL_MODEL}. Run train.py first.")
        sys.exit(1)

    env = PacManEnv(n_ghosts=4, render_mode=True)
    env.n_active_ghosts = 4

    print(f"Loading: {FINAL_MODEL}")
    net, eps = smart_load(FINAL_MODEL, state_size=STATE_SIZE)

    # Inference wrapper — just calls net.forward()
    def predict(state):
        s = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q = net(s)
        return int(q.argmax(dim=1).item())

    print(f"Model loaded OK (state_size={STATE_SIZE})")

    pygame.init()
    SW = GRID_W * CELL_SIZE
    SH = GRID_H * CELL_SIZE + 55
    screen = pygame.display.set_mode((SW, SH))
    pygame.display.set_caption("Pac-Man RL v2 — Dueling DDQN")
    clock    = pygame.time.Clock()
    font     = pygame.font.SysFont("consolas", 15)
    big_font = pygame.font.SysFont("consolas", 22, bold=True)

    COLORS = {
        0: (20,  20,  40),
        1: (30, 100, 220),
        2: (255, 220, 100),
        3: (255, 140,  40),
        4: (255, 230,   0),
        5: (220,  60,  60),
        6: ( 60, 120, 220),
    }

    def draw(grid, score, steps, ep, paused, ghosts=2, map_idx=0):
        screen.fill((10, 10, 20))
        for r in range(GRID_H):
            for c in range(GRID_W):
                cell  = grid[r][c]
                color = COLORS.get(cell, (20, 20, 40))
                x, y  = c * CELL_SIZE, r * CELL_SIZE

                if cell == 1:
                    pygame.draw.rect(screen, color, (x, y, CELL_SIZE, CELL_SIZE))
                    pygame.draw.rect(screen, (20, 60, 140), (x, y, CELL_SIZE, CELL_SIZE), 2)
                elif cell == 0:
                    pygame.draw.rect(screen, color, (x, y, CELL_SIZE, CELL_SIZE))
                elif cell in (2, 3):
                    pygame.draw.rect(screen, (20, 20, 40), (x, y, CELL_SIZE, CELL_SIZE))
                    pygame.draw.circle(screen, color,
                                       (x+CELL_SIZE//2, y+CELL_SIZE//2),
                                       4 if cell == 2 else 9)
                elif cell == 4:
                    pygame.draw.rect(screen, (20, 20, 40), (x, y, CELL_SIZE, CELL_SIZE))
                    pygame.draw.circle(screen, color,
                                       (x+CELL_SIZE//2, y+CELL_SIZE//2), CELL_SIZE//2-3)
                    pygame.draw.circle(screen, (0,0,0),
                                       (x+CELL_SIZE//2+7, y+CELL_SIZE//2-5), 3)
                elif cell in (5, 6):
                    pygame.draw.rect(screen, (20, 20, 40), (x, y, CELL_SIZE, CELL_SIZE))
                    pygame.draw.circle(screen, color,
                                       (x+CELL_SIZE//2, y+CELL_SIZE//2-2), CELL_SIZE//2-3)
                    pygame.draw.rect(screen, color,
                                     (x+3, y+CELL_SIZE//2-2, CELL_SIZE-6, CELL_SIZE//2))
                    pygame.draw.circle(screen, (255,255,255),
                                       (x+CELL_SIZE//2-6, y+CELL_SIZE//2-4), 4)
                    pygame.draw.circle(screen, (255,255,255),
                                       (x+CELL_SIZE//2+6, y+CELL_SIZE//2-4), 4)

        # HUD
        hy = GRID_H * CELL_SIZE + 5
        items = [
            (f"Ep {ep}/{N_EPISODES}", (180,180,200)),
            (f"Map:{map_idx}", (150,220,150)),
            (f"Score:{score}", (255,220,100)),
            (f"Steps:{steps}", (150,200,255)),
            (f"Ghosts:{ghosts}", (220,80,80)),
        ]
        xo = 10
        for txt, col in items:
            s = font.render(txt, True, col)
            screen.blit(s, (xo, hy))
            xo += s.get_width() + 20

        if paused:
            ps = big_font.render("PAUSED — SPACE to resume", True, (255,180,50))
            screen.blit(ps, (SW//2 - ps.get_width()//2, GRID_H*CELL_SIZE//2 - 12))

        pygame.display.flip()

    for ep in range(1, N_EPISODES + 1):
        state   = env.reset()
        done    = False
        paused  = False
        running = True
        # ── Loop-breaker ──────────────────────────────────────────────────
        import collections, random as _rng
        recent_pos  = collections.deque(maxlen=16)  # last 16 positions
        loop_breaks = 0                              # how many times we forced random

        while not done and running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = done = True
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_q:
                        running = done = True
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_r:
                        done = True

            if paused:
                draw(env.grid, env.score, env.steps_taken, ep, True, env.n_active_ghosts, env.map_idx)
                clock.tick(10)
                continue

            if not done:
                pac = tuple(env.pacman_pos)
                recent_pos.append(pac)

                # If same cell appears 4+ times in the last 16 steps -> stuck in loop
                if len(recent_pos) == 16 and recent_pos.count(pac) >= 4:
                    action = _rng.randrange(4)   # random kick to escape loop
                    loop_breaks += 1
                else:
                    action = predict(state)

                state, _, done, info = env.step(action)

            draw(env.grid, env.score, env.steps_taken, ep, False, env.n_active_ghosts, env.map_idx)
            clock.tick(FPS)

        if not running:
            break
        time.sleep(0.8)

    env.close()
    pygame.quit()
    print("Done.")


if __name__ == "__main__":
    run_visual()
