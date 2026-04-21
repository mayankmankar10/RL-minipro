"""
Dueling Double DQN Agent — v5
Improvements:
  - NoisyLinear layers replacing epsilon-greedy (NoisyNet)
  - Larger shared backbone: 1024 -> 512 -> 256
  - N-step returns (n=3) before pushing to PER buffer
  - Double DQN + PER (unchanged logic)
  - Multi-key checkpoint loading (Colab & local compatible)
"""

import random
import numpy as np
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import deque

from utils.replay_buffer import PrioritizedReplayBuffer


# ── Noisy Linear Layer ────────────────────────────────────────────────────────

class NoisyLinear(nn.Module):
    """
    Factorised Gaussian NoisyNet layer.
    Replaces epsilon-greedy with learnable stochastic exploration.
    Ref: Fortunato et al. (2017) "Noisy Networks for Exploration"
    """

    def __init__(self, in_features: int, out_features: int, sigma_init: float = 0.5):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features
        self.sigma_init   = sigma_init

        # Learnable parameters
        self.weight_mu    = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu      = nn.Parameter(torch.empty(out_features))
        self.bias_sigma   = nn.Parameter(torch.empty(out_features))

        # Noise buffers (not learned)
        self.register_buffer("weight_epsilon", torch.empty(out_features, in_features))
        self.register_buffer("bias_epsilon",   torch.empty(out_features))

        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self):
        mu_range = 1.0 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.sigma_init / math.sqrt(self.in_features))
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.sigma_init / math.sqrt(self.out_features))

    @staticmethod
    def _scale_noise(size: int) -> torch.Tensor:
        x = torch.randn(size)
        return x.sign() * x.abs().sqrt()

    def reset_noise(self):
        eps_in  = self._scale_noise(self.in_features)
        eps_out = self._scale_noise(self.out_features)
        self.weight_epsilon.copy_(eps_out.outer(eps_in))
        self.bias_epsilon.copy_(eps_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            w = self.weight_mu + self.weight_sigma * self.weight_epsilon
            b = self.bias_mu   + self.bias_sigma   * self.bias_epsilon
        else:
            w = self.weight_mu
            b = self.bias_mu
        return F.linear(x, w, b)


# ── Dueling Q-Network with NoisyNet heads ────────────────────────────────────

class DuelingQNetwork(nn.Module):
    """
    Compact Dueling architecture with NoisyLinear advantage/value heads.

        Input -> Shared(512->256) -> [NoisyValue stream] + [NoisyAdvantage stream]
                                           ↘                    ↙
                               Q(s,a) = V(s) + A(s,a) - mean(A(s,a'))
    """

    def __init__(self, state_size: int = 249, action_size: int = 4):
        super().__init__()

        # Compact shared feature extractor (512->256, 2x faster than 1024 version)
        self.shared = nn.Sequential(
            nn.Linear(state_size, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
        )

        # NoisyNet value stream: V(s) — scalar
        self.value = nn.Sequential(
            NoisyLinear(256, 128),
            nn.ReLU(),
            NoisyLinear(128, 1),
        )

        # NoisyNet advantage stream: A(s,a) — one per action
        self.adv = nn.Sequential(
            NoisyLinear(256, 128),
            nn.ReLU(),
            NoisyLinear(128, action_size),
        )

        self._init_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features  = self.shared(x)
        value     = self.value(features)            # (B, 1)
        advantage = self.adv(features)              # (B, A)
        return value + advantage - advantage.mean(dim=1, keepdim=True)

    def reset_noise(self):
        """Resample noise in all NoisyLinear layers."""
        for m in self.modules():
            if isinstance(m, NoisyLinear):
                m.reset_noise()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)


# ── N-Step Buffer ────────────────────────────────────────────────────────────

class NStepBuffer:
    """
    Accumulates transitions and returns n-step discounted returns.
    Flushes when full or episode ends.
    """

    def __init__(self, n: int = 3, gamma: float = 0.99):
        self.n     = n
        self.gamma = gamma
        self.buf   = deque(maxlen=n)

    def push(self, state, action, reward, next_state, done):
        self.buf.append((state, action, reward, next_state, done))

    def flush(self):
        """Returns list of (s, a, n_step_r, s_n, done_n) tuples ready for PER."""
        if not self.buf:
            return []
        transitions = []
        buf_list = list(self.buf)
        for i in range(len(buf_list)):
            s, a, _, _, _ = buf_list[i]
            # Accumulate discounted reward from step i forward
            n_reward = 0.0
            final_ns = buf_list[-1][3]
            final_done = False
            for j, (_, _, r, ns, d) in enumerate(buf_list[i:]):
                n_reward  += (self.gamma ** j) * r
                final_ns   = ns
                final_done = d
                if d:
                    break
            transitions.append((s, a, n_reward, final_ns, final_done))
        return transitions

    def end_episode(self):
        """Flush remaining transitions at episode end."""
        result = self.flush()
        self.buf.clear()
        return result

    def __len__(self): return len(self.buf)


# ── Dueling Double DQN Agent ─────────────────────────────────────────────────

class DQNAgent:
    """
    Dueling Double DQN with:
      - NoisyNet exploration (no epsilon-greedy)
      - Prioritized Experience Replay
      - N-step returns (n=3)
      - Hard target network sync

    Kept epsilon attributes for compatibility with training scripts
    that call decay_epsilon(), but they have no effect when NoisyNet
    is the primary exploration mechanism.
    """

    def __init__(
        self,
        state_size:    int   = 249,
        action_size:   int   = 4,
        lr:            float = 5e-4,
        gamma:         float = 0.99,
        epsilon:       float = 1.0,    # kept for API compat; NoisyNet drives exploration
        epsilon_min:   float = 0.01,
        epsilon_decay: float = 0.9985,
        batch_size:    int   = 64,
        buffer_size:   int   = 100_000,
        target_update: int   = 1_000,
        per_alpha:     float = 0.6,
        per_beta:      float = 0.4,
        per_frames:    int   = 300_000,
        n_step:        int   = 3,
        device:        str   = "cpu",
    ):
        self.state_size    = state_size
        self.action_size   = action_size
        self.gamma         = gamma
        self.epsilon       = epsilon       # display only
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size    = batch_size
        self.target_update = target_update
        self.device        = torch.device(device)
        self.n_step        = n_step

        # Networks
        self.online_net = DuelingQNetwork(state_size, action_size).to(self.device)
        self.target_net = DuelingQNetwork(state_size, action_size).to(self.device)
        self._sync_target()
        self.target_net.eval()

        # Optimizer & LR scheduler
        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr, eps=1.5e-4)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=500, gamma=0.9)

        # PER memory
        self.memory = PrioritizedReplayBuffer(
            capacity    = buffer_size,
            alpha       = per_alpha,
            beta_start  = per_beta,
            beta_frames = per_frames,
        )

        # N-step buffer
        self.n_step_buf = NStepBuffer(n=n_step, gamma=gamma)

        self.total_steps = 0

    # ── Action selection ──────────────────────────────────────────────────────

    def act(self, state, deterministic: bool = False) -> int:
        """
        NoisyNet drives exploration during training.
        deterministic=True sets eval mode (noise disabled).
        """
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        if deterministic:
            self.online_net.eval()
            with torch.no_grad():
                q = self.online_net(state_t)
            self.online_net.train()
        else:
            self.online_net.train()
            self.online_net.reset_noise()
            with torch.no_grad():
                q = self.online_net(state_t)

        return int(q.argmax(dim=1).item())

    # ── Memory ────────────────────────────────────────────────────────────────

    def store(self, state, action, reward, next_state, done):
        """Push to n-step buffer; flush completed n-steps into PER."""
        self.n_step_buf.push(state, action, reward, next_state, done)
        if len(self.n_step_buf) >= self.n_step:
            for t in self.n_step_buf.flush():
                self.memory.push(*t)

    def end_episode(self):
        """Flush leftover transitions at episode end."""
        for t in self.n_step_buf.end_episode():
            self.memory.push(*t)

    # ── Learning step ─────────────────────────────────────────────────────────

    def learn(self):
        """One gradient update using a PER mini-batch."""
        if len(self.memory) < self.batch_size:
            return None, None

        (states, actions, rewards, next_states, dones,
         indices, is_weights) = self.memory.sample(self.batch_size)

        states_t      = torch.FloatTensor(states).to(self.device)
        actions_t     = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards_t     = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t       = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        weights_t     = torch.FloatTensor(is_weights).unsqueeze(1).to(self.device)

        # Resample noise before each forward pass
        self.online_net.reset_noise()
        self.target_net.reset_noise()

        # Current Q(s,a)
        q_current = self.online_net(states_t).gather(1, actions_t)

        # DDQN target
        with torch.no_grad():
            best_actions = self.online_net(next_states_t).argmax(dim=1, keepdim=True)
            q_next       = self.target_net(next_states_t).gather(1, best_actions)
            # N-step return already accumulated in reward; gamma^n is implicit
            q_target     = rewards_t + (self.gamma ** self.n_step) * q_next * (1.0 - dones_t)

        td_errors    = (q_target - q_current).detach().cpu().numpy().flatten()
        element_loss = F.smooth_l1_loss(q_current, q_target, reduction="none")
        loss         = (weights_t * element_loss).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.memory.update_priorities(indices, np.abs(td_errors))

        self.total_steps += 1
        if self.total_steps % self.target_update == 0:
            self._sync_target()

        return loss.item(), float(np.mean(np.abs(td_errors)))

    def step_scheduler(self):
        self.scheduler.step()

    def decay_epsilon(self):
        """Kept for API compat; NoisyNet handles exploration internally."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ── Save / Load ───────────────────────────────────────────────────────────

    def save(self, filepath: str):
        torch.save({
            "online_net":  self.online_net.state_dict(),
            "target_net":  self.target_net.state_dict(),
            "optimizer":   self.optimizer.state_dict(),
            "epsilon":     self.epsilon,
            "total_steps": self.total_steps,
        }, filepath)

    def load(self, filepath: str):
        ckpt = torch.load(filepath, map_location=self.device, weights_only=False)
        self.online_net.load_state_dict(ckpt.get("online_net", ckpt.get("online")))
        self.target_net.load_state_dict(ckpt.get("target_net", ckpt.get("target")))
        self.optimizer.load_state_dict(ckpt.get("optimizer",  ckpt.get("opt")))
        self.epsilon     = ckpt.get("epsilon",     ckpt.get("eps", 0.01))
        self.total_steps = ckpt.get("total_steps", ckpt.get("steps", 0))
        self._sync_target()

    # ── Internal ──────────────────────────────────────────────────────────────

    def _sync_target(self):
        self.target_net.load_state_dict(self.online_net.state_dict())
