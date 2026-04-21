"""
Replay Buffers — Upgraded
Phase 4: Prioritized Experience Replay (PER) + simple fallback

PER key ideas:
  - Store TD-error priority with each transition
  - Sample proportionally to priority^alpha
  - Correct bias with importance-sampling weights (beta → 1)
  - Update priorities after each learning step
"""

import random
import numpy as np
from collections import deque


# ── Simple Uniform Buffer (kept for reference / fast early training) ────────

class ReplayBuffer:
    def __init__(self, capacity: int = 100_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((
            np.array(state,      dtype=np.float32),
            int(action),
            float(reward),
            np.array(next_state, dtype=np.float32),
            bool(done),
        ))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states,      dtype=np.float32),
            np.array(actions,     dtype=np.int64),
            np.array(rewards,     dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones,       dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


# ── Prioritized Experience Replay ───────────────────────────────────────────

class PrioritizedReplayBuffer:
    """
    PER with numpy-array backend.

    Parameters
    ----------
    capacity    : max transitions stored
    alpha       : priority exponent (0 = uniform, 1 = full PER)
    beta_start  : IS correction start (anneals to 1.0 over beta_frames)
    beta_frames : number of `sample()` calls until beta reaches 1.0
    epsilon     : small constant added to priorities to avoid zero
    """

    def __init__(
        self,
        capacity:    int   = 100_000,
        alpha:       float = 0.6,
        beta_start:  float = 0.4,
        beta_frames: int   = 100_000,
        epsilon:     float = 1e-6,
    ):
        self.capacity    = capacity
        self.alpha       = alpha
        self.beta_start  = beta_start
        self.beta_frames = beta_frames
        self.epsilon     = epsilon

        self._buffer     = []
        self._pos        = 0
        self._priorities = np.zeros(capacity, dtype=np.float64)
        self._frame      = 0          # counts sample() calls for beta annealing

    # ── Write ────────────────────────────────────────────────────────────

    def push(self, state, action, reward, next_state, done):
        """Store a transition with max priority (ensures it gets sampled at least once)."""
        max_prio = self._priorities.max() if self._buffer else 1.0

        transition = (
            np.array(state,      dtype=np.float32),
            int(action),
            float(reward),
            np.array(next_state, dtype=np.float32),
            bool(done),
        )

        if len(self._buffer) < self.capacity:
            self._buffer.append(transition)
        else:
            self._buffer[self._pos] = transition

        self._priorities[self._pos] = max_prio
        self._pos = (self._pos + 1) % self.capacity

    # ── Read ─────────────────────────────────────────────────────────────

    def sample(self, batch_size: int):
        """
        Returns:
            states, actions, rewards, next_states, dones  — numpy arrays
            indices    — for update_priorities()
            is_weights — importance-sampling weights (already normalized)
        """
        n = len(self._buffer)
        prios = self._priorities[:n]

        # Probability proportional to priority^alpha
        probs = (prios + self.epsilon) ** self.alpha
        probs /= probs.sum()

        indices = np.random.choice(n, batch_size, p=probs, replace=False)

        # Anneal beta: 0.4 → 1.0
        self._frame += 1
        beta = min(1.0, self.beta_start + self._frame * (1.0 - self.beta_start) / self.beta_frames)

        # Importance-sampling weights
        weights = (n * probs[indices]) ** (-beta)
        weights /= weights.max()   # normalize to [0,1]

        samples = [self._buffer[i] for i in indices]
        states, actions, rewards, next_states, dones = zip(*samples)

        return (
            np.array(states,      dtype=np.float32),
            np.array(actions,     dtype=np.int64),
            np.array(rewards,     dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones,       dtype=np.float32),
            indices,
            np.array(weights,     dtype=np.float32),
        )

    def update_priorities(self, indices, td_errors):
        """Call after each learning step with |TD-error| for sampled batch."""
        for idx, td_err in zip(indices, td_errors):
            self._priorities[idx] = abs(float(td_err)) + self.epsilon

    # ── Utility ──────────────────────────────────────────────────────────

    def __len__(self):
        return len(self._buffer)

    @property
    def beta(self):
        return min(1.0, self.beta_start + self._frame * (1.0 - self.beta_start) / self.beta_frames)
