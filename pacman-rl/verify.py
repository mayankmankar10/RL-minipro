"""Quick verification that all project modules work correctly (v2)."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

print("--- Phase 1 & 2: Environment (v2 - 243D state) ---")
from env.pacman_env import PacManEnv, STATE_SIZE
env = PacManEnv(n_ghosts=2)
env.n_active_ghosts = 1
s = env.reset()
print("  state shape:", s.shape, " dtype:", s.dtype, " STATE_SIZE const:", STATE_SIZE)
s2, r, done, info = env.step(0)
print("  step: reward=" + str(r) + "  done=" + str(done) + "  score=" + str(info["score"]))

# Test curriculum switch
env.n_active_ghosts = 2
s3 = env.reset()
print("  2-ghost state shape:", s3.shape)

print()
print("--- Phase 4: Prioritized Replay Buffer ---")
from utils.replay_buffer import PrioritizedReplayBuffer
buf = PrioritizedReplayBuffer(capacity=10000)
for i in range(200):
    buf.push(s, i % 4, float(i), s2, False)
states, actions, rewards, ns, dones, idxs, weights = buf.sample(64)
print("  buffer size=" + str(len(buf)))
print("  sample states.shape=" + str(states.shape))
print("  IS weights min=" + str(round(float(weights.min()), 4)) + "  max=" + str(round(float(weights.max()), 4)))
# Update priorities
import numpy as np
buf.update_priorities(idxs, np.abs(rewards[:len(idxs)]))
print("  update_priorities ok")

print()
print("--- Phase 3 & 4: Dueling DDQN Agent ---")
from agent.dqn_agent import DQNAgent
agent = DQNAgent(state_size=STATE_SIZE)
action = agent.act(s)
print("  act() -> action=" + str(action) + "  epsilon=" + str(round(agent.epsilon, 4)))
for i in range(200):
    agent.store(s, i % 4, float(i - 100), s2, (i == 199))
result = agent.learn()
loss, td_err = result
print("  learn() -> loss=" + str(round(loss, 6)) + "  td_err=" + str(round(td_err, 6)))
agent.decay_epsilon()
print("  epsilon after decay=" + str(round(agent.epsilon, 6)))
agent.step_scheduler()
print("  LR scheduler step ok")

print()
print("=== ALL v2 CHECKS PASSED — READY FOR UPGRADED TRAINING ===")
