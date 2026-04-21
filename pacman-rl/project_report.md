# Project Report: Autonomous Pac-Man RL Agent (v5)

## 1. Overview
This project involves the development and optimization of an autonomous Reinforcement Learning (RL) agent capable of playing Pac-Man across diverse environments. Starting from a baseline Dueling DDQN, the agent was upgraded to a "v5" state-of-the-art architecture incorporating several "Rainbow DQN" components to improve generalization, exploration, and performance against complex ghost behaviors.

## 2. Problem Statement
Traditional RL agents often struggle with:
- **Generalization:** Failing when moved to a new map layout.
- **Exploration:** Getting stuck in local optima or repetitive loops.
- **Sparse Rewards:** Difficulty learning when rewards (eating pellets) are far apart.
- **Complex Adversaries:** Handling multiple ghosts with distinct, non-random behaviors.

## 3. Approach
The project adopted a modular and iterative approach:
- **Environment Enhancement:** Building a custom Gymnasium environment with 10 randomized maps and personality-based ghost AI.
- **Architecture Upgrade:** Transitioning from standard Linear layers to NoisyNet for exploration and implementing N-Step returns for better credit assignment.
- **Curriculum Learning:** Using a performance-driven schedule to scale difficulty (ghost count) only after the agent proves mastery of the current level.

## 4. System Architecture
The system is divided into four main modules:
- **`env/pacman_env.py`:** Handles the 15x15 grid logic, 10 map templates, and the 4 ghost personalities (Blinky, Pinky, Inky, Clyde).
- **`agent/dqn_agent.py`:** Contains the Dueling Q-Network with a 1024-512-256 backbone and NoisyLinear layers.
- **`utils/replay_buffer.py`:** Implements Prioritized Experience Replay (PER) to prioritize learning from important transitions.
- **`render.py`:** A Pygame-based visualization tool with a "Smart Loader" capable of handling multiple model architectures.

## 5. Training and Evaluation
- **Training Environment:** Google Colab (T4 GPU) using a self-generating notebook that mirrors local code.
- **Training Scale:** 6,000 episodes with a 5,000-step warm-up phase.
- **Evaluation Metrics:**
    - **Rolling Average Score:** Target > 500-900.
    - **Survival Steps:** Measured to ensure the agent learns to avoid ghosts.
    - **Visual Inspection:** Using `render.py` to ensure smooth, non-oscillatory movement.

## 6. Results
The v5 agent achieved significant improvements over the v4 baseline:
- **Generalization:** Successfully navigates 10 different map layouts without retraining.
- **Loop Prevention:** The Anti-Loop penalty (penalizing more than 3 visits to the same cell) eliminated oscillatory behavior.
- **Exploration:** NoisyNet proved more effective than Epsilon-Greedy, allowing the agent to discover optimal paths faster as noise naturally decays with confidence.

## 7. Challenges Faced
- **Architecture Compatibility:** Upgrading the network width and layer types broke old checkpoints. This was resolved by implementing a "Smart Loader" that auto-detects architecture from the `.pt` file keys.
- **Unicode Errors:** Print statements with Greek symbols (ε, β) caused crashes on some Windows consoles, requiring a fallback to ASCII logging.
- **Training Time:** The increased complexity (4 ghosts + BFS pathfinding + larger network) pushed training times to several hours on a GPU.

## 8. Key Learnings
- **Reward Shaping is Key:** Adding a "distance-to-pellet" bonus provides the agent with "breadcrumbs," significantly speeding up early-stage learning.
- **Curriculum Matters:** Jumping straight to 4 ghosts causes the agent to never learn to explore; scaling based on average score ensures a solid foundation.
- **NoisyNet Advantages:** Removing the manual epsilon-decay hyperparameter simplifies tuning and allows for state-dependent exploration.

## 9. Future Improvements
- **Frame Stacking:** Adding temporal awareness by stacking the last 4 frames as input so the agent can see ghost velocity.
- **Distributional RL:** Implementing C51 to model the distribution of returns rather than just the mean.
- **CNN Backbone:** Moving from a flat 249-D vector to a 2D Convolutional Neural Network for better spatial feature extraction.

## 10. Tech Stack
- **Language:** Python 3.12
- **Deep Learning:** PyTorch
- **Environment:** Gymnasium (OpenAI Gym)
- **Visualization:** Pygame
- **Data Science:** NumPy, Matplotlib
- **Compute:** Google Colab (T4 GPU)

## 11. Conclusion
The Pac-Man RL Agent v5 successfully bridges the gap between basic DQN and modern Rainbow-based architectures. By combining sophisticated reward shaping, a performance-based curriculum, and advanced exploration techniques, the agent demonstrates a robust ability to navigate complex mazes and outmaneuver intelligent adversaries.
