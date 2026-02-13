"""
Q-learning agent implementation for CartPole-v1 control problem.
Solves the environment through state discretization and tabular value learning.
"""

import numpy as np
import pickle
import matplotlib.pyplot as plt
from collections import deque
import gymnasium as gym


class QLearningAgent:
    """
    Tabular Q-learning agent with continuous state discretization.
    Learns optimal control policy through value iteration.
    """

    def __init__(self, n_bins=10):
        """
        Initialize the Q-learning agent.

        Args:
            n_bins: Number of bins for discretizing continuous state space
        """
        self.env = gym.make("CartPole-v1")
        self.n_bins = n_bins

        # State bounds for CartPole
        self.state_bounds = [
            (-2.4, 2.4),  # Cart position
            (-3.0, 3.0),  # Cart velocity
            (-0.21, 0.21),  # Pole angle
            (-2.0, 2.0),  # Pole angular velocity
        ]

        # Q-table shape: (n_bins, n_bins, n_bins, n_bins, 2 actions)
        self.q_table = np.zeros((n_bins, n_bins, n_bins, n_bins, 2))

        # Hyperparameters - proven stable values for CartPole-v1
        self.learning_rate = 0.1  # Stable learning rate
        self.discount_factor = 0.99  # Standard future reward weight
        self.epsilon_start = 1.0
        self.epsilon_end = 0.005  # Low but not too extreme
        self.epsilon_decay = 0.99  # Moderate decay (industry standard)
        self.epsilon = self.epsilon_start

        # Training tracking
        self.episode_rewards = []

    def discretize_state(self, state):
        """
        Convert continuous state to discrete bins.

        Args:
            state: Continuous state from environment

        Returns:
            Tuple of discrete indices (s1, s2, s3, s4)
        """
        discrete_state = []
        for i, (value, (lower, upper)) in enumerate(zip(state, self.state_bounds)):
            # Clamp value to bounds
            value = np.clip(value, lower, upper)
            # Normalize to [0, 1]
            normalized = (value - lower) / (upper - lower)
            # Discretize to bin index
            bin_index = int(normalized * (self.n_bins - 1))
            discrete_state.append(bin_index)

        return tuple(discrete_state)

    def get_action(self, state, training=True):
        """
        Select action using epsilon-greedy policy.

        Args:
            state: Discrete state (tuple of indices)
            training: If True, use exploration; if False, use exploitation

        Returns:
            Action (0 or 1)
        """
        if training and np.random.random() < self.epsilon:
            return self.env.action_space.sample()
        else:
            q_values = self.q_table[state]
            return np.argmax(q_values)

    def update_q_table(self, state, action, reward, next_state, done):
        """
        Update Q-table using Q-learning update rule.

        Args:
            state: Current discrete state
            action: Action taken
            reward: Reward received
            next_state: Next discrete state
            done: Whether episode is finished
        """
        if done:
            target = reward
        else:
            max_next_q = np.max(self.q_table[next_state])
            target = reward + self.discount_factor * max_next_q

        current_q = self.q_table[state][action]
        new_q = current_q + self.learning_rate * (target - current_q)
        self.q_table[state][action] = new_q

    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def train(self, max_episodes=5000, target_reward=195):
        """
        Train the Q-learning agent.

        Args:
            max_episodes: Maximum number of episodes to train
            target_reward: Target average reward for stopping
        """
        print(f"Initializing training: CartPole-v1")
        print(f"Configuration: α={self.learning_rate}, γ={self.discount_factor}")
        print(
            f"State space: {self.n_bins} bins per dimension ({self.n_bins**4} total states)"
        )
        print(f"Success threshold: {target_reward} average reward\n")

        recent_rewards = deque(maxlen=100)

        for episode in range(max_episodes):
            state, _ = self.env.reset()
            state = self.discretize_state(state)
            episode_reward = 0
            done = False

            while not done:
                action = self.get_action(state, training=True)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated

                next_state = self.discretize_state(next_state)
                self.update_q_table(state, action, reward, next_state, done)

                state = next_state
                episode_reward += reward

            self.episode_rewards.append(episode_reward)
            recent_rewards.append(episode_reward)
            self.decay_epsilon()

            # Report performance metrics
            if (episode + 1) % 100 == 0:
                avg_reward = np.mean(recent_rewards)
                print(
                    f"[Episode {episode + 1}/{max_episodes}] "
                    f"Avg Reward: {avg_reward:.2f} | "
                    f"Exploration Rate: {self.epsilon:.4f}"
                )

                # Convergence check
                if avg_reward >= target_reward:
                    print(f"\n✓ Training converged to {avg_reward:.2f} average reward")
                    print(f"  Iteration: {episode + 1}")
                    return True

        final_avg = np.mean(recent_rewards)
        print(f"\nTraining completed. Final average reward: {final_avg:.2f}")
        return final_avg >= target_reward

    def save(self, filepath="q_table.pkl"):
        """Save Q-table to file."""
        with open(filepath, "wb") as f:
            pickle.dump(self.q_table, f)
        print(f"Q-table saved to {filepath}")

    def plot_learning_curve(self, filepath="learning_curve.png"):
        """Plot and save learning curve."""
        plt.figure(figsize=(12, 6))

        # Plot raw episode rewards
        plt.plot(self.episode_rewards, alpha=0.5, label="Episode Reward", linewidth=1)

        # Plot moving average (100 episodes)
        moving_avg = np.convolve(self.episode_rewards, np.ones(100) / 100, mode="valid")
        plt.plot(
            range(99, len(self.episode_rewards)),
            moving_avg,
            label="Moving Average (100 episodes)",
            linewidth=2,
            color="orange",
        )

        # Add target line
        plt.axhline(
            y=195, color="green", linestyle="--", label="Target (195)", linewidth=2
        )

        plt.xlabel("Episode", fontsize=12)
        plt.ylabel("Total Reward", fontsize=12)
        plt.title(
            "CartPole-v1: Q-Learning Training Progress", fontsize=14, fontweight="bold"
        )
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(filepath, dpi=300)
        print(f"Learning curve saved to {filepath}")
        plt.close()


def main():
    """Execute training pipeline: train, serialize, visualize."""
    # Initialize agent with conservative discretization
    agent = QLearningAgent(n_bins=10)

    # Conduct extended training with extended episode limit
    agent.train(max_episodes=50000, target_reward=195)

    # Persist learned policy
    agent.save("q_table.pkl")
    agent.plot_learning_curve("learning_curve.png")

    # Report statistics
    print(f"\nResults Summary:")
    print(f"  Episodes conducted: {len(agent.episode_rewards)}")
    print(f"  Peak episode reward: {max(agent.episode_rewards)}")


if __name__ == "__main__":
    main()
