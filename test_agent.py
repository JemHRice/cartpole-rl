"""
CartPole-v1 policy evaluation and visualization.
Loads trained Q-table and conducts inference.
"""

import numpy as np
import pickle
import gymnasium as gym


class TestAgent:
    """
    Policy evaluator: loads trained Q-table and executes learned policy.
    Produces performance metrics and visual trajectory output.
    """

    def __init__(self, q_table_path="q_table.pkl", n_bins=10):
        """
        Initialize test agent.

        Args:
            q_table_path: Path to saved Q-table
            n_bins: Number of bins used in training
        """
        self.env = gym.make("CartPole-v1", render_mode="human")
        self.n_bins = n_bins

        # Load Q-table
        with open(q_table_path, "rb") as f:
            self.q_table = pickle.load(f)
        print(f"Loaded Q-table from {q_table_path}")

        # State bounds for CartPole (must match training)
        self.state_bounds = [
            (-2.4, 2.4),  # Cart position
            (-3.0, 3.0),  # Cart velocity
            (-0.21, 0.21),  # Pole angle
            (-2.0, 2.0),  # Pole angular velocity
        ]

    def discretize_state(self, state):
        """Convert continuous state to discrete bins."""
        discrete_state = []
        for i, (value, (lower, upper)) in enumerate(zip(state, self.state_bounds)):
            value = np.clip(value, lower, upper)
            normalized = (value - lower) / (upper - lower)
            bin_index = int(normalized * (self.n_bins - 1))
            discrete_state.append(bin_index)
        return tuple(discrete_state)

    def test(self, num_episodes=5):
        """
        Execute inference on trained policy.

        Args:
            num_episodes: Number of test episodes to conduct
        """
        print(f"\nEvaluating policy over {num_episodes} episodes...")
        print("=" * 50)

        episode_rewards = []

        for episode in range(num_episodes):
            state, _ = self.env.reset()
            state = self.discretize_state(state)
            episode_reward = 0
            done = False

            while not done:
                # Pure exploitation - greedy policy
                action = np.argmax(self.q_table[state])
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated

                state = self.discretize_state(next_state)
                episode_reward += reward

            episode_rewards.append(episode_reward)
            print(f"Episode {episode + 1}: Reward = {episode_reward}")

        avg_reward = np.mean(episode_rewards)
        print("=" * 50)
        print(f"\nPerformance Metrics:")
        print(f"  Episodes evaluated: {num_episodes}")
        print(f"  Mean reward: {avg_reward:.2f}")
        print(f"  Peak reward: {max(episode_rewards)}")
        print(f"  Minimum reward: {min(episode_rewards)}")

        self.env.close()


def main():
    """Initialize and execute policy evaluation."""
    agent = TestAgent(q_table_path="q_table.pkl", n_bins=10)
    agent.test(num_episodes=5)


if __name__ == "__main__":
    main()
