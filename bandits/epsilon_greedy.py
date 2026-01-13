"""
Epsilon-Greedy Multi-Armed Bandit Algorithm
Classic exploration-exploitation algorithm for strategy selection
"""

import numpy as np
from typing import List, Dict
import random


class EpsilonGreedy:
    """
    Epsilon-Greedy Algorithm for Multi-Armed Bandit
    
    With probability epsilon, explore by selecting random arm
    With probability (1-epsilon), exploit by selecting best arm
    """
    
    def __init__(self, n_arms: int, epsilon: float = 0.1, initial_value: float = 0.0):
        """
        Initialize Epsilon-Greedy bandit
        
        Args:
            n_arms: Number of arms (strategies)
            epsilon: Exploration rate (0 to 1)
            initial_value: Initial Q-value estimate for all arms
        """
        self.n_arms = n_arms
        self.epsilon = epsilon
        self.initial_value = initial_value
        
        # Q-values: estimated reward for each arm
        self.Q = np.ones(n_arms) * initial_value
        
        # Counts: number of times each arm was selected
        self.N = np.zeros(n_arms)
        
        # History tracking
        self.action_history = []
        self.reward_history = []
        self.q_history = []
        
    def select_arm(self) -> tuple:
        """
        Select an arm using epsilon-greedy policy
        
        Returns:
            Tuple of (arm_index, selection_type)
            selection_type: 'explore' or 'exploit'
        """
        # Epsilon-greedy selection
        if random.random() < self.epsilon:
            # Explore: random arm
            arm = random.randint(0, self.n_arms - 1)
            selection_type = 'explore'
        else:
            # Exploit: best arm (break ties randomly)
            max_q = np.max(self.Q)
            best_arms = np.where(self.Q == max_q)[0]
            arm = np.random.choice(best_arms)
            selection_type = 'exploit'
        
        return arm, selection_type
    
    def update(self, arm: int, reward: float):
        """
        Update Q-value based on received reward
        
        Args:
            arm: Index of selected arm
            reward: Reward received
        """
        # Increment count
        self.N[arm] += 1
        
        # Update Q-value using incremental average
        # Q_new = Q_old + (1/N) * (reward - Q_old)
        self.Q[arm] = self.Q[arm] + (1.0 / self.N[arm]) * (reward - self.Q[arm])
        
        # Record history
        self.action_history.append(arm)
        self.reward_history.append(reward)
        self.q_history.append(self.Q.copy())
    
    def get_stats(self) -> Dict:
        """
        Get statistics about the bandit's performance
        
        Returns:
            Dictionary with performance metrics
        """
        stats = {
            'total_rounds': len(self.action_history),
            'q_values': self.Q.tolist(),
            'arm_counts': self.N.tolist(),
            'arm_percentages': (self.N / max(sum(self.N), 1) * 100).tolist(),
            'total_reward': sum(self.reward_history),
            'avg_reward': np.mean(self.reward_history) if self.reward_history else 0,
            'epsilon': self.epsilon
        }
        
        # Calculate regret (if optimal arm is known)
        if self.reward_history:
            optimal_q = np.max(self.Q)
            regret = sum(optimal_q - self.Q[arm] for arm in self.action_history)
            stats['total_regret'] = regret
            stats['avg_regret'] = regret / len(self.action_history)
        
        return stats
    
    def reset(self):
        """Reset the bandit to initial state"""
        self.Q = np.ones(self.n_arms) * self.initial_value
        self.N = np.zeros(self.n_arms)
        self.action_history = []
        self.reward_history = []
        self.q_history = []
    
    def __str__(self):
        return f"EpsilonGreedy(ε={self.epsilon}, arms={self.n_arms})"


class DecayingEpsilonGreedy(EpsilonGreedy):
    """
    Epsilon-Greedy with decaying exploration rate
    Epsilon decreases over time to favor exploitation
    """
    
    def __init__(self, n_arms: int, epsilon_start: float = 1.0, 
                 epsilon_end: float = 0.01, decay_rate: float = 0.995):
        """
        Initialize Decaying Epsilon-Greedy
        
        Args:
            n_arms: Number of arms
            epsilon_start: Initial exploration rate
            epsilon_end: Minimum exploration rate
            decay_rate: Decay factor per step
        """
        super().__init__(n_arms, epsilon=epsilon_start)
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.decay_rate = decay_rate
        self.current_epsilon = epsilon_start
        
    def select_arm(self) -> tuple:
        """Select arm and decay epsilon"""
        # Update epsilon for this selection
        self.epsilon = self.current_epsilon
        arm, selection_type = super().select_arm()
        
        # Decay epsilon
        self.current_epsilon = max(
            self.epsilon_end,
            self.current_epsilon * self.decay_rate
        )
        
        return arm, selection_type
    
    def reset(self):
        """Reset including epsilon"""
        super().reset()
        self.current_epsilon = self.epsilon_start


if __name__ == "__main__":
    # Test the epsilon-greedy bandit
    print("Testing Epsilon-Greedy Bandit")
    print("=" * 50)
    
    # Create bandit with 3 arms
    bandit = EpsilonGreedy(n_arms=3, epsilon=0.1)
    
    # Simulate some rounds
    true_rewards = [0.02, 0.01, 0.015]  # Arm 0 is best
    
    for round in range(100):
        arm = bandit.select_arm()
        reward = true_rewards[arm] + np.random.normal(0, 0.005)  # Add noise
        bandit.update(arm, reward)
    
    stats = bandit.get_stats()
    print(f"\nAfter {stats['total_rounds']} rounds:")
    print(f"Q-values: {[f'{q:.4f}' for q in stats['q_values']]}")
    print(f"Arm selections: {stats['arm_counts']}")
    print(f"Arm percentages: {[f'{p:.1f}%' for p in stats['arm_percentages']]}")
    print(f"Total reward: {stats['total_reward']:.4f}")
    print(f"Avg reward: {stats['avg_reward']:.4f}")
