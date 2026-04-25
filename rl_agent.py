import numpy as np

class RLAgent:
    """
    Reinforcement Learning Hook (Q-Learning / Contextual Bandit)
    Learns the best tuning parameter (beta) for the dispatch risk penalty.
    State: Time of day (Rush hour vs Normal)
    Actions: Various values for beta
    Reward: Reduction in Uncovered Risk Score
    """
    def __init__(self, actions=[50, 200, 500, 1000], epsilon=0.2, alpha=0.1):
        self.actions = actions
        self.epsilon = epsilon
        self.alpha = alpha
        # Q-table: state (is_rush_hour: 0 or 1) -> action config
        self.q_table = np.zeros((2, len(actions)))
        self.last_state = None
        self.last_action_idx = None
        self.last_risk = None
        
    def get_action(self, current_hour, current_risk_score):
        """
        Observes the current risk, calculates the reward for the previous action,
        and selects a new beta to use.
        """
        is_rush_hour = (8 <= current_hour <= 10) or (17 <= current_hour <= 20)
        state = 1 if is_rush_hour else 0
        
        # 1. Update Q-Table based on reward
        if self.last_state is not None and self.last_risk is not None:
            # Reward is positive if risk went down (better coverage), negative if it went up
            reward = self.last_risk - current_risk_score
            
            old_q = self.q_table[self.last_state, self.last_action_idx]
            self.q_table[self.last_state, self.last_action_idx] = old_q + self.alpha * (reward - old_q)
            
        # 2. Select new action (Epsilon-Greedy approach)
        if np.random.rand() < self.epsilon:
            # Explore
            action_idx = np.random.choice(len(self.actions))
        else:
            # Exploit best known action for this state
            action_idx = np.argmax(self.q_table[state])
            
        # Remember state for next reward update
        self.last_state = state
        self.last_action_idx = action_idx
        self.last_risk = current_risk_score
        
        selected_beta = self.actions[action_idx]
        return selected_beta, self.q_table
