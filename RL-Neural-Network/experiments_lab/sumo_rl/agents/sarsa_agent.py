import numpy as np


class TrueOnlineSarsaLambda:
    """True Online Sarsa(λ) algorithm implementation."""
    
    def __init__(self, num_states, num_actions, alpha=0.1, gamma=0.99, lambda_=0.9, epsilon=0.1):
        self.num_states = num_states
        self.num_actions = num_actions
        self.alpha = alpha
        self.gamma = gamma
        self.lambda_ = lambda_
        self.epsilon = epsilon
        
        # Initialize Q-values and eligibility traces
        self.q_values = np.zeros((num_states, num_actions))
        self.eligibility_traces = np.zeros((num_states, num_actions))
        
    def choose_action(self, state):
        """Choose action using epsilon-greedy policy."""
        if np.random.random() < self.epsilon:
            return np.random.randint(self.num_actions)
        else:
            return np.argmax(self.q_values[state])
    
    def update(self, state, action, reward, next_state, next_action, done=False):
        """Update Q-values using True Online Sarsa(λ)."""
        # Calculate TD error
        if done:
            td_error = reward - self.q_values[state, action]
        else:
            td_error = reward + self.gamma * self.q_values[next_state, next_action] - self.q_values[state, action]
        
        # Update eligibility traces
        self.eligibility_traces[state, action] += 1
        
        # Update Q-values for all state-action pairs
        self.q_values += self.alpha * td_error * self.eligibility_traces
        
        # Decay eligibility traces
        if done:
            self.eligibility_traces.fill(0)
        else:
            self.eligibility_traces *= self.gamma * self.lambda_
    
    def reset_traces(self):
        """Reset eligibility traces."""
        self.eligibility_traces.fill(0)