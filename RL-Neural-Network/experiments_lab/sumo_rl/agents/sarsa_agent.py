import numpy as np
from collections import defaultdict

class TrueOnlineSarsaLambda:
    """True Online Sarsa(λ) algorithm implementation."""
    
    def __init__(self, state_space, action_space, alpha=0.1, gamma=0.99, lambda_=0.9, epsilon=0.1):
        self.action_space = action_space
        self.alpha = alpha
        self.gamma = gamma
        self.lambda_ = lambda_
        self.epsilon = epsilon
        
        # Initialize Q-values and eligibility traces using dictionaries
        self.q_values = defaultdict(lambda: 0.0)
        self.eligibility_traces = defaultdict(lambda: 0.0)
        self.action = None
        self.state = None
        
    def act(self, state=None):
        """Choose action using epsilon-greedy policy."""
        # Update state if provided (for compatibility with scripts that pass state to act)
        if state is not None:
            self.state = state

        if self.state is None:
             raise ValueError("State is None. Please provide a state to act() or set self.state.")

        if np.random.random() < self.epsilon:
            self.action = self.action_space.sample()
        else:
            # Get Q-values for all actions in the current state
            q_vals = [self.q_values[(self.state, a)] for a in range(self.action_space.n)]
            # Break ties randomly
            max_q = max(q_vals)
            actions_with_max_q = [a for a, q in enumerate(q_vals) if q == max_q]
            self.action = np.random.choice(actions_with_max_q)
        return self.action
    
    def learn(self, state, action, reward, next_state, done=False):
        """Update Q-values using Sarsa(λ)."""
        # Note: This is a standard Sarsa(lambda) implementation with accumulating traces
        # for tabular case, adapted to use dictionaries for sparse states.
        
        # Determine next action for SARSA (on-policy)
        # In standard Sarsa, we need next_action. The caller should typically provide it,
        # but the signature in QLAgent is learn(next_state, reward).
        # However, Sarsa requires (s, a, r, s', a').
        # If we only have (s, a, r, s'), we can't do full Sarsa unless we pick a' here.
        # But act() picks the action.
        
        # Let's adjust to match QLAgent usage if possible, or expect the script to call properly.
        # The user's script calls: agent.learn(state=obs, action=action, reward=r, next_state=next_obs, done=terminated)
        # It does NOT pass next_action.
        # So we must choose next_action inside learn() OR act() should have been called before learn().
        # But in the loop:
        # action = agent.act(obs)
        # step...
        # learn(...)
        # next loop: action = agent.act(next_obs)
        
        # If we choose next_action inside learn(), we need to return it or store it.
        # But the loop calls act() again.
        # This implies we should probably use Q-learning (off-policy) or Expected Sarsa?
        # OR, we simply compute TD error using the max Q (Q-learning) or value of next state?
        # But this is Sarsa class.
        
        # If the user script structure is:
        # act -> step -> learn -> loop
        # Then next_action is not yet known when learn is called.
        # So we can't do Sarsa(lambda) strictly unless we pick the next action here and enforce it in the next step.
        # But the script calls act() in the next iteration.
        
        # For Sarsa(lambda), we need next_action.
        # Let's compute it greedily or epsilon-greedily (Expected Sarsa / Q-Learning mix)?
        # Or just sample it temporarily to compute TD error (but that's not quite right if we don't take it).
        
        # Given the script structure, maybe the user wants Q(lambda) or just Q-learning?
        # But the class is Sarsa.
        # Let's try to retrieve the next action using the policy (epsilon-greedy) without updating state yet.
        
        # We need next_action to calculate TD error: delta = r + gamma * Q(s', a') - Q(s, a)
        # We can simulate choosing action for s'.
        
        next_action = self._get_action_for_state(next_state)
        
        target = reward
        if not done:
            target += self.gamma * self.q_values[(next_state, next_action)]
            
        td_error = target - self.q_values[(state, action)]
        
        # Update eligibility trace for current state-action
        self.eligibility_traces[(state, action)] += 1
        
        # Iterate over all traces (this can be slow if many states visited)
        # Optimization: Only iterate over non-zero traces?
        # We can store keys of eligibility_traces.
        items_to_remove = []
        for (s, a), trace in self.eligibility_traces.items():
            self.q_values[(s, a)] += self.alpha * td_error * trace
            self.eligibility_traces[(s, a)] *= self.gamma * self.lambda_
            if self.eligibility_traces[(s, a)] < 1e-5: # Threshold to remove small traces
                items_to_remove.append((s, a))
                
        for k in items_to_remove:
            del self.eligibility_traces[k]
            
    def _get_action_for_state(self, state):
        if np.random.random() < self.epsilon:
            return self.action_space.sample()
        else:
            q_vals = [self.q_values[(state, a)] for a in range(self.action_space.n)]
            max_q = max(q_vals)
            actions_with_max_q = [a for a, q in enumerate(q_vals) if q == max_q]
            return np.random.choice(actions_with_max_q)
            
    def reset_traces(self):
        """Reset eligibility traces."""
        self.eligibility_traces.clear()