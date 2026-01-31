"""
reward_local.py
Computes local rewards for signal efficiency and stability.
Dense, per-step rewards focused on intersection-level performance.
"""

import numpy as np
from typing import Dict, Any, Tuple


class LocalRewardCalculator:
    """
    Computes local rewards for individual intersections.

    Focuses on:
    - Queue length minimization
    - Delay reduction
    - Spillback prevention
    - Phase stability
    - Starvation prevention
    """

    def __init__(self,
                 queue_weight: float = 1.0,
                 delay_weight: float = 0.1,
                 spillback_weight: float = 2.0,
                 phase_switch_weight: float = 0.5,
                 starvation_weight: float = 1.0,
                 max_wait_threshold: float = 120.0,  # 2 minutes
                 spillback_threshold: float = 10):   # vehicles
        """
        Args:
            queue_weight: Weight for queue length penalty
            delay_weight: Weight for delay penalty
            spillback_weight: Weight for spillback penalty
            phase_switch_weight: Weight for phase switching penalty
            starvation_weight: Weight for starvation penalty
            max_wait_threshold: Threshold for starvation detection (seconds)
            spillback_threshold: Threshold for spillback detection (vehicles)
        """
        self.queue_weight = queue_weight
        self.delay_weight = delay_weight
        self.spillback_weight = spillback_weight
        self.phase_switch_weight = phase_switch_weight
        self.starvation_weight = starvation_weight
        self.max_wait_threshold = max_wait_threshold
        self.spillback_threshold = spillback_threshold

        # Track previous state for change detection
        self.prev_queue_lengths = None
        self.prev_phase = None
        self.episode_start_time = None

    def reset(self):
        """Reset calculator state at episode start."""
        self.prev_queue_lengths = None
        self.prev_phase = None
        self.episode_start_time = 0.0

    def compute_reward(self,
                      observation: Dict[str, Any],
                      action: int,
                      info: Dict[str, Any]) -> float:
        """
        Compute local reward for current step.

        Args:
            observation: Current observation
            action: Action taken
            info: Additional info from environment

        Returns:
            Reward value (higher is better)
        """
        reward_components = {}

        # 1. Queue length penalty (negative total queue length)
        queue_lengths = np.array(observation.get('queue_lengths', []))
        queue_penalty = -np.sum(queue_lengths) * self.queue_weight
        reward_components['queue_penalty'] = queue_penalty

        # 2. Delay penalty (negative accumulated waiting time)
        waiting_times = np.array(observation.get('waiting_times', []))
        delay_penalty = -np.sum(waiting_times) * self.delay_weight
        reward_components['delay_penalty'] = delay_penalty

        # 3. Spillback prevention
        spillback_penalty = self._compute_spillback_penalty(queue_lengths)
        reward_components['spillback_penalty'] = spillback_penalty

        # 4. Phase stability (penalize frequent switching)
        current_phase = observation.get('current_phase', 0)
        phase_switch_penalty = self._compute_phase_switch_penalty(current_phase)
        reward_components['phase_switch_penalty'] = phase_switch_penalty

        # 5. Starvation prevention (ensure no approach waits too long)
        starvation_penalty = self._compute_starvation_penalty(waiting_times)
        reward_components['starvation_penalty'] = starvation_penalty

        # Update previous state
        self.prev_queue_lengths = queue_lengths.copy()
        self.prev_phase = current_phase

        # Total reward (sum of all components)
        total_reward = sum(reward_components.values())

        # Store components in info for logging
        info['local_reward_components'] = reward_components
        info['local_total_reward'] = total_reward

        return total_reward

    def _compute_spillback_penalty(self, queue_lengths: np.ndarray) -> float:
        """Compute penalty for queue spillback."""
        penalty = 0.0

        # Check for excessive queues on any approach
        for queue_len in queue_lengths:
            if queue_len > self.spillback_threshold:
                excess = queue_len - self.spillback_threshold
                penalty -= excess * self.spillback_weight

        return penalty

    def _compute_phase_switch_penalty(self, current_phase: int) -> float:
        """Compute penalty for phase switching."""
        if self.prev_phase is None:
            return 0.0

        # Penalize phase changes (encourages stability)
        if current_phase != self.prev_phase:
            return -self.phase_switch_weight

        return 0.0

    def _compute_starvation_penalty(self, waiting_times: np.ndarray) -> float:
        """Compute penalty for approach starvation."""
        penalty = 0.0

        # Check each approach for excessive waiting
        for wait_time in waiting_times:
            if wait_time > self.max_wait_threshold:
                excess_wait = wait_time - self.max_wait_threshold
                penalty -= excess_wait * self.starvation_weight

        return penalty

    def get_reward_info(self) -> Dict[str, float]:
        """Get current reward component weights for logging."""
        return {
            'queue_weight': self.queue_weight,
            'delay_weight': self.delay_weight,
            'spillback_weight': self.spillback_weight,
            'phase_switch_weight': self.phase_switch_weight,
            'starvation_weight': self.starvation_weight,
            'max_wait_threshold': self.max_wait_threshold,
            'spillback_threshold': self.spillback_threshold
        }