"""
state_encoder.py
Encodes raw SUMO observations into fixed-length tensors for RL policy input.
Handles local intersection state + neighbor information from GNN.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Any
from collections import deque


class StateEncoder:
    """
    Encodes SUMO traffic state into fixed-length tensors.

    Handles:
    - Local intersection observations
    - Neighbor embeddings from GNN
    - Temporal context (optional frame stacking)
    - Normalization and feature engineering
    """

    def __init__(self,
                 num_lanes_per_approach: int = 4,
                 max_queue_length: float = 50.0,
                 max_waiting_time: float = 300.0,  # 5 minutes
                 neighbor_embedding_dim: int = 32,
                 use_frame_stacking: bool = False,
                 frame_stack_size: int = 4):
        """
        Args:
            num_lanes_per_approach: Expected number of lanes per approach
            max_queue_length: Normalization factor for queue lengths
            max_waiting_time: Normalization factor for waiting times
            neighbor_embedding_dim: Dimension of neighbor embeddings
            use_frame_stacking: Whether to stack multiple time frames
            frame_stack_size: Number of frames to stack
        """
        self.num_lanes_per_approach = num_lanes_per_approach
        self.max_queue_length = max_queue_length
        self.max_waiting_time = max_waiting_time
        self.neighbor_embedding_dim = neighbor_embedding_dim
        self.use_frame_stacking = use_frame_stacking
        self.frame_stack_size = frame_stack_size

        # Frame stacking buffer
        if self.use_frame_stacking:
            self.frame_buffer = deque(maxlen=frame_stack_size)

        # Calculate fixed output dimensions
        self.local_state_dim = self._calculate_local_state_dim()
        self.total_state_dim = self.local_state_dim + self.neighbor_embedding_dim

        if self.use_frame_stacking:
            self.total_state_dim *= self.frame_stack_size

    def _calculate_local_state_dim(self) -> int:
        """Calculate dimension of local intersection state."""
        # Queue lengths: one per lane (normalized)
        queue_dim = self.num_lanes_per_approach

        # Waiting times: one per lane (normalized)
        waiting_dim = self.num_lanes_per_approach

        # Vehicle counts: one per approach
        vehicle_count_dim = 4  # N, S, E, W approaches

        # Current phase: one-hot encoded (assume max 8 phases)
        phase_dim = 8

        # Phase timer: normalized remaining time in current phase
        timer_dim = 1

        return queue_dim + waiting_dim + vehicle_count_dim + phase_dim + timer_dim

    def encode_state(self,
                    raw_observation: Dict[str, Any],
                    neighbor_embeddings: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Encode raw SUMO observation into fixed-length tensor.

        Args:
            raw_observation: Raw dict from SUMO environment
            neighbor_embeddings: GNN embeddings for neighboring intersections

        Returns:
            Fixed-length numpy array ready for policy input
        """
        # Encode local intersection state
        local_state = self._encode_local_state(raw_observation)

        # Handle neighbor embeddings
        if neighbor_embeddings is None:
            neighbor_embeddings = np.zeros(self.neighbor_embedding_dim, dtype=np.float32)
        elif neighbor_embeddings.shape[0] != self.neighbor_embedding_dim:
            # Truncate or pad to expected dimension
            if neighbor_embeddings.shape[0] > self.neighbor_embedding_dim:
                neighbor_embeddings = neighbor_embeddings[:self.neighbor_embedding_dim]
            else:
                padding = np.zeros(self.neighbor_embedding_dim - neighbor_embeddings.shape[0])
                neighbor_embeddings = np.concatenate([neighbor_embeddings, padding])

        # Combine local state and neighbor embeddings
        combined_state = np.concatenate([local_state, neighbor_embeddings])

        # Handle frame stacking
        if self.use_frame_stacking:
            if not hasattr(self, 'frame_buffer') or len(self.frame_buffer) == 0:
                # Initialize with current state
                for _ in range(self.frame_stack_size):
                    self.frame_buffer.append(combined_state)
            else:
                self.frame_buffer.append(combined_state)

            # Stack frames
            stacked_state = np.concatenate(list(self.frame_buffer))
            return stacked_state

        return combined_state

    def _encode_local_state(self, observation: Dict[str, Any]) -> np.ndarray:
        """Encode local intersection state into fixed-length vector."""
        state_components = []

        # 1. Queue lengths (normalized)
        queue_lengths = observation.get('queue_lengths', [])
        if isinstance(queue_lengths, list):
            queue_lengths = np.array(queue_lengths, dtype=np.float32)

        # Normalize and pad/truncate to expected number of lanes
        normalized_queues = queue_lengths / self.max_queue_length
        if len(normalized_queues) > self.num_lanes_per_approach:
            normalized_queues = normalized_queues[:self.num_lanes_per_approach]
        elif len(normalized_queues) < self.num_lanes_per_approach:
            padding = np.zeros(self.num_lanes_per_approach - len(normalized_queues))
            normalized_queues = np.concatenate([normalized_queues, padding])

        state_components.append(normalized_queues)

        # 2. Waiting times (normalized)
        waiting_times = observation.get('waiting_times', [])
        if isinstance(waiting_times, list):
            waiting_times = np.array(waiting_times, dtype=np.float32)

        normalized_waiting = waiting_times / self.max_waiting_time
        if len(normalized_waiting) > self.num_lanes_per_approach:
            normalized_waiting = normalized_waiting[:self.num_lanes_per_approach]
        elif len(normalized_waiting) < self.num_lanes_per_approach:
            padding = np.zeros(self.num_lanes_per_approach - len(normalized_waiting))
            normalized_waiting = np.concatenate([normalized_waiting, padding])

        state_components.append(normalized_waiting)

        # 3. Vehicle counts per approach (normalized by typical values)
        vehicle_counts = observation.get('vehicle_counts', [0, 0, 0, 0])
        if isinstance(vehicle_counts, list):
            vehicle_counts = np.array(vehicle_counts, dtype=np.float32)

        # Normalize by typical approach capacity (20 vehicles)
        normalized_counts = vehicle_counts / 20.0

        # Ensure exactly 4 approaches
        if len(normalized_counts) != 4:
            if len(normalized_counts) > 4:
                normalized_counts = normalized_counts[:4]
            else:
                padding = np.zeros(4 - len(normalized_counts))
                normalized_counts = np.concatenate([normalized_counts, padding])

        state_components.append(normalized_counts)

        # 4. Current phase (one-hot encoded)
        current_phase = observation.get('current_phase', 0)
        phase_onehot = np.zeros(8, dtype=np.float32)  # Max 8 phases
        if 0 <= current_phase < 8:
            phase_onehot[current_phase] = 1.0

        state_components.append(phase_onehot)

        # 5. Phase timer (normalized remaining time)
        phase_time_remaining = observation.get('phase_time_remaining', 0.0)
        max_phase_time = observation.get('max_phase_time', 60.0)  # Assume 60s max
        normalized_timer = phase_time_remaining / max_phase_time
        normalized_timer = np.clip(normalized_timer, 0.0, 1.0)

        state_components.append(np.array([normalized_timer], dtype=np.float32))

        # Concatenate all components
        local_state = np.concatenate(state_components)

        # Ensure correct dimension
        if len(local_state) != self.local_state_dim:
            # Pad or truncate if necessary
            if len(local_state) > self.local_state_dim:
                local_state = local_state[:self.local_state_dim]
            else:
                padding = np.zeros(self.local_state_dim - len(local_state))
                local_state = np.concatenate([local_state, padding])

        return local_state

    def reset_frame_buffer(self):
        """Reset frame stacking buffer (call at episode start)."""
        if self.use_frame_stacking:
            self.frame_buffer.clear()

    def get_state_dim(self) -> int:
        """Get total state dimension after encoding."""
        return self.total_state_dim

    def get_local_state_dim(self) -> int:
        """Get local state dimension."""
        return self.local_state_dim

    def get_neighbor_embedding_dim(self) -> int:
        """Get neighbor embedding dimension."""
        return self.neighbor_embedding_dim

    def __repr__(self) -> str:
        return (f"StateEncoder("
                f"local_state_dim={self.local_state_dim}, "
                f"neighbor_embedding_dim={self.neighbor_embedding_dim}, "
                f"total_state_dim={self.total_state_dim}, "
                f"frame_stacking={self.use_frame_stacking})")


class TemporalStateEncoder(StateEncoder):
    """State encoder with GRU for temporal modeling instead of frame stacking."""

    def __init__(self, *args, hidden_dim: int = 64, **kwargs):
        super().__init__(*args, **kwargs)
        self.hidden_dim = hidden_dim
        self.gru = nn.GRU(
            input_size=self.local_state_dim + self.neighbor_embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )
        self.temporal_state_dim = hidden_dim
        self.total_state_dim = hidden_dim

        # Hidden state buffer
        self.hidden_state = None

    def encode_state(self,
                    raw_observation: Dict[str, Any],
                    neighbor_embeddings: Optional[np.ndarray] = None) -> np.ndarray:
        """Encode with GRU temporal modeling."""
        # Get current state
        current_state = super().encode_state(raw_observation, neighbor_embeddings)

        # Reshape for GRU (batch_size=1, seq_len=1, input_size)
        state_tensor = torch.FloatTensor(current_state).unsqueeze(0).unsqueeze(0)

        # Initialize hidden state if needed
        if self.hidden_state is None:
            self.hidden_state = torch.zeros(1, 1, self.hidden_dim)

        # Forward pass through GRU
        output, self.hidden_state = self.gru(state_tensor, self.hidden_state)

        # Return the output (last hidden state)
        return output.squeeze().detach().numpy()

    def reset_hidden_state(self):
        """Reset GRU hidden state (call at episode start)."""
        self.hidden_state = None

    def reset_frame_buffer(self):
        """Override to reset hidden state."""
        self.reset_hidden_state()