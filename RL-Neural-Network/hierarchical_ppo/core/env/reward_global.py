"""
reward_global.py
Computes global rewards based on Origin-Destination (OD) travel quality.
Sparse, delayed rewards focused on end-to-end trip performance.
"""

import numpy as np
from typing import Dict, List, Any, Optional, Tuple, Union
import networkx as nx


class GlobalRewardCalculator:
    """
    Computes global rewards based on Origin-Destination (OD) travel quality.

    Focuses on:
    - End-to-end travel time minimization
    - Travel time variance (reliability)
    - Network throughput (trip completion)
    - Global traffic flow optimization
    """

    def __init__(self,
                 travel_time_weight: float = 1.0,
                 variance_weight: float = 0.5,
                 completion_weight: float = 2.0,
                 net_file: Optional[str] = None):  # SUMO network file for free-flow computation
        """
        Args:
            travel_time_weight: Weight for travel time penalty
            variance_weight: Weight for travel time variance penalty
            completion_weight: Weight for trip completion bonus
            net_file: SUMO network file path for computing actual free-flow travel times
        """
        self.travel_time_weight = travel_time_weight
        self.variance_weight = variance_weight
        self.completion_weight = completion_weight
        self.net_file = net_file

        # Load SUMO network for free-flow computations
        self.net = None
        self.nx_graph = None
        if net_file:
            try:
                import sumolib
                self.net = sumolib.net.readNet(net_file)
                self.nx_graph = self._build_networkx_graph()
            except Exception as e:
                print(f"Warning: Could not load SUMO network for free-flow computation: {e}")
                self.net = None
                self.nx_graph = None

        # Track trip data
        self.trip_data = {}  # trip_id -> {'start_time': float, 'end_time': float, 'completed': bool, 'origin': str, 'destination': str}
        self.completed_trips = []
        self.episode_start_time = 0.0

    def _build_networkx_graph(self) -> Optional[nx.DiGraph]:
        """
        Build NetworkX graph from SUMO network for shortest path computation.

        Returns:
            NetworkX DiGraph with edges weighted by free-flow travel time
        """
        if not self.net:
            return None

        graph = nx.DiGraph()

        # Add all edges from SUMO network
        for edge in self.net.getEdges():
            edge_id = edge.getID()
            length = edge.getLength()  # in meters
            speed = edge.getSpeed()    # in m/s

            # Calculate free-flow travel time (seconds)
            if speed > 0:
                travel_time = length / speed
            else:
                travel_time = float('inf')  # Untraversable edge

            graph.add_edge(edge_id, edge_id, travel_time=travel_time)

        # Add connections between edges (via junctions)
        for edge in self.net.getEdges():
            from_edge = edge.getID()
            to_node = edge.getToNode()

            # Find all outgoing edges from this node
            for out_edge in to_node.getOutgoing():
                to_edge = out_edge.getID()
                if from_edge != to_edge:  # Avoid self-loops
                    # Travel time is just the edge travel time
                    travel_time = graph[from_edge][from_edge]['travel_time']
                    graph.add_edge(from_edge, to_edge, travel_time=travel_time)

        return graph

    def reset(self):
        """Reset calculator state at episode start."""
        self.trip_data.clear()
        self.completed_trips.clear()
        self.episode_start_time = 0.0

    def update_trip_start(self, trip_id: str, start_time: float, origin_edge: Optional[str] = None, dest_edge: Optional[str] = None):
        """Record when a trip starts."""
        self.trip_data[trip_id] = {
            'start_time': start_time,
            'end_time': None,
            'completed': False,
            'origin': origin_edge,
            'destination': dest_edge
        }

    def update_trip_end(self, trip_id: str, end_time: float):
        """Record when a trip completes."""
        if trip_id in self.trip_data:
            self.trip_data[trip_id]['end_time'] = end_time
            self.trip_data[trip_id]['completed'] = True
            self.completed_trips.append(trip_id)

    def compute_global_reward(self, current_time: float) -> Tuple[float, Dict[str, float]]:
        """
        Compute global reward based on OD performance.

        Args:
            current_time: Current simulation time

        Returns:
            Global reward value
        """
        reward_components = {}

        # 1. Travel time penalty (actual vs free-flow)
        travel_time_penalty = self._compute_travel_time_penalty()
        reward_components['travel_time_penalty'] = travel_time_penalty

        # 2. Travel time variance penalty (reliability)
        variance_penalty = self._compute_variance_penalty()
        reward_components['variance_penalty'] = variance_penalty

        # 3. Trip completion bonus
        completion_bonus = len(self.completed_trips) * self.completion_weight
        reward_components['completion_bonus'] = completion_bonus

        # Total global reward
        total_reward = (travel_time_penalty + variance_penalty + completion_bonus)

        return total_reward, reward_components

    def _compute_travel_time_penalty(self) -> float:
        """Compute penalty based on actual vs free-flow travel times."""
        if not self.completed_trips:
            return 0.0

        total_penalty = 0.0

        for trip_id in self.completed_trips:
            trip = self.trip_data[trip_id]
            actual_time = trip['end_time'] - trip['start_time']

            # Estimate free-flow time (rough approximation)
            # In practice, this would come from SUMO's free-flow travel times
            free_flow_time = self._estimate_free_flow_time(trip_id)

            if free_flow_time > 0:
                time_over_free_flow = actual_time - free_flow_time
                penalty = -time_over_free_flow * self.travel_time_weight
                total_penalty += penalty

        return total_penalty

    def _compute_variance_penalty(self) -> float:
        """Compute penalty for travel time variance (unreliability)."""
        if len(self.completed_trips) < 2:
            return 0.0

        # Calculate travel times for completed trips
        travel_times = []
        for trip_id in self.completed_trips:
            trip = self.trip_data[trip_id]
            travel_time = trip['end_time'] - trip['start_time']
            travel_times.append(travel_time)

        if len(travel_times) > 1:
            # Coefficient of variation (CV = std/mean)
            mean_time = np.mean(travel_times)
            std_time = np.std(travel_times)

            if mean_time > 0:
                cv = std_time / mean_time
                # Penalize high variance (unreliable travel times)
                variance_penalty = -cv * self.variance_weight
                return float(variance_penalty)

        return 0.0

    def _estimate_free_flow_time(self, trip_id: str) -> float:
        """
        Estimate free-flow travel time for a trip using actual SUMO network shortest path.

        Args:
            trip_id: Trip identifier

        Returns:
            Free-flow travel time in seconds, or 0.0 if computation fails
        """
        if trip_id not in self.trip_data or not self.nx_graph:
            return 0.0

        trip = self.trip_data[trip_id]
        origin_edge = trip.get('origin')
        dest_edge = trip.get('destination')

        if not origin_edge or not dest_edge:
            return 0.0

        try:
            # Compute shortest path using actual edge travel times
            path = nx.shortest_path(self.nx_graph, origin_edge, dest_edge, weight='travel_time')

            # Sum travel times along the path
            total_time = 0.0
            for i in range(len(path) - 1):
                edge_time = self.nx_graph[path[i]][path[i+1]]['travel_time']
                total_time += edge_time

            return total_time

        except (nx.NetworkXNoPath, nx.NodeNotFound, KeyError):
            # No path found or edges not in graph
            return 0.0

    def get_trip_statistics(self) -> Dict[str, Any]:
        """Get statistics about completed trips."""
        if not self.completed_trips:
            return {
                'total_trips': 0,
                'completed_trips': 0,
                'completion_rate': 0.0,
                'avg_travel_time': 0.0,
                'travel_time_std': 0.0
            }

        travel_times = []
        for trip_id in self.completed_trips:
            trip = self.trip_data[trip_id]
            travel_time = trip['end_time'] - trip['start_time']
            travel_times.append(travel_time)

        return {
            'total_trips': len(self.trip_data),
            'completed_trips': len(self.completed_trips),
            'completion_rate': len(self.completed_trips) / len(self.trip_data),
            'avg_travel_time': np.mean(travel_times),
            'travel_time_std': np.std(travel_times),
            'min_travel_time': np.min(travel_times),
            'max_travel_time': np.max(travel_times)
        }

    def get_global_reward_info(self) -> Dict[str, float]:
        """Get current global reward component weights for logging."""
        return {
            'travel_time_weight': self.travel_time_weight,
            'variance_weight': self.variance_weight,
            'completion_weight': self.completion_weight,
            'net_file_loaded': self.net is not None
        }