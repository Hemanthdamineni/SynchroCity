"""
graph_builder.py
Builds graph representation of intersection connectivity for GNN-based spatial reasoning.
"""

import networkx as nx
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import sumolib


class IntersectionGraphBuilder:
    """Builds and manages the intersection connectivity graph for GNN message passing."""

    def __init__(self, net_file: str, k_hops: int = 2):
        """
        Args:
            net_file: Path to SUMO network file (.net.xml)
            k_hops: Number of hops for neighbor inclusion in GNN
        """
        self.net_file = net_file
        self.k_hops = k_hops
        self.net: Optional[sumolib.net.Net] = None
        self.graph: Optional[nx.Graph] = None
        self.node_mapping = {}  # intersection_id -> node_index
        self.reverse_mapping = {}  # node_index -> intersection_id

        self._load_network()
        self._build_graph()

    def _load_network(self):
        """Load SUMO network using sumolib."""
        try:
            self.net = sumolib.net.readNet(self.net_file)
        except Exception as e:
            raise RuntimeError(f"Failed to load network from {self.net_file}: {e}")

    def _build_graph(self):
        """Build NetworkX graph of intersection connectivity."""
        self.graph = nx.Graph()
        
        if self.net is None:
            return

        # Add nodes (intersections/traffic lights)
        tls_ids = []
        for tl in self.net.getTrafficLights():
            tls_ids.append(tl.getID())

        for i, tl_id in enumerate(tls_ids):
            self.graph.add_node(i, tls_id=tl_id)
            self.node_mapping[tl_id] = i
            self.reverse_mapping[i] = tl_id

        # Add edges based on road connectivity
        for i, tl_id1 in enumerate(tls_ids):
            for j, tl_id2 in enumerate(tls_ids):
                if i >= j:  # Avoid duplicate edges
                    continue

                # Check if intersections are connected via roads
                if self._intersections_connected(tl_id1, tl_id2):
                    self.graph.add_edge(i, j)

        # Pre-compute k-hop neighborhoods for efficient GNN computation
        self.neighborhoods = {}
        for node in self.graph.nodes():
            # Get k-hop neighborhood
            neighborhood = set(nx.single_source_shortest_path_length(
                self.graph, node, cutoff=self.k_hops
            ).keys())
            self.neighborhoods[node] = neighborhood

    def _intersections_connected(self, tl_id1: str, tl_id2: str) -> bool:
        """Check if two intersections are connected via roads."""
        if self.net is None:
            return False
            
        # Get all edges controlled by each traffic light
        edges1 = set()
        edges2 = set()

        for tl in self.net.getTrafficLights():
            if tl.getID() == tl_id1:
                for conn in tl.getConnections():
                    edges1.add(conn[0].getID())  # from edge
            elif tl.getID() == tl_id2:
                for conn in tl.getConnections():
                    edges2.add(conn[0].getID())  # from edge

        # Check if any edges are directly connected
        for edge1 in edges1:
            for edge2 in edges2:
                if self._edges_connected(edge1, edge2):
                    return True

        return False

    def _edges_connected(self, edge_id1: str, edge_id2: str) -> bool:
        """Check if two edges are directly connected."""
        if self.net is None:
            return False
            
        try:
            edge1 = self.net.getEdge(edge_id1)
            edge2 = self.net.getEdge(edge_id2)

            # Check if edge1's end connects to edge2's start
            if edge1.getToNode() == edge2.getFromNode():
                return True
            # Check reverse direction
            if edge2.getToNode() == edge1.getFromNode():
                return True

        except:
            pass

        return False

    def get_adjacency_matrix(self) -> np.ndarray:
        """Get adjacency matrix for GNN computation."""
        if self.graph is None:
            return np.zeros((0, 0), dtype=np.float32)
            
        n_nodes = len(self.graph.nodes())
        adj_matrix = np.zeros((n_nodes, n_nodes), dtype=np.float32)

        for i, j in self.graph.edges():
            adj_matrix[i, j] = 1.0
            adj_matrix[j, i] = 1.0  # Undirected graph

        return adj_matrix

    def get_node_features(self, node_idx: int) -> Dict:
        """Get features for a specific node (intersection)."""
        if node_idx not in self.reverse_mapping:
            raise ValueError(f"Invalid node index: {node_idx}")

        tls_id = self.reverse_mapping[node_idx]
        
        # Safe degree access
        degree = 0
        if self.graph is not None:
             degree = self.graph.degree[node_idx] # type: ignore
             
        features = {
            'tls_id': tls_id,
            'node_idx': node_idx,
            'degree': degree,
            'neighborhood_size': len(self.neighborhoods[node_idx])
        }

        return features

    def get_neighborhood_features(self, node_idx: int, max_neighbors: int = 10) -> np.ndarray:
        """Get features for node and its k-hop neighborhood, padded/truncated."""
        neighborhood = list(self.neighborhoods[node_idx])
        if len(neighborhood) > max_neighbors:
            neighborhood = neighborhood[:max_neighbors]
        elif len(neighborhood) < max_neighbors:
            # Pad with -1 (invalid node)
            neighborhood.extend([-1] * (max_neighbors - len(neighborhood)))

        # Create feature matrix (node_idx, degree, neighborhood_size)
        features = []
        for idx in neighborhood:
            if idx == -1:
                features.append([0, 0, 0])  # Padding features
            else:
                node_features = self.get_node_features(idx)
                features.append([
                    idx,
                    node_features['degree'],
                    node_features['neighborhood_size']
                ])

        return np.array(features, dtype=np.float32)

    def get_graph_stats(self) -> Dict:
        """Get statistics about the intersection graph."""
        if self.graph is None:
            return {}
            
        # Safe degree access
        degrees = [d for n, d in self.graph.degree] # type: ignore
        
        return {
            'num_nodes': len(self.graph.nodes()),
            'num_edges': len(self.graph.edges()),
            'avg_degree': np.mean(degrees) if degrees else 0,
            'max_degree': max(degrees) if degrees else 0,
            'connected_components': nx.number_connected_components(self.graph),
            'avg_path_length': nx.average_shortest_path_length(self.graph) if nx.is_connected(self.graph) and len(self.graph) > 0 else float('inf')
        }

    def visualize_graph(self, save_path: Optional[str] = None):
        """Visualize the intersection graph."""
        if self.graph is None:
            print("No graph to visualize")
            return
            
        try:
            import matplotlib.pyplot as plt

            pos = nx.spring_layout(self.graph)
            plt.figure(figsize=(12, 8))
            nx.draw(self.graph, pos, with_labels=True, node_color='lightblue',
                   node_size=500, font_size=8, font_weight='bold')
            plt.title("Intersection Connectivity Graph")

            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"Graph visualization saved to {save_path}")
            else:
                plt.show()

        except ImportError:
            print("matplotlib not available for graph visualization")

    def __len__(self) -> int:
        """Return number of intersections."""
        return len(self.graph.nodes()) if self.graph is not None else 0

    def __getitem__(self, idx: int) -> str:
        """Get intersection ID by index."""
        return self.reverse_mapping[idx]