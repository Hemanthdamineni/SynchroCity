# 🚀 Hierarchical PPO Traffic Control System

A scalable, graph-based reinforcement learning system for multi-agent traffic signal control in city-scale networks, built on top of SUMO-RL.

## 🏗️ System Architecture

### Core Design Principles
- **Multi-agent RL** with parameter sharing across intersections
- **Hierarchical control** with local signal optimization + global travel quality
- **Graph Neural Networks** for spatial reasoning between intersections
- **PPO algorithm** with clipped objective for stable training
- **Modular design** supporting arbitrary city networks

### Key Components

#### 1. **Local Signal Controllers** (Fast, Reactive)
- One PPO agent per intersection (shared parameters)
- Optimizes queue lengths, delays, and signal stability
- Uses GNN to incorporate neighbor information
- Dense, per-step rewards

#### 2. **Global OD Critic** (Slow, Evaluative)
- Evaluates end-to-end travel quality
- Computes delayed rewards based on trip completion, travel time, and reliability
- Uses separate critic network for value estimation

#### 3. **Graph-Based Communication**
- **GNN layers** process intersection connectivity
- **k-hop neighborhoods** capture spatial dependencies
- **Message passing** aggregates neighbor information

## 📦 Installation & Setup

### Prerequisites
```bash
# Install dependencies using pixi (recommended)
pixi install

# Or manually install required packages
pip install torch torchvision stable-baselines3 networkx matplotlib

# SUMO traffic simulator (already installed with SUMO-RL)
# Ensure SUMO_HOME is set
export SUMO_HOME=/path/to/sumo/installation
```

### Quick Setup
```bash
# Navigate to project directory
cd hierarchical_ppo

# Install dependencies
pixi install

# Validate environment setup (recommended first step)
python main.py --algorithms validate --maps Abu_Dhabi
```

> **📖 For detailed training workflows, see [RL_TRAINING_GUIDE.md](RL_TRAINING_GUIDE.md)**

## 🎯 Usage Guide

> **🚀 Quick Start**: For immediate training workflows, see [RL_TRAINING_GUIDE.md](RL_TRAINING_GUIDE.md)

### 1. Batch Experiment Runner (main.py)
The main entry point for running experiments across multiple cities and algorithms:

```bash
# Train all algorithms on all 57 cities
python main.py --algorithms all --maps all --steps 50000

# Train specific algorithms on selected cities
python main.py --algorithms flat_ppo,ppo_gnn --maps Abu_Dhabi,Amsterdam --steps 100000

# Validate all city networks are ready
python main.py --algorithms validate --maps all

# Dry run to preview what would be executed
python main.py --algorithms flat_ppo --maps all --dry-run
```

### 2. Single City Training (scripts/train_city_rl.py)
For focused training on individual cities:

```bash
# Train PPO on Abu Dhabi
python scripts/train_city_rl.py --city "Abu Dhabi" --algorithm PPO --timesteps 50000

# Train DQN on Amsterdam
python scripts/train_city_rl.py --city "Amsterdam" --algorithm DQN --timesteps 80000
```

### 3. Available Algorithms
- **validate**: Network validation (no training)
- **fixed_time**: Fixed-signal baseline (no learning)
- **flat_ppo**: Standard PPO with shared parameters
- **ppo_gnn**: PPO with Graph Neural Network features
- **hierarchical_ppo**: Multi-level hierarchical control (planned)

> **📊 For detailed performance metrics and analysis, see [RL_TRAINING_GUIDE.md](RL_TRAINING_GUIDE.md#monitoring-and-analysis)**

## 🧮 Technical Details

### State Representation
```python
# Local intersection state (per agent)
state = {
    'queue_lengths': [12, 8, 15, 6],      # Per-lane queue lengths
    'waiting_times': [45.2, 23.1, 67.8],  # Per-lane waiting times
    'vehicle_counts': [8, 5, 10, 4],      # Per-approach vehicle counts
    'current_phase': 2,                    # Current signal phase
    'phase_timer': 25.0,                   # Time remaining in phase
    'neighbor_embeddings': [...]           # GNN neighbor features
}
```

### Action Space
```python
# Discrete phase selection (8 possible phases)
actions = {
    0: "NS Green, EW Red",
    1: "NS Yellow, EW Red",
    2: "EW Green, NS Red",
    3: "EW Yellow, NS Red",
    4: "All Red (transition)",
    # ... additional phases
}
```

### Reward Structure

#### Local Rewards (Dense, Per-Step)
- **Queue minimization**: `−∑ queue_lengths`
- **Delay reduction**: `−∑ waiting_times`
- **Spillback prevention**: `−max(0, queue_len − threshold)`
- **Phase stability**: `−|current_phase − previous_phase|`
- **Starvation prevention**: `−max(0, waiting_time − threshold)`

#### Global Rewards (Sparse, Delayed)
- **Travel time penalty**: `−(actual_time − free_flow_time)`
- **Reliability penalty**: `−variance(travel_times)`
- **Throughput bonus**: `+completed_trips`

### Network Architecture

#### Policy Network (Actor)
```
Input State → GNN Encoder → GRU (optional) → MLP → Action Probabilities
    ↓
Neighbor Aggregation → Spatial Reasoning → Temporal Modeling → Policy Head
```

#### Value Network (Critic)
```
Global State → MLP → Value Estimate
```

#### GNN Architecture
```
Node Features → GraphConv Layers → Attention → Neighbor Aggregation
```

## 📊 Performance Metrics

### Local Efficiency Metrics
- **Queue Length**: Average vehicles waiting per intersection
- **Waiting Time**: Average time vehicles wait at signals
- **Throughput**: Vehicles processed per hour
- **Phase Stability**: Frequency of phase changes

### Global Quality Metrics
- **Travel Time**: End-to-end trip duration
- **Reliability**: Travel time variance (lower = more predictable)
- **Completion Rate**: Percentage of trips completed successfully

### Evaluation Scores
- **Traffic Efficiency**: Weighted combination of local metrics
- **Trip Quality**: Global travel performance
- **Overall Score**: Combined local + global performance

## 🎛️ Configuration Options

### Training Hyperparameters
```json
{
  "algorithm": "PPO",
  "learning_rate": 3e-4,
  "batch_size": 64,
  "n_epochs": 10,
  "gamma": 0.95,
  "gae_lambda": 0.95,
  "clip_range": 0.2,
  "ent_coef": 0.0,
  "vf_coef": 0.5
}
```

### Network Architecture
```json
{
  "state_dim": 128,
  "action_dim": 8,
  "gnn_hidden": 64,
  "gnn_layers": 2,
  "mlp_hidden": [256, 256],
  "use_gru": false,
  "dropout": 0.1
}
```

### Curriculum Learning
```json
{
  "curriculum_phases": 4,
  "demand_levels": ["low", "medium", "high", "congested"],
  "episode_counts": [1000, 2000, 3000, 5000]
}
```

## 🔍 Monitoring & Analysis

### TensorBoard Logging
```bash
tensorboard --logdir logs/tensorboard
```

### Key Metrics to Monitor
- **Episode Reward**: Total reward per episode (↑ better)
- **Local/Global Split**: Breakdown of reward sources
- **Queue Efficiency**: Average queue lengths (↓ better)
- **Travel Quality**: Trip completion and travel times
- **Policy Entropy**: Exploration vs exploitation balance

### Visualization
```python
# Plot training curves
from utils.metrics import TrafficMetricsTracker
tracker = TrafficMetricsTracker()
tracker.plot_metrics(save_path="training_curves.png")
```

## 🧪 Testing & Validation

### Unit Tests
```bash
# Run environment tests
python -m pytest tests/ -v

# Test specific components
python -c "from env.state_encoder import StateEncoder; print('State encoder OK')"
```

### Integration Tests
```bash
# Test full pipeline
python main.py test --net-file sumo_rl/nets/Abu_Dhabi/Abu_Dhabi.net.xml --route-file sumo_rl/nets/Abu_Dhabi/Abu_Dhabi.rou.xml

# Validate network
python -c "
from env.graph_builder import IntersectionGraphBuilder
builder = IntersectionGraphBuilder('sumo_rl/nets/Abu_Dhabi/Abu_Dhabi.net.xml')
print('Graph stats:', builder.get_graph_stats())
"
```

## 🚀 Advanced Features

### Training Scope: Single-City Design

**Current Implementation**: Designed for **single-city training** per model instance.

- Each trained model is specialized for one city's traffic network topology
- Graph structure (intersection connectivity) is fixed for the training city
- Parameter sharing works within a single city's intersection graph

```bash
# Batch training across cities (separate models per city)
python main.py --algorithms flat_ppo --maps Abu_Dhabi,Amsterdam,Augsburg --steps 50000

# Single city focused training
python scripts/train_city_rl.py --city "Abu Dhabi" --algorithm PPO --timesteps 100000
```

> **📋 For complete workflow examples, see [RL_TRAINING_GUIDE.md](RL_TRAINING_GUIDE.md#workflow-example)**

### Multi-City Extension Possibilities

**Future Extensions** (not currently implemented):
- **Graph Padding**: Pad smaller city graphs to match largest city topology
- **Domain Randomization**: Randomize traffic patterns across cities during training
- **Meta-Learning**: Train models that adapt to new city topologies
- **Federated Learning**: Distribute training across cities with periodic parameter synchronization

**Current Limitations**:
- Cannot train one model simultaneously across multiple cities
- Graph topology must remain fixed during training
- No automatic curriculum learning across city complexity

### Custom Reward Functions
```python
from env.reward_local import LocalRewardCalculator

class CustomLocalReward(LocalRewardCalculator):
    def compute_reward(self, observation, action, info):
        # Custom reward logic
        base_reward = super().compute_reward(observation, action, info)
        custom_bonus = self._custom_logic(observation)
        return base_reward + custom_bonus
```

### Extended GNN Features
```python
from models.gnn import HierarchicalGNN

# Add temporal GNN for traffic prediction
temporal_gnn = HierarchicalGNN(
    node_feature_dim=64,
    hidden_dim=128,
    output_dim=32,
    use_attention=True,
    use_temporal=True
)
```

## 📚 API Reference

### Core Classes

#### `HierarchicalTrafficEnv`
Main environment interface for SUMO integration.

#### `PPOPolicyNetwork`
Shared PPO policy with GNN spatial reasoning.

#### `GlobalCritic`
OD-based value estimation for delayed rewards.

#### `IntersectionGraphBuilder`
Graph construction and GNN utilities.

#### `StateEncoder`
Observation preprocessing and normalization.

#### `LocalRewardCalculator`
Dense, per-step local reward computation.

#### `GlobalRewardCalculator`
Sparse, delayed global reward computation.

## 🔧 Troubleshooting

### Common Issues

1. **SUMO Not Found**
   ```bash
   export SUMO_HOME=/path/to/sumo
   # Verify: python -c "import sumolib; print('SUMO OK')"
   ```

2. **Memory Issues**
   - Reduce `batch_size` in PPO config
   - Use smaller networks for testing
   - Enable gradient checkpointing

3. **Training Instability**
   - Reduce `learning_rate`
   - Increase `clip_range`
   - Add reward normalization

4. **Convergence Problems**
   - Check reward scaling
   - Verify state normalization
   - Monitor policy entropy

### Performance Optimization

- **GPU Acceleration**: Set `device="cuda"` in training
- **Parallel Evaluation**: Use multiple eval environments
- **Experience Replay**: Consider prioritized replay for DQN variants
- **Network Pruning**: Remove unnecessary GNN layers for smaller networks

## 📖 Further Reading

- [SUMO Documentation](https://sumo.dlr.de/docs/)
- [Stable Baselines3](https://stable-baselines3.readthedocs.io/)
- [PPO Paper](https://arxiv.org/abs/1707.06347)
- [Graph Neural Networks](https://arxiv.org/abs/1812.08434)
- [Traffic RL Survey](https://arxiv.org/abs/2011.13160)

---

**Built for scalable, intelligent traffic control. Ready to optimize any city's traffic flow! 🚦🚗**