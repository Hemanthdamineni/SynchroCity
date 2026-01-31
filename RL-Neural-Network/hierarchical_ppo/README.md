# Hierarchical PPO Workspace

Self-contained workspace for RL training on city traffic networks using SUMO, sumo-rl, and Stable-Baselines3.

## Active Training Pipeline

**Entry Point:** `python main.py`

The batch experiment runner (`main.py`) manages:
- Algorithm dispatch via `core/algorithms/registry.py`
- Non-RL baselines via `core/algorithms/trainers.py`
- RL training via canonical trainer `core/scripts/train_city_rl.py`
- Results saved to `outputs/{city}/`

## Directory Structure
```
├── core/                        # Source code hub
│   ├── algorithms/              # Algorithm specs & trainers
│   │   ├── registry.py
│   │   └── trainers.py
│   ├── env/                     # Reward functions & state encoding
│   └── scripts/                 # Training executables
│       ├── train_city_rl.py     # Canonical RL trainer (PPO, DQN)
│       ├── process_all_maps.py  # Map processing (OSM → SUMO)
│       └── generate_outputs.py  # Results generation
├── data/                        # Data hub
│   ├── maps/                    # Raw city networks (57 cities)
│   └── archives/                # Compressed archives
├── sumo_rl/                     # SUMO environment wrapper
│   ├── agents/                  # Agent implementations
│   ├── environment/             # Gym environment
│   ├── exploration/             # Exploration strategies
│   └── nets/                    # Processed networks (57 cities)
├── outputs/                     # Results hub
│   ├── logs/                    # TensorBoard & state files
│   └── {CityName}/              # Per-city trained models
├── main.py                      # Batch experiment runner [ACTIVE]
└── README.md                    # This file
```

## Quick Start

### Train Single City
```bash
python main.py --city Abu_Dhabi --algorithm DQN --steps 50000
```

### Train All Cities with All Algorithms
```bash
python main.py --maps all --algorithms all --steps 50000
```

### Train Specific Algorithm
```bash
python main.py --algorithms flat_ppo --steps 50000
```

### Process Raw Maps (OSM → SUMO)
```bash
python core/scripts/process_all_maps.py
```

Results are saved to:
- `outputs/{city}/` - Model checkpoints and training logs
- `outputs/logs/tensorboard/{city}/` - TensorBoard event files

## Available Algorithms

| Algorithm | Type | Status | Backend |
|-----------|------|--------|---------|
| validate | Validation | ✅ Active | trainers.py |
| fixed_time | Baseline | ✅ Active | trainers.py |
| flat_ppo | RL | ✅ Active | train_city_rl.py |
| ppo_gnn | RL | ✅ Active | train_city_rl.py |
| hierarchical_ppo | RL | 🚧 Planned | - |

## Usage
1. Open this folder in VS Code
2. Run: `pixi install` to set up dependencies
3. See **RL_TRAINING_GUIDE.md** for detailed training instructions
4. Monitor results: `tensorboard --logdir outputs/logs/tensorboard`

## Dependencies
All dependencies isolated via `pixi.toml` (no external dependencies).

## 📝 Note on Documentation

- **HIERARCHICAL_PPO_README.md** has been removed (documented a planned system, not current implementation)
- Current system supports: **validate**, **fixed_time**, **flat_ppo**, **ppo_gnn** (without full GNN features)
- **Hierarchical PPO** (with OD critics, etc.) is planned but not yet implemented
- See **RL_TRAINING_GUIDE.md** for actual implementation details