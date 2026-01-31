# Experiments Lab Workspace

This is a self-contained workspace for running and modifying classic RL experiments.

## Structure
- `experiments/` - All classic RL experiments (DQN, PPO, Q-Learning, SARSA, etc.)
- `sumo_rl/` - Complete SUMO-RL environment package
  - `agents/` - RL agent implementations
  - `environment/` - SUMO environment wrapper and observations
  - `exploration/` - Exploration strategies (epsilon-greedy, etc.)
  - `nets/` - Network topology files for different scenarios
  - `util/` - Utility functions
- `outputs/` - Experiment results and logs
  - `logs/` - Training logs
  - `2way-single-intersection/`, `4x4grid/`, `single-intersection/` - Scenario-specific outputs

## Available Experiments
- DQN: `dqn_2way-single-intersection.py`, `dqn_big-intersection.py`
- PPO: `ppo_4x4grid.py`
- Q-Learning: `ql_*.py` variants
- SARSA: `sarsa_*.py` variants
- Stable Baselines3: `sb3_grid4x4.py`

## Usage
1. Open this folder directly in VS Code
2. Run: `pixi install` to set up dependencies
3. Test environment: `python test_env.py`
4. Run any experiment: `python experiments/[experiment_name].py`

## Dependencies
All dependencies are isolated to this workspace via `pixi.toml`.
No external folder dependencies required.