# env/ Directory

This directory contains environment and simulation logic for the RL training pipeline.

## Contents

- **graph_builder.py** — Builds graph representations of SUMO road networks
- **reward_global.py** — Global reward functions for multi-agent or centralized evaluation
- **reward_local.py** — Local reward functions for individual traffic signal agents
- **state_encoder.py** — Encodes environment state into observation tensors for RL models

## Usage

These modules are used by `sumo_rl/environment/` to:
1. Convert SUMO network topology into graph structures
2. Compute rewards based on traffic metrics (wait time, queue length, throughput)
3. Encode intersection states into neural network-compatible observations

## Dependencies

- `sumo_rl/environment/` — SUMO-RL environment wrapper
- `scripts/train_city_rl.py` — Training script that uses these modules
