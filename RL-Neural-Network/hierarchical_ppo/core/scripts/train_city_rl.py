#!/usr/bin/env python3
"""
train_city_rl.py

Single-city Reinforcement Learning (RL) training script for traffic signal control.

Designed for focused experiments on one city, including debugging,
hyperparameter tuning, and detailed performance analysis.

Supports RL algorithms such as Q-Learning, DQN, and PPO.
Uses processed SUMO networks from `sumo_rl/nets/` when available,
with automatic fallback to raw maps from `maps/`.

For large-scale or multi-city batch experiments, use `main.py`.
"""

import argparse
import gzip
import os
import shutil
import sys
# Pre-import torch to avoid DLL conflicts with Ray/PyArrow on Windows
try:
    import torch
except ImportError:
    pass
import xml.etree.ElementTree as ET
from pathlib import Path
import tempfile

# Add SUMO and project paths
if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)

# Add project root to Python path for local sumo_rl module
# Script is now at core/scripts/, so parent.parent.parent gets to root
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

import gymnasium as gym
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.logger import TensorBoardOutputFormat
from sumo_rl import SumoEnvironment


class TrainingMetricsCallback(BaseCallback):
    """Custom callback for logging additional training metrics."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []

    def _on_step(self) -> bool:
        """Log metrics at each step."""
        # Log episode info if available
        if len(self.model.ep_info_buffer) > 0:
            recent_episodes = list(self.model.ep_info_buffer)[-10:]
            if recent_episodes:
                mean_reward = sum(ep["r"] for ep in recent_episodes) / len(recent_episodes)
                self.logger.record("train/mean_episode_reward", mean_reward)
        return True

def _clean_vehicle_types_inline(net_file: Path, route_file: Path):
    """Clean unsupported vehicle types from net and route files in-place"""
    UNSUPPORTED_CLASSES = {
        "container", "cable_car", "subway", "aircraft", "wheelchair", "scooter", "drone",
        "rail", "rail_ship", "rail_urban", "rail_electric", "rail_fast", "ship", "tram"
    }
    
    try:
        # Clean net file
        if net_file.exists():
            tree = ET.parse(str(net_file))
            root = tree.getroot()
            
            # Remove vType elements with unsupported classes
            for vtype in root.findall('.//vType'):
                vclass = vtype.get('vClass', '').lower()
                if vclass in UNSUPPORTED_CLASSES:
                    root.remove(vtype)
            
            tree.write(str(net_file), encoding='utf-8', xml_declaration=True)
        
        # Clean route file
        if route_file.exists():
            tree = ET.parse(str(route_file))
            root = tree.getroot()
            
            # Remove vTypes with unsupported classes
            for vtype in root.findall('.//vType'):
                vclass = vtype.get('vClass', '').lower()
                if vclass in UNSUPPORTED_CLASSES:
                    root.remove(vtype)
            
            # Remove vehicles referencing unsupported types
            for vehicle in list(root.findall('.//vehicle')):
                vtype = vehicle.get('type', 'car')
                # If type starts with unsupported prefix, remove it
                if any(vtype.lower().startswith(u) for u in UNSUPPORTED_CLASSES):
                    root.remove(vehicle)
            
            # Add default vType if none exist
            if not root.findall('.//vType'):
                vtype = ET.Element('vType')
                vtype.set('id', 'car')
                vtype.set('vClass', 'passenger')
                vtype.set('accel', '3.0')
                vtype.set('decel', '5.0')
                vtype.set('sigma', '0.5')
                vtype.set('length', '5.0')
                vtype.set('minGap', '2.5')
                vtype.set('maxSpeed', '13.89')
                root.insert(0, vtype)
            
            tree.write(str(route_file), encoding='utf-8', xml_declaration=True)
    except Exception as e:
        print(f"Warning: Could not clean vehicle types: {e}")

def _extract_metrics_from_csv(output_dir: Path, steps: int, seed: int) -> dict:
    """
    Extract metrics from CSV files generated during training.
    
    SUMO-RL writes CSV files as:
    - training_stats.csv (preferred)
    - training_ep.csv (fallback)
    
    Returns:
        dict: Metrics dict with computed values from CSV
        
    Raises:
        RuntimeError: If no CSV file is found
    """
    metrics = {
        "mean_reward": None,
        "mean_queue_length": None,
        "mean_waiting_time": None,
        "throughput": steps,  # Throughput represents total simulation steps completed
        "steps": steps,
        "seed": seed,
    }
    
    # Try to find CSV file (prefer training_stats.csv, fall back to training_ep.csv)
    training_csv = None
    if (output_dir / "training_stats.csv").exists():
        training_csv = output_dir / "training_stats.csv"
    elif (output_dir / "training_ep.csv").exists():
        training_csv = output_dir / "training_ep.csv"
    
    if not training_csv:
        raise RuntimeError(
            f"No training CSV found in {output_dir}. "
            f"Expected training_stats.csv or training_ep.csv. "
            f"Files present: {list(output_dir.glob('*.csv'))}"
        )
    
    try:
        import csv
        with open(training_csv, 'r') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        
        if not rows:
            raise RuntimeError(f"CSV file {training_csv} is empty")
        
        # Determine which reward column exists
        reward_column = None
        for col_name in ["reward", "total_reward", "episode_reward"]:
            if col_name in rows[0]:
                reward_column = col_name
                break
        
        # Extract mean reward
        if reward_column:
            rewards = []
            for row in rows:
                try:
                    if row.get(reward_column):
                        rewards.append(float(row[reward_column]))
                except (ValueError, TypeError):
                    pass
            
            if rewards:
                metrics["mean_reward"] = sum(rewards) / len(rewards)
            else:
                raise RuntimeError(f"No valid reward values found in column '{reward_column}'")
        else:
            raise RuntimeError(
                f"No reward column found. Available columns: {list(rows[0].keys())}"
            )
        
        # Extract mean waiting time if available
        if "mean_waiting_time" in rows[0]:
            waiting_times = []
            for row in rows:
                try:
                    if row.get("mean_waiting_time"):
                        waiting_times.append(float(row["mean_waiting_time"]))
                except (ValueError, TypeError):
                    pass
            
            if waiting_times:
                metrics["mean_waiting_time"] = sum(waiting_times) / len(waiting_times)
        
        # Extract mean queue length if available
        if "mean_queue_length" in rows[0]:
            queue_lengths = []
            for row in rows:
                try:
                    if row.get("mean_queue_length"):
                        queue_lengths.append(float(row["mean_queue_length"]))
                except (ValueError, TypeError):
                    pass
            
            if queue_lengths:
                metrics["mean_queue_length"] = sum(queue_lengths) / len(queue_lengths)
    
    except RuntimeError:
        # Re-raise RuntimeError as-is
        raise
    except Exception as e:
        raise RuntimeError(f"Could not parse training CSV {training_csv}: {e}")
    
    return metrics

def train_city_model(city_name, algorithm='DQN', steps=50000, seed=42):
    """Train RL model on specified city network"""

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    city_slug = city_name.replace(" ", "_")

    net_file = None
    route_file = None
    
    # PRIORITY 1: Use cleaned files from sumo_rl/nets/ (processed by process_all_maps.py)
    nets_processed_dir = project_root / ".." / "sumo_rl" / "nets" / city_slug
    if nets_processed_dir.exists():
        net_candidate = nets_processed_dir / f"{city_slug}.net.xml"
        route_candidate = nets_processed_dir / f"{city_slug}.rou.xml"
        
        if net_candidate.exists() and route_candidate.exists():
            net_file = net_candidate
            route_file = route_candidate
            print(f"Using processed files from: {nets_processed_dir}")
    
    # PRIORITY 2: Fall back to raw files from data/maps/ (for compatibility)
    if not net_file or not net_file.exists():
        # Adjust maps_dir path to match new project layout
        maps_dir = project_root / ".." / "data" / "maps" / city_name
        
        # Find the .net.xml or .net.xml.gz file
        net_file_gz = None
        net_file_uncompressed = None
        
        if maps_dir.exists():
            # Look for compressed net file
            for f in maps_dir.glob("*.net.xml.gz"):
                net_file_gz = f
                break
            # Look for uncompressed net file
            for f in maps_dir.glob("*.net.xml"):
                if not f.suffix == ".gz":
                    net_file_uncompressed = f
                    break
        
        # Find route file (trips.trips.xml)
        if maps_dir.exists() and not route_file:
            for f in maps_dir.glob("*.trips.xml"):
                route_file = f
                break
        
        # If we have a compressed net file, decompress it
        if net_file_gz and not net_file_uncompressed:
            print(f"Decompressing {net_file_gz.name}...")
            with gzip.open(str(net_file_gz), 'rb') as f_in:
                net_file_uncompressed = net_file_gz.parent / net_file_gz.stem
                with open(str(net_file_uncompressed), 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
        
        net_file = net_file_uncompressed
        
        if net_file or route_file:
            print(f"Using raw files from core/data/maps/{city_name}/ (WARNING: not cleaned, may have unsupported vehicle types)")
    
    # Final check
    if not net_file or not route_file:
        print(f"ERROR: Could not find network or route files for {city_name}")
        print(f"Expected in: {nets_processed_dir} or {project_root / 'maps' / city_name}")
        sys.exit(1)
    
    sumocfg_file = None
    if net_file.parent and (net_file.parent / f"{net_file.stem.split('#')[0]}.sumocfg").exists():
        sumocfg_file = net_file.parent / f"{net_file.stem.split('#')[0]}.sumocfg"
    
    output_dir = project_root / "outputs" / city_slug / algorithm.lower()
    tensorboard_dir = project_root / "outputs" / "logs" / "tensorboard" / city_slug / algorithm.lower()

    # Create output directories
    output_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Training {algorithm} on {city_name} ===")
    print(f"Net file: {net_file}")
    print(f"Route file: {route_file}")
    print(f"Output dir: {output_dir}")
    print(f"steps: {steps}")

    # Validate files exist
    if not net_file.exists():
        raise FileNotFoundError(f"Network file not found: {net_file}")
    if not route_file or not route_file.exists():
        raise FileNotFoundError(f"Route file not found: {route_file}")

    # Clean unsupported vehicle types if files came from maps/ (not pre-processed)
    if "maps" in str(net_file):
        print(f"Cleaning unsupported vehicle types from files...")
        _clean_vehicle_types_inline(net_file, route_file)
    
    # Create environment
    # If a .sumocfg is present prefer using it (ensures net/route/config match)
    env_kwargs = {
        "net_file": str(net_file),
        "route_file": str(route_file),
        "out_csv_name": str(output_dir / "training"),
        "single_agent": True,  # Use single agent for gymnasium compatibility
        "use_gui": False,
        "num_seconds": 200,
        "yellow_time": 4,
        "min_green": 5,
        "max_green": 60,
    }
    if sumocfg_file and sumocfg_file.exists():
        env_kwargs["sumocfg"] = str(sumocfg_file)
    
    env = SumoEnvironment(**env_kwargs)

    # Set up evaluation callback
    eval_kwargs = {
        "net_file": str(net_file),
        "route_file": str(route_file),
        "out_csv_name": str(output_dir / "evaluation"),
        "single_agent": True,  # Use single agent for gymnasium compatibility
        "use_gui": False,
        "num_seconds": 200,
    }
    if sumocfg_file and sumocfg_file.exists():
        eval_kwargs["sumocfg"] = str(sumocfg_file)
    
    eval_env = SumoEnvironment(**eval_kwargs)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(output_dir / "best_model"),
        log_path=str(output_dir / "eval_logs"),
        eval_freq=10000,
        deterministic=True,
        render=False,
    )

    # Custom metrics callback
    metrics_callback = TrainingMetricsCallback()

    # Create model based on algorithm
    if algorithm == 'DQN':
        model = DQN(
            "MlpPolicy",
            env,
            learning_rate=0.001,
            buffer_size=50000,
            learning_starts=1000,
            batch_size=32,
            tau=1.0,
            gamma=0.95,
            train_freq=1,
            target_update_interval=500,
            exploration_fraction=0.1,
            exploration_final_eps=0.01,
            verbose=1,
            tensorboard_log=str(tensorboard_dir),
            seed=seed,
        )
    elif algorithm == 'PPO':
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.95,
            gae_lambda=0.95,
            clip_range=0.2,
            clip_range_vf=None,
            normalize_advantage=True,
            ent_coef=0.0,
            vf_coef=0.5,
            max_grad_norm=0.5,
            use_sde=False,
            sde_sample_freq=-1,
            target_kl=None,
            tensorboard_log=str(tensorboard_dir),
            verbose=1,
            seed=seed,
            device="auto",
        )
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    # Train the model
    print(f"Starting training with {algorithm}...")
    from stable_baselines3.common.callbacks import CallbackList
    combined_callback = CallbackList([eval_callback, metrics_callback])
    model.learn(
        total_timesteps=steps,
        callback=combined_callback,
        progress_bar=True,
    )

    # Save final model
    final_model_path = output_dir / "final_model"
    model.save(str(final_model_path))
    print(f"Training completed! Model saved to: {final_model_path}")

    # Collect metrics from CSV output
    metrics = _extract_metrics_from_csv(output_dir, steps, seed)
    metrics["model_path"] = str(final_model_path)

    # Clean up
    env.close()
    eval_env.close()

    return metrics

def main():
    parser = argparse.ArgumentParser(description="Train RL models on processed city networks")
    parser.add_argument("--city", required=True, help="City name (e.g., 'Abu Dhabi', 'Amsterdam')")
    parser.add_argument("--algorithm", choices=['DQN', 'PPO'], default='DQN', help="RL algorithm")
    parser.add_argument("--steps", type=int, default=50000, help="Training steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()

    try:
        metrics = train_city_model(
            city_name=args.city,
            algorithm=args.algorithm,
            steps=args.steps,
            seed=args.seed
        )
        print(f"\n🎉 Success! Model trained and saved to: {metrics.get('model_path')}")
    except Exception as e:
        import traceback
        print(f"\n❌ Training failed: {e}")
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
