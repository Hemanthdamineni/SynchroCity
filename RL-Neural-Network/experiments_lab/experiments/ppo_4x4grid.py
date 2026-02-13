import os
import sys

# Set KMP_DUPLICATE_LIB_OK=TRUE to avoid OpenMP runtime error on Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Pre-import torch to avoid DLL conflicts with Ray/PyArrow on Windows
try:
    import torch
except (ImportError, OSError):
    pass

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)


if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    sys.exit("Please declare the environment variable 'SUMO_HOME'")
import gymnasium as gym
import numpy as np
import pandas as pd
import ray
import traci
from ray import tune
try:
    from ray.rllib.algorithms.ppo import PPOConfig
except Exception:
    print("Ray RLlib not available.")
    sys.exit(1)
from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv
from ray.tune.registry import register_env

try:
    import sumo_rl
except ModuleNotFoundError:
    print("Missing local 'sumo_rl' package.")
    sys.exit(1)


if __name__ == "__main__":
    # Use:
    # ray[rllib]==2.7.0
    # numpy == 1.23.4
    # Pillow>=9.4.0
    # ray[rllib]==2.7.0
    # SuperSuit>=3.9.0
    # torch>=1.13.1
    # tensorflow-probability>=0.19.0
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(script_dir)
    # Pass environment variables to workers to ensure they also skip the OpenMP check
    ray.init(runtime_env={"env_vars": {"KMP_DUPLICATE_LIB_OK": "TRUE"}})

    env_name = "4x4grid"

    register_env(
        env_name,
        lambda _: ParallelPettingZooEnv(
            sumo_rl.parallel_env(
                net_file=os.path.join(base_dir, "sumo_rl", "nets", "4x4-Lucas", "4x4.net.xml"),
                route_file=os.path.join(base_dir, "sumo_rl", "nets", "4x4-Lucas", "4x4c1c2c1c2.rou.xml"),
                out_csv_name=os.path.join(base_dir, "outputs", "4x4grid", "ppo"),
                use_gui=False,
                num_seconds=80000,
            )
        ),
    )

    config = (
        PPOConfig()
        .environment(env=env_name, disable_env_checking=True)
        .rollouts(num_rollout_workers=4, rollout_fragment_length=128)
        .training(
            train_batch_size=512,
            lr=2e-5,
            gamma=0.95,
            lambda_=0.9,  # type: ignore
            use_gae=True,  # type: ignore
            clip_param=0.4,  # type: ignore
            grad_clip=None,
            entropy_coeff=0.1,  # type: ignore
            vf_loss_coeff=0.25,  # type: ignore
            num_sgd_iter=10,  # type: ignore
        )
        .debugging(log_level="ERROR")
        .framework(framework="torch")
        .resources(num_gpus=int(os.environ.get("RLLIB_NUM_GPUS", "0")))
        .multi_agent(
            policies={
                "shared_policy": (
                    None,
                    gym.spaces.Box(low=0.0, high=1.0, shape=(11,), dtype=np.float32),
                    gym.spaces.Discrete(2),
                    {},
                )
            },
            policy_mapping_fn=lambda agent_id, *args, **kwargs: "shared_policy",
        )
    )

    tune.run(
        "PPO",
        name="PPO",
        stop={"timesteps_total": 100000},
        checkpoint_freq=10,
        storage_path="~/ray_results/" + env_name,
        config=config.to_dict(),
    )
