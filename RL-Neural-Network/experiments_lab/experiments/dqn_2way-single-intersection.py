import os
import sys
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import gymnasium as gym
try:
    from stable_baselines3.dqn.dqn import DQN
except ModuleNotFoundError:
    print("Missing dependency 'stable_baselines3' for this experiment.")
    sys.exit(1)


if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    sys.exit("Please declare the environment variable 'SUMO_HOME'")
import traci

try:
    from sumo_rl import SumoEnvironment
except ModuleNotFoundError:
    print("Missing local 'sumo_rl' package.")
    sys.exit(1)


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    env = SumoEnvironment(
        net_file=os.path.join(script_dir, "..", "sumo_rl", "nets", "2way-single-intersection", "single-intersection.net.xml"),
        route_file=os.path.join(script_dir, "..", "sumo_rl", "nets", "2way-single-intersection", "single-intersection-vhvh.rou.xml"),
        out_csv_name=os.path.join(script_dir, "..", "outputs", "2way-single-intersection", "dqn"),
        single_agent=True,
        use_gui=True,
        num_seconds=1000,
    )

    model = DQN(
        env=env,
        policy="MlpPolicy",
        learning_rate=0.001,
        learning_starts=0,
        train_freq=1,
        target_update_interval=500,
        exploration_initial_eps=0.05,
        exploration_final_eps=0.01,
        verbose=1,
    )
    model.learn(total_timesteps=1000)
