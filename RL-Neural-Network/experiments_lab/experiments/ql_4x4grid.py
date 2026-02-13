import argparse
import os
import sys
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import pandas as pd


if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    sys.exit("Please declare the environment variable 'SUMO_HOME'")

try:
    from sumo_rl import SumoEnvironment
except ModuleNotFoundError as e:
    print("Missing dependencies for experiments. Ensure local 'sumo_rl' and its extras are available.")
    sys.exit(1)
from sumo_rl.agents import QLAgent
from sumo_rl.exploration import EpsilonGreedy


if __name__ == "__main__":
    prs = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    prs.add_argument("-fixed", action="store_true", default=False, help="Run with fixed timing traffic signals.")
    args = prs.parse_args()

    alpha = 0.1
    gamma = 0.99
    decay = 1
    runs = 30
    episodes = 4

    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(script_dir)
    env = SumoEnvironment(
        net_file=os.path.join(base_dir, "sumo_rl", "nets", "4x4-Lucas", "4x4.net.xml"),
        route_file=os.path.join(base_dir, "sumo_rl", "nets", "4x4-Lucas", "4x4c1c2c1c2.rou.xml"),
        use_gui=False,
        num_seconds=80000,
        min_green=5,
        delta_time=5,
    )

    for run in range(1, runs + 1):
        initial_states = env.reset()
        if isinstance(initial_states, tuple):
            initial_states = initial_states[0]
        ql_agents = {
            ts: QLAgent(
                starting_state=env.encode(initial_states[ts], ts),
                state_space=env.observation_space,
                action_space=env.action_space,
                alpha=alpha,
                gamma=gamma,
                exploration_strategy=EpsilonGreedy(initial_epsilon=0.05, min_epsilon=0.005, decay=decay),
            )
            for ts in env.ts_ids
        }

        for episode in range(1, episodes + 1):
            if episode != 1:
                initial_states = env.reset()
                if isinstance(initial_states, tuple):
                    initial_states = initial_states[0]
                for ts in initial_states.keys():
                    ql_agents[ts].state = env.encode(initial_states[ts], ts)

            infos = []
            dones: dict = {"__all__": False}
            if args.fixed:
                while not dones["__all__"]:
                    _, _, dones, _ = env.step({})  # type: ignore
            else:
                while not dones["__all__"]:
                    actions = {ts: ql_agents[ts].act() for ts in ql_agents.keys()}
                    s, r, dones, _ = env.step(action=actions)  # type: ignore
                    for agent_id in s.keys():
                        ql_agents[agent_id].learn(next_state=env.encode(s[agent_id], agent_id), reward=r[agent_id])  # type: ignore
                    obs = s

    env.close()
