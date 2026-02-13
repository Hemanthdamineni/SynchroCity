import os
import sys
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from datetime import datetime

import fire


if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    sys.exit("Please declare the environment variable 'SUMO_HOME'")

import traci
from sumo_rl.agents.sarsa_agent import TrueOnlineSarsaLambda

try:
    from sumo_rl import SumoEnvironment
except ModuleNotFoundError:
    print("Missing local 'sumo_rl' package.")
    sys.exit(1)


def run(use_gui=True, runs=1):
    out_csv = "outputs/double/sarsa-double"

    env = SumoEnvironment(
        net_file=os.path.join(project_root, "sumo_rl", "nets", "double", "network.net.xml"),
        single_agent=False,
        route_file=os.path.join(project_root, "sumo_rl", "nets", "double", "flow.rou.xml"),
        out_csv_name=out_csv,
        use_gui=use_gui,
        num_seconds=86400,
        yellow_time=3,
        min_green=5,
        max_green=60,
    )

    fixed_tl = False
    agents = {
        ts_id: TrueOnlineSarsaLambda(
            env.observation_spaces(ts_id),
            env.action_spaces(ts_id),
            alpha=0.000000001,
            gamma=0.95,
            epsilon=0.05,
            lambda_=0.1,
        )
        for ts_id in env.ts_ids
    }

    for run in range(1, runs + 1):
        obs = env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]
        dones: dict = {"__all__": False}

        if fixed_tl:
            while not dones["__all__"]:
                _, _, dones, _ = env.step({})  # type: ignore
        else:
            while not dones["__all__"]:
                actions = {}
                encoded_observations = {}
                for ts_id in obs.keys():
                    encoded_observations[ts_id] = env.encode(obs[ts_id], ts_id)
                    actions[ts_id] = agents[ts_id].act(encoded_observations[ts_id])

                next_obs, r, dones, _ = env.step(action=actions)  # type: ignore

                for ts_id in next_obs.keys():
                    encoded_next_obs = env.encode(next_obs[ts_id], ts_id)
                    agents[ts_id].learn(
                        state=encoded_observations[ts_id], action=actions[ts_id], reward=r[ts_id], next_state=encoded_next_obs, done=bool(dones[ts_id])  # type: ignore
                    )
                    obs[ts_id] = next_obs[ts_id]

        env.save_csv(out_csv, run)


if __name__ == "__main__":
    fire.Fire(run)
