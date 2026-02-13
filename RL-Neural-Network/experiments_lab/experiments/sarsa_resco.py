import os
import sys

import fire

# Add the parent directory to the path to import sumo_rl
script_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.dirname(script_dir)
sys.path.insert(0, base_dir)

if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    sys.exit("Please declare the environment variable 'SUMO_HOME'")

from sumo_rl.agents.sarsa_agent import TrueOnlineSarsaLambda

from sumo_rl import cologne8


def run(use_gui=False, episodes=50):
    fixed_tl = False

    env = cologne8(out_csv_name="outputs/cologne8/test", use_gui=use_gui, yellow_time=2, fixed_ts=fixed_tl)
    env.reset()

    agents = {
        ts_id: TrueOnlineSarsaLambda(
            env.observation_space(ts_id),
            env.action_space(ts_id),
            alpha=0.0001,
            gamma=0.95,
            epsilon=0.05,
            lambda_=0.1,
        )
        for ts_id in env.agents
    }

    # Access the underlying SumoEnvironment to use encode method
    # env is wrapped, likely ParallelEnv -> OrderEnforcing -> AssertOutOfBounds -> SumoEnvironmentPZ
    # env.unwrapped gives SumoEnvironmentPZ. env.unwrapped.env gives SumoEnvironment
    sumo_env = env.unwrapped.env  # type: ignore

    for ep in range(1, episodes + 1):
        obs, _ = env.reset()  # type: ignore
        dones = {agent: False for agent in env.possible_agents}  # type: ignore
        while env.agents:  # type: ignore
            actions = {agent: agents[agent].act(sumo_env.encode(obs[agent], agent)) for agent in env.agents}  # type: ignore
            next_obs, rewards, terminations, truncations, infos = env.step(actions)  # type: ignore
            for agent in env.agents:  # type: ignore
                agents[agent].learn(
                    state=sumo_env.encode(obs[agent], agent),
                    action=actions[agent],
                    reward=rewards[agent],
                    next_state=sumo_env.encode(next_obs[agent], agent),
                    done=terminations[agent] or truncations[agent]
                )
            obs = next_obs

    env.close()


if __name__ == "__main__":
    fire.Fire(run)
