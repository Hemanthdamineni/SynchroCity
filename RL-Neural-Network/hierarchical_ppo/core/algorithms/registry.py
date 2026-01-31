"""
Algorithm Registry
Defines all available algorithms and their specifications.
This is the single source of truth for algorithm configuration.
"""

from dataclasses import dataclass
from typing import Literal, Optional, Dict

AgentType = Literal["single", "multi", "hierarchical"]
AlgoKind = Literal["validate", "fixed_time", "rl"]


@dataclass(frozen=True)
class AlgorithmSpec:
    """Specification for an algorithm"""
    name: str
    kind: AlgoKind
    agent_type: AgentType
    learning: bool
    trainer: Optional[str]
    supports_tensorboard: bool
    needs_graph: bool


ALGORITHMS: Dict[str, AlgorithmSpec] = {
    "validate": AlgorithmSpec(
        name="validate",
        kind="validate",
        agent_type="single",
        learning=False,
        trainer=None,
        supports_tensorboard=False,
        needs_graph=False,
    ),
    "fixed_time": AlgorithmSpec(
        name="fixed_time",
        kind="fixed_time",
        agent_type="single",
        learning=False,
        trainer="fixed_time",
        supports_tensorboard=False,
        needs_graph=False,
    ),
    "flat_ppo": AlgorithmSpec(
        name="flat_ppo",
        kind="rl",
        agent_type="single",
        learning=True,
        trainer="sb3_ppo",
        supports_tensorboard=True,
        needs_graph=False,
    ),
    "ppo_gnn": AlgorithmSpec(
        name="ppo_gnn",
        kind="rl",
        agent_type="multi",
        learning=True,
        trainer="sb3_ppo",
        supports_tensorboard=True,
        needs_graph=True,
    ),
    "hierarchical_ppo": AlgorithmSpec(
        name="hierarchical_ppo",
        kind="rl",
        agent_type="hierarchical",
        learning=True,
        trainer="hierarchical_ppo",
        supports_tensorboard=True,
        needs_graph=False,
    ),
}
