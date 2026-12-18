"""Structural interface between a graph process and its domain rules."""
from dataclasses import dataclass
from typing import Protocol, runtime_checkable
from torch import Tensor


@dataclass(frozen=True)
class AgentGroup:
    name: str
    actions: int
    pulse_parameter: str | None = None  # zero disables endogenous incentives


@dataclass(frozen=True)
class DirectedEdge:
    sender: int
    receiver: int


@dataclass(frozen=True)
class ResourceSpec:
    initial: Tensor  # [resources]
    costs: Tensor    # [group, action, resource]


class PayoffOperator(Protocol):
    def terminal(self, env, state, budget: Tensor) -> tuple[Tensor, Tensor, dict]:
        """Return [paths, players, dimensions], learning scores, diagnostics."""
        ...


@runtime_checkable
class ScenarioSpec(PayoffOperator, Protocol):
    groups: tuple[AgentGroup, ...]
    sharing: Tensor
    edges: tuple[DirectedEdge, ...]
    resources: ResourceSpec
    output: Tensor  # [sender, receiver, action]
    horizon: int
    alphabet: int
    dimensions: int

    def configure(self, env, get): ...
    def legal_mask(self, env, group, mask): ...
    def memory(self, env, group): ...
    def initialize(self, env): ...
    def shock(self, env, previous, uniform): ...
    def override(self, env, player, group, last_obs, legal, action): ...
    def pressure(self, env, actions): ...
    def visibility(self, env, receiver, senders, actions, pressure, magnitude, trust, t): ...
    def observe(self, env, state, receiver, senders, signal, weights, draw, observed): ...
    def settlement(self, env, player, group, t, actions, forgot, cost): ...
    def update(self, env, state, t, actions, observations, trust): ...
    def health(self, metrics): ...


class GraphProgram(Protocol):
    """Optional fused backend. Parameters are sorted by declaration order."""
    parameters: tuple[str, ...]
    metrics: tuple[str, ...]
    device_rules: str
    sharing: Tensor
    groups: tuple[AgentGroup, ...]
    edges: tuple[DirectedEdge, ...]
    horizon: int
    alphabet: int

    def health(self, metrics): ...
