"""Compatibility entry point. New callers can inject the spec directly."""
from core.trajectory_engine import TrajectoryEngine
from scenarios.megumi_n8_t8 import SCENARIO


class N8TrajectoryEnv(TrajectoryEngine):
    def __init__(self, matrices, params, **options):
        super().__init__(SCENARIO, matrices, params, **options)
