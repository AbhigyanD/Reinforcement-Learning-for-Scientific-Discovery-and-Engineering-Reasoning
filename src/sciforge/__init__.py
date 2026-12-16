"""SciForge: executable, reproducible scientific reasoning environments."""

from .environment import HeatInverseTask, evaluate_proposal
from .physics import HeatProblem, solve_heat_analytic, solve_heat_fd

__all__ = [
    "HeatInverseTask",
    "HeatProblem",
    "evaluate_proposal",
    "solve_heat_analytic",
    "solve_heat_fd",
]
