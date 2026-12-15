"""SciForge: executable, reproducible scientific reasoning environments."""

from .physics import HeatProblem, solve_heat_fd, solve_heat_analytic
from .environment import HeatInverseTask, evaluate_proposal

__all__ = ["HeatProblem", "solve_heat_fd", "solve_heat_analytic",
           "HeatInverseTask", "evaluate_proposal"]
