"""1D steady-state conduction with constant positive conductivity.

    -k T''(x) = q,  T(0) = left_temp, T(L) = right_temp.

The numerical and analytical implementations are independent.
"""
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HeatProblem:
    conductivity: float
    length: float = 1.0
    heat_source: float = 10.0
    left_temp: float = 20.0
    right_temp: float = 30.0

    def validate(self) -> None:
        vals = (self.conductivity, self.length, self.heat_source,
                self.left_temp, self.right_temp)
        if not all(math.isfinite(x) for x in vals):
            raise ValueError("Problem values must be finite")
        if self.conductivity <= 0 or self.length <= 0:
            raise ValueError("Conductivity and length must be positive")


def solve_heat_fd(problem: HeatProblem, n_nodes: int = 51) -> tuple[np.ndarray, np.ndarray]:
    """Solve using centered finite differences and a dense linear system."""
    problem.validate()
    if n_nodes < 3:
        raise ValueError("n_nodes must be >= 3")
    x = np.linspace(0.0, problem.length, n_nodes)
    dx = problem.length / (n_nodes - 1)
    n = n_nodes - 2
    diag = np.full(n, 2.0 * problem.conductivity / dx**2)
    off = np.full(n - 1, -problem.conductivity / dx**2)
    matrix = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    rhs = np.full(n, problem.heat_source)
    rhs[0] += problem.conductivity * problem.left_temp / dx**2
    rhs[-1] += problem.conductivity * problem.right_temp / dx**2
    interior = np.linalg.solve(matrix, rhs)
    return x, np.concatenate(([problem.left_temp], interior, [problem.right_temp]))


def solve_heat_analytic(problem: HeatProblem, x: np.ndarray) -> np.ndarray:
    """Closed-form solution, reserved for test/validation."""
    problem.validate()
    x = np.asarray(x, dtype=float)
    return (problem.left_temp
            + (problem.right_temp - problem.left_temp) * x / problem.length
            + problem.heat_source * x * (problem.length - x)
            / (2 * problem.conductivity))
