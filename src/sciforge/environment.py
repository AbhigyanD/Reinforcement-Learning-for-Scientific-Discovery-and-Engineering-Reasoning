"""Inverse thermal conductivity task and a deterministic verifiable reward."""
import math
from dataclasses import dataclass

import numpy as np

from .physics import HeatProblem, solve_heat_fd


@dataclass(frozen=True)
class HeatInverseTask:
    """Target is temperature at probe_fraction for a hidden reference conductivity.

    The target is made by a numerical solve, not by trusting an LLM judge.
    This is a toy benchmark; do not use it for real engineering design.
    """
    length: float
    heat_source: float
    left_temp: float
    right_temp: float
    probe_fraction: float
    observed_temp: float
    min_conductivity: float = 0.5
    max_conductivity: float = 10.0

    def __post_init__(self) -> None:
        """Reject malformed or structurally unidentifiable inverse problems."""
        vals = (self.length, self.heat_source, self.left_temp, self.right_temp,
                self.probe_fraction, self.observed_temp, self.min_conductivity,
                self.max_conductivity)
        if not all(math.isfinite(value) for value in vals):
            raise ValueError("Task values must be finite")
        if self.length <= 0:
            raise ValueError("Rod length must be positive")
        if not 0 < self.probe_fraction < 1:
            raise ValueError("Probe fraction must be strictly inside the rod")
        if self.heat_source == 0:
            raise ValueError("Nonzero heat source is required to identify conductivity")
        if not 0 < self.min_conductivity < self.max_conductivity:
            raise ValueError("Conductivity bounds must be positive and strictly increasing")

    @classmethod
    def from_problem(
        cls, problem: HeatProblem, probe_fraction: float = 0.5,
        n_nodes: int = 31,
    ) -> "HeatInverseTask":
        if not 0.0 < probe_fraction < 1.0:
            raise ValueError("Probe fraction must be strictly inside the rod")
        if problem.heat_source == 0:
            raise ValueError("Nonzero heat source is required to identify conductivity")
        x, temperatures = solve_heat_fd(problem, n_nodes)
        observed = float(np.interp(probe_fraction * problem.length, x, temperatures))
        return cls(problem.length, problem.heat_source, problem.left_temp,
                   problem.right_temp, probe_fraction, observed)

    def public_prompt(self) -> dict:
        return {
            "length": self.length, "heat_source": self.heat_source,
            "left_temp": self.left_temp, "right_temp": self.right_temp,
            "probe_fraction": self.probe_fraction, "observed_temp": self.observed_temp,
            "allowed_conductivity": [self.min_conductivity, self.max_conductivity],
        }


def evaluate_proposal(task: HeatInverseTask, conductivity: float, n_nodes: int = 31) -> dict:
    """Return fully auditable scalar reward in [0,1] and error diagnostics.

    Reward exp(-absolute_probe_error / 0.5) if physically admissible.
    Zero reward for invalid numerical inputs or conductivity outside bounds.
    """
    try:
        k = float(conductivity)
    except (TypeError, ValueError, OverflowError):
        return {"reward": 0.0, "valid": False, "error": None}
    if not math.isfinite(k) or not task.min_conductivity <= k <= task.max_conductivity:
        return {"reward": 0.0, "valid": False, "error": None}
    p = HeatProblem(k, task.length, task.heat_source,
                    task.left_temp, task.right_temp)
    x, temps = solve_heat_fd(p, n_nodes)
    prediction = float(np.interp(task.probe_fraction * task.length, x, temps))
    error = abs(prediction - task.observed_temp)
    return {"reward": math.exp(-error / 0.5), "valid": True,
            "error": error, "prediction": prediction}
