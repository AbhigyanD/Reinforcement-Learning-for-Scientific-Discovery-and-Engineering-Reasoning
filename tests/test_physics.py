import numpy as np
import pytest

from sciforge.physics import HeatProblem, solve_heat_analytic, solve_heat_fd


def test_fd_matches_analytic_solution():
    problem = HeatProblem(2.5, length=2.0, heat_source=12.0,
                          left_temp=10.0, right_temp=30.0)
    x, values = solve_heat_fd(problem, n_nodes=21)
    np.testing.assert_allclose(values, solve_heat_analytic(problem, x),
                               rtol=0, atol=1e-9)


def test_fd_boundary_conditions():
    p = HeatProblem(4.0, left_temp=12.0, right_temp=24.0)
    _, t = solve_heat_fd(p, 11)
    assert t[0] == pytest.approx(12)
    assert t[-1] == pytest.approx(24)


@pytest.mark.parametrize("conductivity", [0, -1, float("nan"), float("inf")])
def test_reject_invalid_conductivity(conductivity):
    with pytest.raises(ValueError):
        solve_heat_fd(HeatProblem(conductivity))


@pytest.mark.parametrize("nodes", [0, 1, 2])
def test_reject_too_few_nodes(nodes):
    with pytest.raises(ValueError):
        solve_heat_fd(HeatProblem(2.0), nodes)
