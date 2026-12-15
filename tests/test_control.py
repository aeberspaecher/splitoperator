import numpy as np
import pytest

import so_schroedinger as so
from so_schroedinger.control import ControlProblem, grape


def oscillator(beta=0.0):
    grid = so.Grid1d((-10, 10), 128, so.FunctionPotential(lambda x: x**2 / 2 + beta * x**4), so.Gaussian1d(0, 1, 0))
    _, states = so.lowest_eigenstates(grid, 2, tol=1e-12, rng=0)
    return grid, states


def test_gradient_matches_finite_differences():
    grid, states = oscillator(0.1)
    problem = ControlProblem(grid, [grid.x_vals, grid.x_vals**2], states[0], states[1], 3.0, 60)
    fields = 0.3 * np.random.default_rng(1).standard_normal(problem.shape)
    fidelity, gradient = problem.fidelity_and_gradient(fields)
    assert fidelity == pytest.approx(problem.fidelity(fields))
    h = 1e-6
    for c, j in [(0, 0), (1, 30), (0, 59)]:
        up, down = fields.copy(), fields.copy()
        up[c, j] += h
        down[c, j] -= h
        assert gradient[c, j] == pytest.approx((problem.fidelity(up) - problem.fidelity(down)) / (2 * h), rel=1e-6)


def test_propagation_matches_split_operator():
    grid, states = oscillator()
    problem = ControlProblem(grid, grid.x_vals, states[0], states[1], 2.0, 40)
    fields = np.full(problem.shape, 0.5)
    tilted = so.Grid1d((-10, 10), 128, so.FunctionPotential(lambda x: x**2 / 2 + 0.5 * x), so.Gaussian1d(0, 1, 0))
    tilted.psi = problem.psi0
    so.SplitOperator().propagate(tilted, problem.dt, problem.n_steps)
    # T/2 V T/2 here, V/2 T V/2 in SplitOperator: both second order, so they agree to O(dt^2)
    assert np.allclose(problem.propagate(fields), tilted.psi, atol=1e-3)


def test_linear_drive_of_oscillator_is_limited_to_one_over_e():
    grid, states = oscillator()
    problem = ControlProblem(grid, grid.x_vals, states[0], states[1], 6.0, 120)
    _, history = grape(problem, 0.1 * np.sin(problem.times), iterations=200)
    assert history[-1] == pytest.approx(np.exp(-1), abs=2e-4)


def test_grape_respects_bounds_and_rejects_nonlinear_grids():
    grid, states = oscillator(0.2)
    problem = ControlProblem(grid, grid.x_vals, states[0], states[1], 4.0, 80)
    fields, history = grape(problem, np.zeros(problem.shape), iterations=30, bounds=(-2, 2))
    assert np.abs(fields).max() <= 2 + 1e-12
    assert history[-1] > history[0]
    nonlinear = so.Grid1d((-10, 10), 64, so.HarmOscPot(1.0), so.Gaussian1d(0, 1, 0), g=1.0)
    with pytest.raises(ValueError):
        ControlProblem(nonlinear, nonlinear.x_vals, states[0][::2], states[1][::2], 1.0, 10)
