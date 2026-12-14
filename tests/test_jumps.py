import numpy as np
import pytest

import so_schroedinger as so

jumps = so.jumps


def test_master_equation_without_monitor_is_unitary():
    grid = so.Grid1d((-10, 10), 128, so.HarmOscPot(1.0), so.Gaussian1d(-2, 1, 0.5))
    rho0 = np.outer(grid.psi, grid.psi.conj()) * grid.dx
    rho = jumps.master_equation(grid, jumps.Localization(0.0, 1.0), rho0, 0.01, 200)
    so.SplitOperator().propagate(grid, 0.01, 200)
    assert np.allclose(rho, np.outer(grid.psi, grid.psi.conj()) * grid.dx, atol=1e-12)
    with pytest.raises(ValueError):
        g2 = so.Grid2d(((-4, 4), (-4, 4)), 16, so.HarmOscPot2d(1.0), so.Gaussian2d(0, 0, 1))
        jumps.master_equation(g2, jumps.Localization(1.0, 1.0), None, 0.1, 1)


def test_localization_decoheres_as_predicted():
    grid = so.Grid1d((-20, 20), 256, so.ConstantPotential(0.0), so.Gaussian1d(0, 1, 0))
    x = grid.x_vals
    psi = np.exp(-((x - 4) ** 2) / 2) + np.exp(-((x + 4) ** 2) / 2)
    psi = psi / np.sqrt(np.sum(np.abs(psi) ** 2) * grid.dx)
    rho0 = np.outer(psi, psi) * grid.dx
    gamma, s, t = 0.5, 1.5, 1.0
    # with a huge mass (no kinetic energy) only the dissipator acts: compare one element
    grid.k_squared = 0 * grid.k_squared
    rho = jumps.master_equation(grid, jumps.Localization(gamma, s), rho0, 0.01, 100)
    i, j = np.argmin(np.abs(x - 4)), np.argmin(np.abs(x + 4))
    d = x[i] - x[j]
    assert rho[i, j] / rho0[i, j] == pytest.approx(np.exp(-gamma * t * (1 - np.exp(-(d**2) / (8 * s**2)))), rel=1e-10)
    assert np.trace(rho).real == pytest.approx(1.0)


def test_trajectories_average_to_master_equation():
    V = so.FunctionPotential(lambda x: 0.1 * (x**2 - 9) ** 2 / 9)
    grid = so.Grid1d((-8, 8), 128, V, so.Gaussian1d(-3, 0.5, 0))
    left = grid.psi.copy() / grid.psi_norm
    monitor = jumps.RegionMeasurement.left_right(grid, 0.05, width=0.5)
    right = grid.x_vals >= 0
    dt, n = 0.5, 200
    rho = jumps.master_equation(grid, monitor, np.outer(left, left.conj()) * grid.dx, dt, n)
    exact = np.trace(rho[np.ix_(right, right)]).real
    runs, total = 200, 0.0
    counts = []
    for seed in range(runs):
        grid.psi, grid.t = left, 0.0
        counts.append(len(jumps.trajectory(grid, monitor, dt, n, rng=seed)))
        total += np.sum(grid.density[right]) * grid.dx
    assert total / runs == pytest.approx(exact, abs=0.05)
    # jumps at the constant rate gamma: Poisson statistics
    assert np.mean(counts) == pytest.approx(0.05 * dt * n, rel=0.1)


def test_jump_operators_and_restored_grid():
    grid = so.Grid1d((-10, 10), 128, so.HarmOscPot(1.0), so.Gaussian1d(-2, 1, 0.0))
    monitor = jumps.RegionMeasurement.left_right(grid, 10.0)  # sharp projectors
    events = jumps.trajectory(grid, monitor, 0.01, 50, rng=3)
    assert len(events) > 0
    side = events[-1][2]
    # right after a sharp projection the particle is on one side only
    assert grid.psi_norm == pytest.approx(1.0)
    assert np.allclose(grid._absorber0, 0.0)  # the drain is removed again
    assert side in (0, 1)
    monitor = jumps.PositionMonitor(1.0)
    assert np.allclose(monitor.drain(grid), grid.x_vals**2)
    assert np.allclose(monitor.kernel(grid), np.outer(grid.x_vals, grid.x_vals))


def test_localization_in_2d():
    grid = so.Grid2d(((-8, 8), (-8, 8)), 64, so.HarmOscPot2d(1.0), so.Gaussian2d(-3, 0, 0.7) + so.Gaussian2d(3, 0, 0.7))
    events = jumps.trajectory(grid, jumps.Localization(5.0, 0.5), 0.01, 100, rng=1)
    assert len(events) > 0
    x, _ = grid.expectation_r()
    assert abs(x) > 1.0  # collapsed onto one of the packets
