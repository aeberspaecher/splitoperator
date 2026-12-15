import numpy as np
import pytest

import so_schroedinger as so
from so_schroedinger.bohm import BohmTrajectories, quantum_force, quantum_potential, velocity_field


def _oscillator(psi0, n=256):
    return so.Grid1d((-12, 12), n, so.HarmOscPot(1.0), psi0)


def test_velocity_of_a_moving_packet_and_of_a_real_state():
    grid = so.Grid1d((-20, 20), 512, so.ConstantPotential(0.0), so.Gaussian1d(0, 1.0, 1.5))
    v = velocity_field(grid)
    inside = np.abs(grid.x_vals) < 3
    assert np.allclose(v[inside], 1.5, atol=1e-8)
    still = _oscillator(so.Gaussian1d(0, 1.0, 0.0))
    assert np.max(np.abs(velocity_field(still))) < 1e-10


def test_quantum_potential_balances_the_trap_in_the_ground_state():
    # ground state of the oscillator: Q = 1/2 - x^2/2, so V + Q = E = 1/2 and the forces cancel
    grid = _oscillator(so.Gaussian1d(0, 1.0, 0.0))
    inside = np.abs(grid.x_vals) < 3
    Q = quantum_potential(grid)
    assert np.allclose((grid.V.real + Q)[inside], 0.5, atol=1e-6)
    assert np.allclose((quantum_force(grid) - grid.x_vals)[inside], 0.0, atol=1e-5)


def test_coherent_state_trajectories_move_rigidly():
    x0 = 2.0
    grid = _oscillator(so.Gaussian1d(x0, 1.0, 0.0))
    traj = BohmTrajectories.from_quantiles(grid, 9)
    traj(grid)
    so.SplitOperator().propagate(grid, 0.01, 300, callback=traj, every=1)
    shift = traj.positions - traj.positions[0]
    assert np.allclose(shift, (x0 * (np.cos(traj.t) - 1))[:, None], atol=2e-4)


def test_trajectories_keep_their_quantiles():
    # in 1d trajectories do not cross, so a point at a quantile of |psi|^2 stays at that quantile
    psi = lambda x: (1 + 1.2 * x) * np.exp(-(x**2) / 2)  # noqa: E731
    grid = _oscillator(so.Gaussian1d(0, 1, 0))
    grid.psi = psi(grid.x_vals) + 0j
    grid.renormalize_psi()
    traj = BohmTrajectories.from_quantiles(grid, 11)
    traj(grid)
    so.SplitOperator().propagate(grid, 0.005, 1000, callback=traj, every=4)
    later = BohmTrajectories.from_quantiles(grid, 11)
    assert np.allclose(traj.positions[-1], later._start, atol=1e-3)
    assert np.all(np.diff(traj.positions, axis=1) > 0)


def test_circulating_state_in_2d():
    # the m = 1 state (x + iy) e^{-r^2/2} of the 2d oscillator: v = (-y, x) / r^2, points circle at 1/r^2
    grid = so.Grid2d(((-8, 8), (-8, 8)), 128, so.HarmOscPot2d(1.0), so.Gaussian2d(0, 0, 1.0))
    grid.psi = (grid.X + 1j * grid.Y) * np.exp(-(grid.X**2 + grid.Y**2) / 2)
    grid.renormalize_psi()
    vx, vy = velocity_field(grid)
    r2 = grid.X**2 + grid.Y**2
    ring = (r2 > 0.5) & (r2 < 9)
    assert np.allclose(vx[ring], -grid.Y[ring] / r2[ring], atol=1e-6)
    assert np.allclose(vy[ring], grid.X[ring] / r2[ring], atol=1e-6)
    traj = BohmTrajectories([[1.0, 0.0], [2.0, 0.0]])
    traj(grid)
    so.SplitOperator().propagate(grid, 0.01, 200, callback=traj, every=2)
    angle = np.arctan2(traj.positions[-1, :, 1], traj.positions[-1, :, 0])
    assert np.allclose(angle, [2.0 - 2 * np.pi * 0, 2.0 / 4], atol=2e-3)
    assert np.allclose(np.hypot(*traj.positions[-1].T), [1.0, 2.0], atol=1e-3)


def test_velocity_is_mechanical_in_a_magnetic_field():
    grid = so.Grid2d(
        ((-8, 8), (-8, 8)), 64, so.HarmOscPot2d(1.0), so.Gaussian2d(0, 0, 1.0, 1.0, 0.3, 0.0), magnetic_field=0.8
    )
    free = so.Grid2d(((-8, 8), (-8, 8)), 64, so.HarmOscPot2d(1.0), so.Gaussian2d(0, 0, 1.0, 1.0, 0.3, 0.0))
    (vx, vy), (ux, uy) = velocity_field(grid), velocity_field(free)
    assert np.allclose(vx - ux, 0.4 * grid.Y) and np.allclose(vy - uy, -0.4 * grid.X)


def test_from_density_samples_the_density():
    grid = _oscillator(so.Gaussian1d(1.0, 1.0, 0.0))
    traj = BohmTrajectories.from_density(grid, 20000, rng=3)
    assert traj._start.mean() == pytest.approx(1.0, abs=0.02)
    assert traj._start.std() == pytest.approx(np.sqrt(0.5), abs=0.02)
    with pytest.raises(ValueError):
        plane = so.Grid2d(((-4, 4), (-4, 4)), 16, so.HarmOscPot2d(1.0), so.Gaussian2d(0, 0, 1))
        BohmTrajectories.from_quantiles(plane, 3)


def test_velocity_of_a_two_component_wavefunction():
    # the components carry their own currents: v = (rho_a v_a + rho_b v_b) / (rho_a + rho_b)
    mc = so.multicomponent
    free = mc.MatrixPotential([[so.ConstantPotential(0.0), None], [None, so.ConstantPotential(0.0)]])
    a, b = so.Gaussian1d(0, 1.0, 1.0), so.Gaussian1d(0, 2.0, -0.5)
    grid = mc.MultiGrid1d((-20, 20), 512, free, [a, b])
    x = grid.x_vals
    rho_a, rho_b = np.abs(a.psi(x)) ** 2, np.abs(b.psi(x)) ** 2
    inside = np.abs(x) < 3
    v = velocity_field(grid)
    assert np.allclose(v[inside], ((rho_a - 0.5 * rho_b) / (rho_a + rho_b))[inside], atol=1e-8)
    # trajectories split the total density into equal shares and keep them
    traj = BohmTrajectories.from_quantiles(grid, 7)
    traj(grid)
    so.SplitOperator().propagate(grid, 0.01, 200, callback=traj, every=2)
    later = BohmTrajectories.from_quantiles(grid, 7)
    assert np.allclose(traj.positions[-1], later._start, atol=2e-3)
    with pytest.raises(ValueError):
        quantum_potential(grid)
