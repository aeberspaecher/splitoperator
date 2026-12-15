import numpy as np
import pytest
from scipy.integrate import solve_ivp

import so_schroedinger as so


def _free_grid(field, x0=4.0):
    return so.Grid2d(
        ((-12, 12), (-12, 12)), 128, so.ConstantPotential(0.0), so.Gaussian2d(x0, 0, 1.5), magnetic_field=field
    )


def test_constant_callable_field_equals_constant_field():
    a, b = _free_grid(1.0), _free_grid(lambda t: 1.0)
    assert b.update_pot and not a.update_pot
    for grid in (a, b):
        so.SplitOperator().propagate(grid, 0.02, 100)
    assert np.allclose(a.psi, b.psi, atol=1e-12)
    assert b.magnetic_field == 1.0 and b.lz_coefficient == 0.5


def _faraday_kick(dt, tau=2.0, b1=1.0, x0=4.0):
    def field(t):
        return b1 * min(t / tau, 1.0)

    grid = _free_grid(field, x0)
    so.SplitOperator().propagate(grid, dt, int(round(4.0 / dt)))

    def rhs(t, u):
        x, y, vx, vy = u
        b, db = field(t), (b1 / tau if t < tau else 0.0)
        return [vx, vy, db / 2 * y + vy * b, -db / 2 * x - vx * b]

    exact = solve_ivp(rhs, (0, 4.0), [x0, 0, 0, 0], rtol=1e-10, atol=1e-10, max_step=0.01).y[:2, -1]
    return np.hypot(*(np.array(grid.expectation_r()) - exact)), grid


def test_ramped_field_kicks_like_faraday_and_is_second_order():
    # Ehrenfest is exact for this quadratic Hamiltonian: the centre follows the classical orbit
    # in the induced electric field E = dB/dt (y, -x)/2 plus the Lorentz force
    err_coarse, _ = _faraday_kick(0.04)
    err_fine, grid = _faraday_kick(0.02)
    assert err_fine < 2e-3
    assert 3.0 < err_coarse / err_fine < 5.0
    assert grid.magnetic_field == 1.0
    # the canonical angular momentum is conserved (it is 0 for a packet at rest without field)
    assert abs(grid.expectation_lz()) < 1e-3


def test_time_dependent_rotation_matches_lab_frame():
    # a rotating frame Omega(t) for a rotation-invariant trap only rotates the state:
    # psi_rot(r, t) = psi_lab(R(phi(t)) r, t) with phi(t) = int Omega dt
    def omega(t):
        return 0.3 * t

    kwargs = dict(potential=so.HarmOscPot2d(1.0), psi0=so.Gaussian2d(3.0, 0, 1.0, 1.0, 0.0, 1.0))
    lab = so.Grid2d(((-10, 10), (-10, 10)), 128, **kwargs)
    rot = so.Grid2d(((-10, 10), (-10, 10)), 128, rotation=omega, **kwargs)
    for grid in (lab, rot):
        so.SplitOperator().propagate(grid, 0.01, 200)
    phi = 0.15 * 2.0**2
    x, y = lab.expectation_r()
    xr, yr = rot.expectation_r()
    assert np.allclose([xr, yr], [np.cos(phi) * x + np.sin(phi) * y, -np.sin(phi) * x + np.cos(phi) * y], atol=1e-4)
    assert rot.rotation == pytest.approx(0.6)


def test_damping_shrinks_a_coherent_state_exponentially():
    # with H -> (1 - i gamma) H, a coherent state stays coherent with alpha(t) = alpha e^{-(i + gamma) t}
    gamma, x0 = 0.05, 3.0
    grid = so.Grid1d((-15, 15), 256, so.HarmOscPot(1.0), so.Gaussian1d(x0, 1.0, 0.0))
    prop = so.SplitOperator(damping=gamma)
    xs = []
    for _ in range(40):
        prop.propagate(grid, 0.01, 25)
        xs.append(grid.expectation_x())
    t = 0.25 * np.arange(1, 41)
    assert grid.psi_norm == pytest.approx(1.0, abs=1e-12)
    assert grid.t == pytest.approx(10.0)
    assert np.allclose(xs, x0 * np.exp(-gamma * t) * np.cos(t), atol=1e-4)


def test_damped_condensate_relaxes_to_the_ground_state():
    trap = so.HarmOscPot2d(1.0)
    ref = so.Grid2d(((-8, 8), (-8, 8)), 64, trap, so.Gaussian2d(0, 0, 2.0), g=50.0)
    so.ground_state(ref)
    grid = so.Grid2d(((-8, 8), (-8, 8)), 64, trap, so.Gaussian2d(1.0, 0.5, 2.0), g=50.0)
    so.SplitOperator(damping=0.1).propagate(grid, 0.01, 6000)
    assert grid.energy() == pytest.approx(ref.energy(), rel=1e-5)
    assert abs(np.vdot(ref.psi, grid.psi)) * grid.dV == pytest.approx(1.0, abs=1e-5)


def test_damping_checks():
    with pytest.raises(ValueError):
        so.SplitOperator(damping=-0.1)
    with pytest.raises(ValueError):
        so.SplitOperator(damping=0.1, order=4)
    grid = so.Grid1d((-10, 10), 64, so.HarmOscPot(1.0), so.Gaussian1d(0, 1, 0))
    with pytest.raises(ValueError):
        so.SplitOperator(damping=0.1).step(grid, -0.01j)
