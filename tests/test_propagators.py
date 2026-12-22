import numpy as np
import pytest

import so_schroedinger as so
from so_schroedinger.propagators import Chebyshev, CrankNicolson, Lanczos, Magnus4


def coherent_error(prop, dt, duration=3.0, n=512):
    grid = so.Grid1d((-20, 20), n, so.HarmOscPot(1.0), so.Gaussian1d(2.0, 1.0, 0.0))
    prop.propagate(grid, dt, int(round(duration / dt)))
    exact = so.Gaussian1d(2 * np.cos(duration), 1.0, -2 * np.sin(duration)).psi(grid.x_vals)
    assert np.sum(np.abs(grid.psi) ** 2) * grid.dx == pytest.approx(1.0, abs=1e-10)
    assert grid.t == pytest.approx(duration)
    return 1 - abs(np.vdot(exact, grid.psi) * grid.dx)


@pytest.mark.parametrize(("prop", "dt"), [(Chebyshev(), 1.5), (Lanczos(), 0.1)])
def test_global_propagators_are_exact_for_static_potentials(prop, dt):
    assert coherent_error(prop, dt) < 1e-12
    assert prop.n_hamiltonian > 0


def test_crank_nicolson_is_second_order_in_space():
    errors = [coherent_error(CrankNicolson(), 0.005, n=n) for n in (256, 512)]
    assert errors[0] / errors[1] == pytest.approx(16, rel=0.1)  # infidelity ~ (dx^2)^2


def test_time_dependent_potential_at_the_midpoint():
    # a forced oscillator: the coherent state follows the classical trajectory
    force = 0.5

    def potential(x, t):
        return x**2 / 2 - force * np.sin(t) * x

    errors = []
    for dt in (0.1, 0.05):
        grid = so.Grid1d((-20, 20), 256, so.FunctionPotential(potential, time_dependent=True), so.Gaussian1d(0, 1, 0))
        Chebyshev().propagate(grid, dt, int(round(4.0 / dt)))
        # x'' = -x + F sin t with x(0) = x'(0) = 0: x = F (sin t - t cos t) / 2
        t = 4.0
        x, p = force * (np.sin(t) - t * np.cos(t)) / 2, force * t * np.sin(t) / 2
        exact = so.Gaussian1d(x, 1.0, p).psi(grid.x_vals)
        errors.append(1 - abs(np.vdot(exact, grid.psi) * grid.dx))
    assert errors[0] / errors[1] == pytest.approx(16, rel=0.15)  # second order: infidelity ~ dt^4


def test_rejects_unsupported_grids():
    grid = so.Grid1d((-10, 10), 64, so.HarmOscPot(1.0), so.Gaussian1d(0, 1, 0), g=1.0)
    with pytest.raises(ValueError):
        Chebyshev().propagate(grid, 0.1, 1)
    with pytest.raises(ValueError):
        Lanczos().propagate(so.Grid1d((-10, 10), 64, so.HarmOscPot(1.0), so.Gaussian1d(0, 1, 0)), -0.1j, 1)
    grid2 = so.Grid2d(((-5, 5), (-5, 5)), 32, so.HarmOscPot2d(1.0), so.Gaussian2d(0, 0, 1))
    with pytest.raises(ValueError):
        CrankNicolson().propagate(grid2, 0.1, 1)
    Chebyshev().propagate(grid2, 0.1, 2)  # 2d works
    assert np.sum(np.abs(grid2.psi) ** 2) * grid2.dV == pytest.approx(1.0)


def test_magnus4_is_fourth_order():
    from so_schroedinger.propagators import Magnus4

    pot = so.FunctionPotential(lambda x, t: x**2 / 2 - 0.5 * np.sin(3 * t) * np.cos(t) * x, time_dependent=True)

    def run(prop, dt):
        grid = so.Grid1d((-20, 20), 256, pot, so.Gaussian1d(0.5, 1, 0.3))
        prop.propagate(grid, dt, int(round(4.0 / dt)))
        return grid.psi.copy(), grid.dx

    ref, dx = run(Magnus4(tol=1e-14), 0.01)
    errors = [np.sqrt(np.sum(np.abs(run(Magnus4(), dt)[0] - ref) ** 2) * dx) for dt in (0.2, 0.1)]
    assert errors[0] / errors[1] == pytest.approx(16, rel=0.15)
    assert errors[1] < 1e-6
    prop = Magnus4()
    run(prop, 0.2)
    assert prop.n_hamiltonian > 0


def test_absorbers_are_handled_or_rejected():
    def grid(strength):
        absorber = so.PowerAbsorber1d(12, strength, -40, 40)
        return so.Grid1d((-40, 40), 512, so.ConstantPotential(0.0), so.Gaussian1d(0, 2, 4), absorber=absorber)

    for prop in (Lanczos(), Magnus4()):
        with pytest.raises(ValueError, match="absorber"):
            prop.propagate(grid(1.0), 0.05, 1)
    split, cheb = grid(5.0), grid(5.0)
    so.SplitOperator().propagate(split, 0.005, 3000)
    Chebyshev().propagate(cheb, 0.1, 150)
    assert cheb.psi_norm < 0.1
    assert np.allclose(cheb.psi, split.psi, atol=1e-4)
    with pytest.raises(ValueError, match="too strong"):
        Chebyshev().propagate(grid(500.0), 0.05, 1)
