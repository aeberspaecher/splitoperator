import numpy as np
import pytest

import so_schroedinger as so
from so_schroedinger import bec


def test_thomas_fermi_limit_and_chemical_potential():
    g = 1000.0
    grid = so.Grid1d((-20, 20), 1024, so.HarmOscPot(1.0), so.Gaussian1d(0, 1, 0), g=g)
    mu_tf, psi_tf = bec.thomas_fermi(grid)
    assert mu_tf == pytest.approx((3 * g / (4 * np.sqrt(2))) ** (2 / 3), rel=1e-3)
    assert np.sum(psi_tf**2) * grid.dx == pytest.approx(1.0)
    so.ground_state(grid, start=psi_tf)
    assert grid.chemical_potential() == pytest.approx(mu_tf, rel=1e-3)
    # virial-like relation of the energy functional: E = mu - E_int
    assert grid.energy() == pytest.approx(grid.chemical_potential() - grid.expectation_interaction())
    with pytest.raises(ValueError):
        so.lowest_eigenstates(grid, 2)
    with pytest.raises(ValueError):
        so.diagonalize(grid, 2)


def test_linear_grid_has_no_interaction():
    grid = so.Grid1d((-10, 10), 256, so.HarmOscPot(1.0), so.Gaussian1d(0, 1, 0))
    assert grid.g == 0.0 and grid.expectation_interaction() == 0.0
    assert grid.chemical_potential() == pytest.approx(grid.energy())


def test_bright_soliton_keeps_its_shape_and_energy():
    g = -10.0
    soliton = bec.BrightSoliton1d(0.0, g, p0=0.5)
    grid = so.Grid1d((-40, 40), 1024, so.ConstantPotential(0.0), soliton, g=g)
    assert grid.psi_norm == pytest.approx(1.0)
    # E = -g^2/24 + p0^2/2 for a soliton of norm 1
    assert grid.energy() == pytest.approx(-(g**2) / 24 + 0.5**2 / 2, rel=1e-6)
    start = grid.density.copy()
    so.SplitOperator().propagate(grid, 0.005, 2000)  # t = 10, moves by 5
    shifted = np.roll(start, int(round(5.0 / grid.dx)))
    assert np.max(np.abs(shifted - grid.density)) < 0.01 * start.max()
    assert grid.energy() == pytest.approx(-(g**2) / 24 + 0.5**2 / 2, rel=1e-4)
    with pytest.raises(ValueError):
        bec.BrightSoliton1d(0.0, 1.0)


def test_dark_soliton_is_stationary_at_the_center():
    grid = so.Grid1d((-12, 12), 512, so.HarmOscPot(1.0), so.Gaussian1d(0, 1, 0), g=200)
    so.ground_state(grid, start=bec.thomas_fermi(grid)[1])
    bec.imprint_dark_soliton(grid, x0=0.0)
    assert grid.density[np.argmin(np.abs(grid.x_vals))] < 1e-6
    so.SplitOperator().propagate(grid, 1e-3, 1000)
    center = np.abs(grid.x_vals) < 0.5
    assert grid.density[center].min() < 1e-3
    with pytest.raises(ValueError):
        bec.imprint_dark_soliton(grid, x0=0.0, v=100.0)


def test_breathing_mode_in_2d_is_at_twice_the_trap_frequency():
    from scipy.optimize import curve_fit

    grid = so.Grid2d(((-8, 8), (-8, 8)), (64, 64), so.HarmOscPot2d(1.0), so.Gaussian2d(0, 0, 1), g=100.0)
    so.ground_state(grid, start=bec.thomas_fermi(grid)[1])
    quenched = so.Grid2d(((-8, 8), (-8, 8)), (64, 64), so.HarmOscPot2d(1.2), so.Gaussian2d(0, 0, 1), g=100.0)
    quenched.psi = grid.psi
    t, r2 = [], []

    def radius(g_):
        t.append(g_.t)
        r2.append(np.sum((g_.X**2 + g_.Y**2) * g_.density) * g_.dV)

    radius(quenched)
    so.SplitOperator().propagate(quenched, 0.004, 1000, callback=radius, every=10)
    p0 = [np.mean(r2), np.ptp(r2) / 2, 2.4, 0]
    params, _ = curve_fit(lambda t, a, b, w, p: a + b * np.cos(w * t + p), t, r2, p0=p0)
    assert params[2] == pytest.approx(2.4, rel=1e-4)
