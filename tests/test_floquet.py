import numpy as np
import pytest

import so_schroedinger as so
from so_schroedinger.floquet import floquet_populations, floquet_states, fold_quasienergy


def test_fold_quasienergy():
    omega = 0.5
    e = fold_quasienergy(np.array([0.0, 0.25, 0.3, -0.26, 1.1]), omega)
    assert np.allclose(e, [0.0, -0.25, -0.2, 0.24, 0.1])
    assert np.all((e >= -omega / 2) & (e < omega / 2))


def test_static_full_basis_matches_diagonalize():
    grid = so.Grid1d((-8.0, 8.0), 48, so.HarmOscPot(1.0), so.Gaussian1d(0.0, 1.0, 0.0))
    period = 2.0
    eps, states = floquet_states(grid, period, 200, propagator=so.SplitOperator(order=4))
    assert states.shape == (48, 48)
    energies, _ = so.diagonalize(grid, 3)
    for E in energies:
        assert np.min(np.abs(eps - fold_quasienergy(E, 2 * np.pi / period))) < 1e-6


def test_driven_oscillator_shift():
    """H = p^2/2 + w0^2 x^2/2 + F x cos(w t): all levels shift by -F^2 / (4 (w0^2 - w^2))."""
    w0, w, F = 1.0, 0.7, 0.1
    drive = so.HarmOscPot(w0) + (lambda t: F * np.cos(w * t)) * so.LinearPotential1d(1.0)
    grid = so.Grid1d((-12.0, 12.0), 128, drive, so.Gaussian1d(0.0, 1.0, 0.0))
    undriven = so.Grid1d((-12.0, 12.0), 128, so.HarmOscPot(w0), so.Gaussian1d(0.0, 1.0, 0.0))
    _, basis = so.diagonalize(undriven, 14)
    period = 2 * np.pi / w
    eps, states, lam = floquet_states(
        grid, period, 400, basis=basis, propagator=so.SplitOperator(order=4), return_eigenvalues=True
    )
    shift = -(F**2) / (4 * (w0**2 - w**2))
    for n in range(4):
        expected = fold_quasienergy(w0 * (n + 0.5) + shift, w)
        assert np.min(np.abs(eps - expected)) < 1e-6
    best = np.argsort(np.abs(lam))[-4:]
    assert np.all(np.abs(lam[best]) > 0.999)
    # at t = 0 the Floquet ground state is the oscillator ground state displaced to the
    # classical periodic orbit x = A cos(w t), A = -F / (w0^2 - w^2)
    weights = floquet_populations(grid, states, basis[0])
    A = -F / (w0**2 - w**2)
    assert weights.max() == pytest.approx(np.exp(-(A**2) * w0 / 2), abs=1e-4)
    assert weights.sum() == pytest.approx(1.0, abs=1e-6)


def test_grid_is_restored():
    drive = so.HarmOscPot(1.0) + (lambda t: 0.1 * np.cos(t)) * so.LinearPotential1d(1.0)
    grid = so.Grid1d((-8.0, 8.0), 64, drive, so.Gaussian1d(1.0, 1.0, 0.5))
    grid.t = 0.3
    psi = grid.psi.copy()
    _, basis = so.diagonalize(so.Grid1d((-8.0, 8.0), 64, so.HarmOscPot(1.0), so.Gaussian1d(0, 1, 0)), 4)
    floquet_states(grid, 2 * np.pi, 50, basis=basis)
    assert grid.t == 0.3
    assert np.array_equal(grid.psi, psi)


def test_nonlinear_rejected():
    grid = so.Grid1d((-8.0, 8.0), 64, so.HarmOscPot(1.0), so.Gaussian1d(0.0, 1.0, 0.0), g=1.0)
    with pytest.raises(ValueError):
        floquet_states(grid, 1.0, 10)
