from math import factorial

import numpy as np
import pytest

import so_schroedinger as so
from so_schroedinger import scattering as sc
from so_schroedinger import spectroscopy as sp


def displaced_oscillator(d=2.0, offset=5.0):
    grid = so.Grid1d((-12, 14), 512, so.HarmOscPot(1.0, d) + offset, so.Gaussian1d(0, 1, 0))
    phi = grid.psi.copy()  # ground state of the lower oscillator HarmOscPot(1.0)
    chi1 = np.sqrt(2) * grid.x_vals * phi  # its first excited state
    cc = sc.CrossCorrelation([phi, chi1])
    cc(grid)
    so.SplitOperator().propagate(grid, 0.01, 6000, callback=cc, every=2)
    return grid, phi, chi1, cc


def test_line_shape_and_raman_of_displaced_oscillators():
    grid, phi, chi1, cc = displaced_oscillator()
    gamma, huang_rhys = 0.1, 2.0  # S = omega d^2 / 2
    E = np.linspace(4, 12, 200)
    n = np.arange(30)
    weights = np.exp(-huang_rhys) * huang_rhys**n / np.array([factorial(k) for k in n], dtype=float)
    levels = 5.0 + n + 0.5
    exact = np.sum(weights * gamma / np.pi / ((E[:, None] - levels) ** 2 + gamma**2), axis=1)
    assert sp.line_shape(cc.t, cc.C[:, 0], E, gamma) == pytest.approx(exact, abs=5e-3)
    assert np.sum(sp.absorption_spectrum(cc.t, cc.C[:, 0], E - 0.5, 0.5, gamma)) * (E[1] - E[0]) == pytest.approx(
        np.sum(weights * (levels - 0.5)), rel=0.05
    )
    # resonance Raman to the first excited level against the sum over states
    energies, states = so.diagonalize(grid, 30)
    omega = np.linspace(3, 10, 100)
    a_i, a_f = states.conj() @ phi * grid.dx, states.conj() @ chi1 * grid.dx
    expected = -np.sum(np.conj(a_f) * a_i / (omega[:, None] + 0.5 - energies + 1j * gamma), axis=1)
    assert sp.raman_amplitude(cc.t, cc.C[:, 1], omega, 0.5, gamma) == pytest.approx(expected, abs=1e-2)
    profile = sp.raman_cross_section(cc.t, cc.C[:, 1], omega, 0.5, 1.5, gamma)
    assert profile == pytest.approx(omega * (omega - 1) ** 3 * np.abs(expected) ** 2, rel=0.05, abs=1e-2)


def test_photodissociation_projection_obeys_the_sum_rule():
    # one channel: |<psi^-_E|phi>|^2 is the whole spectral density
    grid = so.Grid1d(
        (-4, 60),
        2048,
        so.FunctionPotential(lambda x: 8 * np.exp(-0.8 * x)),
        so.Gaussian1d(0, 0.7, 0),
        absorber=so.ManolopoulosAbsorber1d(1.0, -4, 60, absorb_left=False),
    )
    phi = grid.psi.copy()
    reference = so.Gaussian1d(20.0, 0.4, 3.5)
    cc = sc.CrossCorrelation(reference.psi(grid.x_vals))
    auto = so.analyzers.AutoCorrelation(phi)
    cc(grid)
    auto(grid)
    so.SplitOperator().propagate(grid, 0.004, 6000, callback=[cc, auto])
    E = np.linspace(3, 12, 10)
    k = np.sqrt(2 * E)
    amplitude = cc.projection(E, sc.gaussian_momentum_amplitude(20.0, 0.4, 3.5, k), k)
    assert np.abs(amplitude) ** 2 == pytest.approx(sp.line_shape(auto.t, auto.C, E), rel=0.02)
