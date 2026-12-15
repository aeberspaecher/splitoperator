import numpy as np
import pytest
from scipy.integrate import solve_ivp

import so_schroedinger as so
from so_schroedinger import scattering as sc
from so_schroedinger import units


def exact_amplitudes(pot, E, X=30.0):
    """t and r of a 1d potential from the stationary equation, integrated from the right."""
    k = np.sqrt(2 * E)
    sol = solve_ivp(
        lambda x, y: [y[1], 2 * (pot.V(x, 0).real - E) * y[0]],
        [X, -X],
        [np.exp(1j * k * X), 1j * k * np.exp(1j * k * X)],
        rtol=1e-11,
        atol=1e-12,
    )
    psi, dpsi = sol.y[0, -1], sol.y[1, -1]
    incoming = (psi + dpsi / (1j * k)) / 2 * np.exp(1j * k * X)
    reflected = (psi - dpsi / (1j * k)) / 2 * np.exp(-1j * k * X)
    return 1 / incoming, reflected / incoming


def test_gaussian_momentum_amplitude():
    x = np.linspace(-60, 60, 4096, endpoint=False)
    psi = so.Gaussian1d(5.0, 2.0, 1.2).psi(x)
    k = np.linspace(0.2, 2.0, 7)
    assert sc.momentum_amplitude(x, psi, k) == pytest.approx(sc.gaussian_momentum_amplitude(5.0, 2.0, 1.2, k))


def test_smatrix_of_the_eckart_barrier():
    pot = so.EckartPotential1d(0.0, 0.5, 1.0)
    L, sigma, p0 = 40.0, 4.0, 1.0
    grid = so.Grid1d(
        (-200, 200), 2048, pot, so.Gaussian1d(-L, sigma, p0), absorber=so.ManolopoulosAbsorber1d(0.05, -200, 200)
    )
    refs = [so.Gaussian1d(L, sigma, p0).psi(grid.x_vals), so.Gaussian1d(-L - 10, sigma, -p0).psi(grid.x_vals)]
    cc = sc.CrossCorrelation(refs)
    cc(grid)
    so.SplitOperator().propagate(grid, 0.05, 8000, callback=cc)
    E = np.linspace(0.2, 0.9, 5)
    k = np.sqrt(2 * E)
    a = sc.gaussian_momentum_amplitude(-L, sigma, p0, k)
    t = cc.smatrix(E, a, k, sc.gaussian_momentum_amplitude(L, sigma, p0, k), k, 0)
    r = cc.smatrix(E, a, k, sc.gaussian_momentum_amplitude(-L - 10, sigma, -p0, -k), -k, 1)
    exact = np.array([exact_amplitudes(pot, e) for e in E])
    assert t == pytest.approx(exact[:, 0], abs=3e-3)  # amplitude and phase
    assert r == pytest.approx(exact[:, 1], abs=3e-3)


def test_collinear_geometry():
    m = sc.HYDROGEN_MASS
    reaction = sc.CollinearReaction(m, m, m)
    assert np.degrees(reaction.skew_angle) == pytest.approx(60.0)
    X, Y = reaction.to_grid(np.array([3.0, 7.0]), np.array([1.4, 2.0]), "product")
    R, r = reaction.jacobi(X, Y, "product")
    assert R == pytest.approx([3.0, 7.0]) and r == pytest.approx([1.4, 2.0])
    r_ab, r_bc = reaction.bond_lengths(X, Y)
    assert r_ab == pytest.approx([1.4, 2.0])
    # the two valleys are mirror images about the Y axis
    Xp, Yp = reaction.to_grid(7.0, 1.4, "product")
    Xr, Yr = reaction.to_grid(7.0, 1.4, "reactant")
    assert (Xp, Yp) == pytest.approx((-Xr, Yr))
    leps = sc.LEPSPotential(reaction, 4.7466 * units.eV, 1.942 / units.angstrom, 0.7416 * units.angstrom, 0.14)
    r = np.linspace(1.2, 2.5, 500)
    assert leps.of_bonds(r, r).min() / units.eV == pytest.approx(0.40, abs=0.01)  # barrier height
    assert leps.of_bonds(1.4, 30.0) == pytest.approx(leps.morse(1.4))
    energies, _ = reaction.vibrational_states(leps.morse, 2)
    assert energies[0] / units.eV == pytest.approx(0.2686, abs=1e-3)  # zero point energy of H2
