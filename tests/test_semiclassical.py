import numpy as np
import pytest

import so_schroedinger as so
from so_schroedinger.semiclassical import HermanKluk, ThawedGaussian


def exact(pot, packet, t):
    grid = so.Grid1d((-12, 25), 1024, pot, packet)
    psi0 = grid.psi.copy()
    so.SplitOperator().propagate(grid, 0.005, int(round(t / 0.005)))
    return grid, psi0


def test_both_are_exact_in_a_harmonic_potential():
    pot = so.HarmOscPot(1.0)
    grid, psi0 = exact(pot, so.Gaussian1d(1.0, 0.7, 0.5), 2.0)
    tg = ThawedGaussian(pot, 1.0, 0.7, 0.5)
    hk = HermanKluk(pot, grid.x_vals, psi0, gamma=1.3)  # not matched to the packet
    tg.propagate(0.01, 200)
    hk.propagate(0.01, 200)
    assert np.vdot(tg.psi(grid.x_vals), grid.psi) * grid.dx == pytest.approx(1.0, abs=1e-5)
    assert np.vdot(hk.psi(), grid.psi) * grid.dx == pytest.approx(1.0, abs=1e-5)


def test_herman_kluk_beats_thawed_gaussian_in_an_anharmonic_well():
    pot = so.MorsePotential1d(20.0, 0.7)
    grid, psi0 = exact(pot, so.Gaussian1d(-0.6, 0.3, 0.5), 1.0)
    tg = ThawedGaussian(pot, -0.6, 0.3, 0.5)
    tg.propagate(0.005, 200)
    hk = HermanKluk(pot, grid.x_vals, psi0, dq=0.075, dp=0.85)
    hk.propagate(0.005, 200)
    fid_tg = abs(np.vdot(tg.psi(grid.x_vals), grid.psi) * grid.dx)
    fid_hk = abs(np.vdot(hk.psi(), grid.psi) * grid.dx)
    assert fid_tg < 0.9 < 0.97 < fid_hk
    frozen = HermanKluk(pot, grid.x_vals, psi0, dq=0.075, dp=0.85, prefactor=False)
    frozen.propagate(0.005, 200)
    assert abs(np.sum(np.abs(frozen.psi()) ** 2) * grid.dx - 1) > 0.05  # no norm conservation without C_t
