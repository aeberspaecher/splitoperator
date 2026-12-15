import numpy as np
import pytest

import so_schroedinger as so
from so_schroedinger import dvr

MORSE = so.MorsePotential1d(20.0, 0.7, 3.0)


def test_morse_levels_match_diagonalize():
    grid = so.Grid1d((0, 30), 512, MORSE, so.Gaussian1d(3, 0.5, 0))
    assert MORSE.n_bound == 9
    assert so.diagonalize(grid, 6, return_states=False) == pytest.approx(MORSE.levels(6), abs=1e-10)
    assert MORSE.levels().max() < MORSE.D


@pytest.mark.parametrize(
    "basis", [dvr.SincDVR(1.0, 15.0, 80), dvr.FourierDVR(0.0, 20.0, 128), dvr.HermiteDVR(160, MORSE.omega, 3.3)]
)
def test_dvr_eigenvalues_and_basis(basis):
    energies, c = basis.eigenstates(MORSE, 6)
    assert energies == pytest.approx(MORSE.levels(6), abs=1e-8)
    # theta_i(x_j) = delta_ij / sqrt(w_i)
    assert basis.basis(basis.x) * np.sqrt(basis.weights)[:, None] == pytest.approx(np.eye(basis.n), abs=1e-9)
    x = np.linspace(0.0, 15.0, 3001)
    psi = basis.wavefunction(c[1], x)
    assert np.sum(np.abs(psi) ** 2) * (x[1] - x[0]) == pytest.approx(1.0, abs=1e-6)
    assert basis.values(c[1]) == pytest.approx(basis.wavefunction(c[1], basis.x), abs=1e-8)


def test_sinc_dvr_converges_exponentially():
    errors = [np.abs(dvr.SincDVR(1.0, 15.0, n).eigenstates(MORSE, 6)[0] - MORSE.levels(6)).max() for n in (20, 40, 80)]
    assert errors[0] > 1e-1 and errors[1] < 1e-2 and errors[2] < 1e-11


def test_fourier_dvr_is_the_grid_hamiltonian():
    grid = so.Grid1d((0.0, 20.0), 96, MORSE, so.Gaussian1d(3, 0.5, 0))
    energies = dvr.FourierDVR(0.0, 20.0, 96).eigenstates(MORSE, 5)[0]
    assert energies == pytest.approx(so.diagonalize(grid, 5, return_states=False), abs=1e-9)


def test_hermite_dvr_is_exact_for_its_oscillator():
    energies = dvr.HermiteDVR(12, 1.3, 0.4).eigenstates(so.HarmOscPot(1.3, 0.4), 5)[0]
    assert energies == pytest.approx(1.3 * (np.arange(5) + 0.5), abs=1e-12)
