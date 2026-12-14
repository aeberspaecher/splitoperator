import numpy as np
import pytest

import so_schroedinger as so


def fock_darwin(B, n_levels, omega0=1.0):
    big = np.sqrt(omega0**2 + B**2 / 4)
    levels = [(2 * n + abs(m) + 1) * big - m * B / 2 for n in range(10) for m in range(-20, 21)]
    return np.sort(levels)[:n_levels]


@pytest.mark.parametrize("B", [0.5, 2.0, -1.0])
def test_fock_darwin_spectrum(B):
    grid = so.Grid2d(((-10, 10), (-10, 10)), 96, so.HarmOscPot2d(1.0), so.Gaussian2d(0, 0, 1), magnetic_field=B)
    assert np.allclose(so.diagonalize(grid, 8, return_states=False), fock_darwin(B, 8), atol=1e-9)


def test_rotation_equals_magnetic_field_without_diamagnetic_term():
    # a rotating frame with Omega = B/2 in a trap with omega^2 = 1 + B^2/4 is the same Hamiltonian
    B = 1.0
    rotating = so.Grid2d(
        ((-10, 10), (-10, 10)), 96, so.HarmOscPot2d(np.sqrt(1 + B**2 / 4)), so.Gaussian2d(0, 0, 1), rotation=B / 2
    )
    assert np.allclose(so.diagonalize(rotating, 6, return_states=False), fock_darwin(B, 6), atol=1e-9)


def test_cyclotron_orbit_and_energy():
    B = 1.0
    grid = so.Grid2d(
        ((-15, 15), (-15, 15)),
        128,
        so.ConstantPotential(0.0),
        so.Gaussian2d(0, 0, 1.0, 1.0, 2.0, 0.0),
        magnetic_field=B,
    )
    e0 = grid.energy()
    # quarter period: the center of a positive charge moving in +x turns towards -y
    so.SplitOperator().propagate(grid, np.pi / 2 / B / 200, 200)
    x, y = grid.expectation_r()
    assert (x, y) == (pytest.approx(2.0, abs=1e-3), pytest.approx(-2.0, abs=1e-3))
    assert grid.energy() == pytest.approx(e0, rel=1e-5)


def test_imaginary_time_and_lz():
    grid = so.Grid2d(((-10, 10), (-10, 10)), 96, so.HarmOscPot2d(1.0), so.Gaussian2d(0, 0, 1), magnetic_field=2.0)
    assert so.ground_state(grid) == pytest.approx(np.sqrt(2), abs=1e-6)
    assert grid.expectation_lz() == pytest.approx(0.0, abs=1e-6)
    # a state with angular momentum 1
    X, Y = grid.X, grid.Y
    grid.psi = (X + 1j * Y) * np.exp(-(X**2 + Y**2) / 2)
    assert grid.expectation_lz() == pytest.approx(1.0, abs=1e-8)
