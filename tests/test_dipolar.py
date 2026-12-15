import numpy as np
import pytest
from scipy.integrate import quad

import so_schroedinger as so
from so_schroedinger.dipolar import DipolarInteraction, QuantumFluctuations, dipolar_dispersion, lhy_coefficient


class Gaussian3d:
    def __init__(self, s_perp, s_z):
        self.s_perp, self.s_z = s_perp, s_z

    def psi(self, r):
        x, y, z = r
        return np.exp(-(x**2 + y**2) / (4 * self.s_perp**2) - z**2 / (4 * self.s_z**2))


@pytest.mark.parametrize("s_z", [0.6, 1.0, 2.0])
def test_dipolar_energy_of_gaussian_cloud(s_z):
    terms = [DipolarInteraction(1.0)]
    grid = so.Grid3d(((-10, 10),) * 3, 48, so.HarmOscPot3d(1.0), Gaussian3d(1.0, s_z), mean_field=terms)
    rho = grid.density / (np.sum(grid.density) * grid.dV)

    def integrand(u):
        return (3 * u**2 - 1) * np.sqrt(np.pi) / (4 * ((1 - u**2) + s_z**2 * u**2) ** 1.5)

    expected = 0.5 / (2 * np.pi) ** 3 * 2 * np.pi * quad(integrand, -1, 1)[0]
    assert grid.mean_field[0].energy(grid, rho) == pytest.approx(expected, rel=1e-5, abs=1e-12)
    assert np.sign(expected) == np.sign(1.0 - s_z) or s_z == 1.0  # pancake repels, cigar attracts


def test_quasi_2d_kernel_limits():
    grid = so.Grid2d(((-50, 50),) * 2, 256, so.ConstantPotential(0.0), so.Gaussian2d(0, 0, 1))
    kernel = DipolarInteraction(1.0, width=0.5).kernel(grid)
    norm = np.sqrt(2 * np.pi) * 0.5
    assert kernel[0, 0] == pytest.approx(2 / norm)
    # the 3d kernel averaged over the transverse Gaussian, |n(k_z)|^2 = exp(-k_z^2 l^2 / 2)
    for i in (5, 40):
        k_perp = grid.kx_vals[i]

        def integrand(kz, k_perp=k_perp):
            return (3 * kz**2 / (k_perp**2 + kz**2) - 1) * np.exp(-(kz**2) * 0.25 / 2) / (2 * np.pi)

        assert kernel[i, 0] == pytest.approx(quad(integrand, -np.inf, np.inf)[0], rel=1e-8)
    with pytest.raises(ValueError):
        DipolarInteraction(1.0).kernel(grid)
    w = dipolar_dispersion([0.5, 1.0], 1.0, 0.0, 0.0, 1.0)
    assert np.allclose(w, [0.125, 0.5])


def droplet_grid(eps_dd=1.3, n=32):
    g = 60.0
    terms = [DipolarInteraction(eps_dd * g), QuantumFluctuations(lhy_coefficient(g, eps_dd, 2e3, 0.01))]
    return so.Grid3d(((-6, 6),) * 3, n, so.HarmOscPot3d(1.0), Gaussian3d(1.0, 1.0), g=g, mean_field=terms)


def test_ground_state_chemical_potential_and_energy_conservation():
    grid = droplet_grid()
    so.ground_state(grid, dt=0.005, tol=1e-10)
    prop = so.SplitOperator()
    prop.propagate(grid, -0.005j, 20)
    assert grid.chemical_potential() == pytest.approx(prop.ground_state_energy, rel=1e-3)
    grid.renormalize_psi()
    energy = grid.energy()
    so.SplitOperator().propagate(grid, 0.005, 100)
    assert grid.energy() == pytest.approx(energy, rel=1e-6)  # a stationary state stays put


def test_magnetostriction_follows_the_dipoles():
    for axis in (2, 0):
        g = 100.0
        grid = so.Grid3d(
            ((-6, 6),) * 3,
            32,
            so.HarmOscPot3d(1.0),
            Gaussian3d(1.0, 1.0),
            g=g,
            mean_field=[DipolarInteraction(0.6 * g, axis=axis)],
        )
        so.ground_state(grid, dt=0.01, tol=1e-9)
        widths = np.array(grid.width_r())
        others = np.delete(widths, axis)
        assert widths[axis] > 1.1 * others.max()
        assert grid.is_nonlinear
    with pytest.raises(ValueError):
        so.lowest_eigenstates(grid, 2)


def test_lhy_term_energy_and_potential():
    grid = so.Grid1d((-5, 5), 64, so.HarmOscPot(1.0), so.Gaussian1d(0, 1, 0), mean_field=[QuantumFluctuations(2.0)])
    rho = grid.density / (np.sum(grid.density) * grid.dV)
    term = grid.mean_field[0]
    assert term.energy(grid, rho) == pytest.approx(0.4 * 2.0 * np.sum(rho**2.5) * grid.dV)
    # mu - E = int (U - e) for e = 2/5 gamma rho^(3/2): 3/5 of the potential energy
    assert grid.chemical_potential() - grid.energy() == pytest.approx(0.6 * 2.0 * np.sum(rho**2.5) * grid.dV)
