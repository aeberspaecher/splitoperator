import numpy as np
import pytest
from scipy.linalg import expm

import so_schroedinger as so

mc = so.multicomponent


def test_potential_propagator_is_matrix_exponential():
    V = mc.MatrixPotential([[0.3, 0.2 - 0.1j], [None, -0.1]])
    grid = mc.MultiGrid1d((-10, 10), 64, V, [so.Gaussian1d(0, 1, 0), None])
    matrix = np.array([[0.3, 0.2 - 0.1j], [0.2 + 0.1j, -0.1]])
    assert np.allclose(grid.V[:, :, 3], matrix)
    assert np.allclose(grid.potential_propagator(0.7)[5], expm(-0.7j * matrix))
    with pytest.raises(TypeError):
        mc.MultiGrid1d((-10, 10), 64, so.HarmOscPot(1.0), [None])
    with pytest.raises(ValueError):
        mc.MultiGrid1d((-10, 10), 64, V, [None])


def test_uncoupled_components_match_scalar_propagation():
    V = mc.MatrixPotential([[so.HarmOscPot(1.0), None], [None, so.HarmOscPot(1.0, x0=1.0)]])
    packet = so.Gaussian1d(-2.0, 1.0, 0.5)
    multi = mc.MultiGrid1d((-15, 15), 256, V, [packet, packet])
    single = [so.Grid1d((-15, 15), 256, so.HarmOscPot(1.0, x0=x0), packet) for x0 in (0.0, 1.0)]
    prop = so.SplitOperator()
    prop.propagate(multi, 0.01, 300)
    for i, grid in enumerate(single):
        so.SplitOperator().propagate(grid, 0.01, 300)
        assert np.allclose(multi.psi[i], grid.psi, atol=1e-10)
    assert multi.populations() == pytest.approx([1.0, 1.0])


def test_spin_half_spectrum_from_diagonalize_and_imaginary_time():
    for field in [(0.2, None, None), (None, 0.2, None)]:  # real and complex Hermitian coupling
        V = mc.MatrixPotential.spin_half(field, scalar=so.HarmOscPot(1.0))
        grid = mc.MultiGrid1d((-10, 10), 128, V, [so.Gaussian1d(0, 1, 0), None])
        energies, states = so.diagonalize(grid, 4)
        assert np.allclose(energies, [0.3, 0.7, 1.3, 1.7], atol=1e-8)
        assert states.shape == (4, 2, 128)
    assert so.ground_state(grid) == pytest.approx(0.3, abs=1e-6)
    assert grid.energy() == pytest.approx(0.3, abs=1e-6)
    assert grid.populations() == pytest.approx([0.5, 0.5], abs=1e-3)
    assert grid.adiabatic_populations() == pytest.approx([1.0, 0.0], abs=1e-6)


def test_landau_zener_probability():
    alpha, delta, x0, p0 = 0.02, 0.03, -60.0, 1.0
    V = mc.MatrixPotential([[so.LinearPotential1d(-alpha), delta], [None, so.LinearPotential1d(alpha)]])
    grid = mc.MultiGrid1d((-200, 200), 4096, V, [so.Gaussian1d(x0, 10.0, p0), None])
    v = np.sqrt(p0**2 - 2 * alpha * x0)
    so.SplitOperator().propagate(grid, 0.05, int(130 / v / 0.05))
    assert grid.populations()[0] == pytest.approx(np.exp(-2 * np.pi * delta**2 / (v * 2 * alpha)), abs=2e-3)
    assert grid.populations().sum() == pytest.approx(1.0)


def test_multigrid_2d_and_absorber():
    V = mc.MatrixPotential.spin_half((None, None, so.FunctionPotential(lambda r: 0.5 * r[0])))
    packet = so.Gaussian2d(0.0, 0.0, 1.0)
    grid = mc.MultiGrid2d(
        ((-8, 8), (-8, 8)), 64, V, [packet, packet], absorber=so.BoundaryAbsorber2d(((-8, 8), (-8, 8)), 2.0, 1.0)
    )
    obs = so.analyzers.Observables()
    obs(grid)
    so.SplitOperator().propagate(grid, 0.02, 100, callback=obs, every=50)
    up, down = grid.component_density(0), grid.component_density(1)
    assert np.sum(grid.X * up) < 0 < np.sum(grid.X * down)  # spin up goes to -x
    assert obs.norm[-1] <= obs.norm[0]
