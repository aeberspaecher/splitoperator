import numpy as np
import pytest

import so_schroedinger as so
from so_schroedinger import twoparticles as tp

SIZE = ((-6.0, 6.0), (-6.0, 6.0))


def _grid(g=0.0, n=64):
    start = tp.ProductState(so.Gaussian1d(-1.0, 1.0, 0.0), so.Gaussian1d(1.0, 1.0, 0.0))
    return so.Grid2d(SIZE, n, tp.TwoParticlePotential(so.HarmOscPot(1.0), tp.contact(g, 0.2)), start)


def test_free_bosons_and_fermions_in_a_trap():
    grid = _grid()
    assert so.ground_state(grid, projector=tp.bosons) == pytest.approx(1.0, abs=1e-8)
    assert tp.entanglement_entropy(grid) == pytest.approx(0.0, abs=1e-6)
    assert np.allclose(grid.psi, grid.psi.T)
    assert so.ground_state(grid, projector=tp.fermions) == pytest.approx(2.0, abs=1e-8)
    assert np.allclose(grid.psi, -grid.psi.T)
    assert tp.entanglement_entropy(grid) == pytest.approx(np.log(2), abs=1e-6)
    assert np.sum(tp.one_body_density(grid)) * grid.dx == pytest.approx(1.0)
    assert np.sum(tp.schmidt_coefficients(grid)) == pytest.approx(1.0)


def test_interacting_bosons_match_relative_coordinate():
    g = 2.0
    grid = _grid(g)
    E2d = so.ground_state(grid, projector=tp.bosons)
    W = tp.contact(g, 0.2)
    rel = so.Grid1d(
        (-10.0, 10.0),
        512,
        so.HarmOscPot(1.0) + so.FunctionPotential(lambda u: W.V(np.sqrt(2) * u, 0.0)),
        so.Gaussian1d(0.0, 1.0, 0.0),
    )
    assert E2d == pytest.approx(0.5 + so.ground_state(rel), abs=1e-6)
    r, P = tp.pair_correlation(grid)
    assert np.sum(P) * grid.dx == pytest.approx(1.0)
    assert P[len(r) // 2] < np.max(P)  # correlation hole at r = 0


def test_product_state_and_symmetrize():
    X, Y = np.meshgrid(np.linspace(-3, 3, 16), np.linspace(-3, 3, 16), indexing="ij")
    a, b = so.Gaussian1d(-1.0, 1.0, 0.5), so.Gaussian1d(1.0, 0.7, 0.0)
    psi = tp.ProductState(a, b).psi((X, Y))
    assert np.allclose(psi, a.psi(X) * b.psi(Y))
    boson = tp.ProductState(a, b, +1).psi((X, Y))
    assert np.allclose(boson, boson.T)
    assert np.allclose(tp.symmetrize(psi, +1) + tp.symmetrize(psi, -1), psi)
    with pytest.raises(ValueError):
        tp.symmetrize(np.zeros((4, 5)))


def test_two_particle_potential():
    x1, x2 = np.meshgrid(np.linspace(-2, 2, 5), np.linspace(-2, 2, 5), indexing="ij")
    ext, w = so.HarmOscPot(1.0), so.FunctionPotential(lambda r: r**2)
    pot = tp.TwoParticlePotential(ext, w)
    assert np.allclose(pot.V((x1, x2), 0), ext.V(x1, 0) + ext.V(x2, 0) + (x1 - x2) ** 2)
    assert not pot.is_time_dependent
    assert np.allclose(tp.TwoParticlePotential().V((x1, x2), 0), 0.0)


def test_odd_projector_in_1d():
    # the projector hook also selects parity in 1d: odd states of the oscillator
    grid = so.Grid1d((-10.0, 10.0), 256, so.HarmOscPot(1.0), so.Gaussian1d(0.0, 1.0, 0.0))
    odd = lambda psi: (psi - np.roll(psi[::-1], 1)) / 2  # x -> -x on the grid x_j = -10 + j dx
    E, _ = so.lowest_eigenstates(grid, 2, projector=odd)
    assert E == pytest.approx([1.5, 3.5], abs=1e-8)
