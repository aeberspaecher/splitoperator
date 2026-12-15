import numpy as np
import pytest

import so_schroedinger as so


def coupled(lam):
    pot = so.FunctionPotential(lambda r: r[0] ** 2 / 2 + r[1] ** 2 + lam * r[0] * r[1] ** 2)
    return so.Grid2d(((-10, 10), (-10, 10)), 96, pot, so.Gaussian2d(x0=2.0, y0=0.5, sigma_x=1.0, sigma_y=0.7))


def test_hartree_is_exact_for_a_separable_potential():
    grid = coupled(0.0)
    tdh = so.tdh.Hartree(grid)
    so.SplitOperator().propagate(grid, 0.01, 300)
    tdh.propagate(0.01, 300)
    assert tdh.t == pytest.approx(grid.t)
    assert np.vdot(tdh.psi, grid.psi) * grid.dV == pytest.approx(1.0, abs=1e-10)


def test_hartree_misses_correlation_but_conserves_energy():
    grid = coupled(0.2)
    tdh = so.tdh.Hartree(grid)
    e0 = tdh.energy()
    assert e0 == pytest.approx(grid.energy(), abs=1e-10)
    so.SplitOperator().propagate(grid, 0.01, 1200)
    tdh.propagate(0.01, 1200)
    fidelity = abs(np.vdot(tdh.psi, grid.psi) * grid.dV)
    assert 0.95 < fidelity < 0.999
    assert tdh.energy() == pytest.approx(e0, abs=1e-4)
    assert np.sum(np.abs(tdh.psi) ** 2) * grid.dV == pytest.approx(1.0, abs=1e-10)
