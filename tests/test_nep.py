import numpy as np
import scipy.linalg as la
from scipy.special import h1vp, hankel1, jn_zeros, jv, jvp
from test_cavities import _complex_root

from so_schroedinger.cavities import Curve, DielectricCavity, stored_resonances
from so_schroedinger.nep import Ellipse, general_nep


def test_linear_eigenvalues_inside_a_circle():
    rng = np.random.default_rng(1)
    mat = rng.standard_normal((60, 60)) + 1j * rng.standard_normal((60, 60))
    exact = np.linalg.eigvals(mat)
    exact = exact[np.abs(exact - (1 + 1j)) < 4]
    res = general_nep(lambda z: mat - z * np.eye(60), (1 + 1j, 4.0), rng=0)
    assert len(res) == len(exact) > 3
    assert np.max(np.abs(np.sort_complex(res.values) - np.sort_complex(exact))) < 1e-12
    assert np.allclose(mat @ res.vectors, res.vectors * res.values, atol=1e-11)


def test_quadratic_eigenvalues_need_more_moments_than_columns():
    rng = np.random.default_rng(2)
    A0, A1, A2 = (rng.standard_normal((20, 20)) for _ in range(3))
    zero, one = np.zeros((20, 20)), np.eye(20)
    exact = la.eigvals(np.block([[zero, one], [-A0, -A1]]), np.block([[one, zero], [zero, A2]]))
    exact = exact[np.abs(exact) < 1.5]
    res = general_nep(lambda z: A0 + z * A1 + z * z * A2, (0, 1.5), n_cols=4, rng=0)
    assert len(res) == len(exact) > 8  # more than the 4 probing columns
    assert max(np.min(np.abs(res.values - e)) for e in exact) < 1e-12


def test_semisimple_double_eigenvalue_comes_out_twice():
    rng = np.random.default_rng(3)
    Q = rng.standard_normal((10, 10))
    lam = np.array([0.3, 0.3, -0.2j, 2, 3, 4, 5, 6, 7, 8])
    res = general_nep(lambda z: Q @ np.diag(np.exp(z) - np.exp(lam)) @ la.inv(Q), Ellipse(0, 1.0, 0.5), rng=0)
    assert np.allclose(np.sort_complex(res.values), [-0.2j, 0.3, 0.3], atol=1e-12)
    pair = res.vectors[:, np.abs(res.values - 0.3) < 1e-6]
    assert np.linalg.matrix_rank(pair, tol=1e-6) == 2


def test_disk_resonances_without_parity_and_a_spurious_real_root():
    # the m = 8 resonance of a disk, n = 1.5, is a cos and a sin mode: a semisimple pair
    n, m = 1.5, 8
    exact = _complex_root(lambda k: n * jvp(m, n * k) * hankel1(m, k) - jv(m, n * k) * h1vp(m, k), 7.4 - 0.1j)
    cav = DielectricCavity(Curve.circle(), n, points_per_wavelength=8)
    N = cav.points(7.7)
    res = general_nep(lambda k: cav.matrix(k, n_points=N), Ellipse(7.0 - 0.09j, 0.3, 0.15), rng=0)
    assert np.sum(np.abs(res.values - exact) < 1e-9) == 2
    # the exterior equation alone fails at Dirichlet eigenvalues of the disk at the vacuum
    # wave number, J_1(k) = 0 (twice, cos and sin): a real root no eigensolver can tell from a resonance
    j12 = jn_zeros(1, 2)[-1]
    assert np.min(np.abs(res.values - j12)) < 1e-9
    # resonances() drops it because it does not move with the refractive index (and, like
    # the determinant methods, it lists a degenerate pair once)
    k = cav.resonances((6.8, 7.2), 0.25, method="beyn", width=0.4)
    assert np.min(np.abs(k - j12)) > 1e-3 and np.min(np.abs(k - exact)) < 1e-9


def test_beyn_reproduces_stored_limacon_resonances():
    cav = DielectricCavity(Curve.limacon(0.43), 3.3, points_per_wavelength=5)
    stored = stored_resonances()["odd"]
    stored = np.sort_complex(stored[(stored.real >= 6.0) & (stored.real < 6.5)])
    # the same discretization as the stored resonances (windows of 0.5, N fixed by the upper end)
    k = cav.resonances((6.0, 6.5), 0.13, "odd", method="beyn", n_points=cav.points(7.0))
    assert len(k) == len(stored) > 3
    assert np.max(np.abs(np.sort_complex(k) - stored)) < 1e-9


def test_empty_contour_and_tuple_contour():
    res = general_nep(lambda z: np.diag([z - 5.0, z + 5.0]), (0.0, 1.0))
    assert len(res) == 0 and res.rank == 0
    assert Ellipse.around((0, 2), (-1, 0)).inside([1 - 0.5j, 2.2 + 0j]).tolist() == [True, False]


def test_scalar_problem():
    # a 1 x 1 "matrix": the zeros of an analytic function, here cos z - z inside |z - 0.7| < 0.5
    res = general_nep(lambda z: np.array([[np.cos(z) - z]]), (0.7, 0.5))
    assert len(res) == 1 and abs(res.values[0] - 0.7390851332151607) < 1e-14
