import numpy as np
import pytest
from scipy.optimize import root
from scipy.special import h1vp, hankel1, jv, jvp

from so_schroedinger import cavities
from so_schroedinger.cavities import Curve, DielectricCavity, box_dimensions, fresnel_reflectivity


def _complex_root(func, start):
    sol = root(
        lambda v: [func(v[0] + 1j * v[1]).real, func(v[0] + 1j * v[1]).imag], [start.real, start.imag], tol=1e-14
    )
    return sol.x[0] + 1j * sol.x[1]


@pytest.mark.parametrize("polarization", ["TM", "TE"])
def test_disk_resonance_matches_bessel_condition(polarization):
    n, m = 1.5, 8
    eta = 1.0 if polarization == "TM" else 1 / n**2  # TE: d psi / n^2 continuous

    def condition(k):
        return eta * n * jvp(m, n * k) * hankel1(m, k) - jv(m, n * k) * h1vp(m, k)

    exact = _complex_root(condition, 7.4 - 0.1j)
    cav = DielectricCavity(Curve.circle(), n, polarization)
    for parity in ("even", "odd"):  # m = 8 is a cosine and a sine mode
        k = cav.resonances((exact.real - 0.1, exact.real + 0.1), 0.4, parity, method="contour", step=0.01)
        assert np.min(np.abs(k - exact)) < 1e-9


def test_layer_operators_on_the_circle():
    # S e^{imt} = i pi J_m H_m e^{imt}, K e^{imt} = i pi k (J_m H_m' + J_m' H_m)/2 e^{imt}
    k, m = 3.0, 2
    cav = DielectricCavity(Curve.circle(), 2.0, n_points=24)
    g = cav._geo(24)
    single, double = cav._operators(g, k, np.arange(24))
    e = np.exp(1j * m * g["t"])
    assert np.allclose(single @ e, 1j * np.pi * jv(m, k) * hankel1(m, k) * e, atol=1e-13)
    assert np.allclose(
        double @ e, 0.5j * np.pi * k * (jv(m, k) * h1vp(m, k) + jvp(m, k) * hankel1(m, k)) * e, atol=1e-13
    )


def test_parity_blocks_hold_the_zeros_of_the_full_matrix():
    cav = DielectricCavity(Curve.limacon(0.43), 3.3, n_points=96)
    full = cav.resonances((5.0, 5.6), 0.13, None, method="contour", step=0.005)
    parts = np.concatenate([cav.resonances((5.0, 5.6), 0.13, p, method="contour", step=0.01) for p in ("even", "odd")])
    assert len(full) == len(parts) > 5
    assert np.max([np.min(np.abs(parts - z)) for z in full]) < 1e-7


def test_aaa_finder_agrees_with_contour_count():
    cav = DielectricCavity(Curve.limacon(0.43), 3.3, points_per_wavelength=5)
    contour = cav.resonances((7.0, 7.5), 0.13, "odd", method="contour")
    aaa = cav.resonances((7.0, 7.5), 0.13, "odd", shift=(0.03, 0.10))
    assert len(aaa) == len(contour) > 3
    assert np.max(np.abs(np.sort_complex(aaa) - np.sort_complex(contour))) < 1e-7


def test_asymptotic_bessel_functions():
    z = np.linspace(12, 300, 2000) * (1 - 0.004j)
    h0, h1, j0, j1 = cavities._bessel01(z)
    for ours, exact in ((h0, hankel1(0, z)), (h1, hankel1(1, z)), (j0, jv(0, z)), (j1, jv(1, z))):
        assert np.max(np.abs(ours - exact) / np.abs(hankel1(0, z))) < 1e-10


def test_field_is_continuous_and_far_field_normalized():
    cav = DielectricCavity(Curve.limacon(0.43), 3.3, points_per_wavelength=8)
    k = cav.resonances((6.0, 6.6), 0.13, "even", shift=(0.03, 0.10))
    k = k[np.argmax(k.imag)]
    data = cav.boundary_data(k, "even")
    t = np.array([0.4, 1.3, 2.9])
    x, dx, _ = cav.curve(t)
    nu = np.stack([dx[1], -dx[0]]) / np.hypot(*dx)
    pts = np.concatenate([x - 0.03 * nu, x + 0.03 * nu], axis=1)
    psi = cav.field(k, pts[0], pts[1], "even", data=data)
    assert np.allclose(np.abs(psi[:3]), np.abs(psi[3:]), rtol=0.15)  # psi is continuous across the rim
    ff = cav.far_field(k, np.linspace(-np.pi, np.pi, 181), "even", data=data)
    assert np.isclose(ff.max(), 1.0) and ff.min() >= 0


def test_bounce_map_on_the_circle_and_fresnel():
    t, p = np.array([0.3, 1.0]), np.array([0.5, -0.2])
    t1, p1 = Curve.circle().bounce(t, p)
    assert np.allclose(p1, p)
    assert np.allclose(t1, (t + np.pi - 2 * np.arcsin(p)) % (2 * np.pi))
    r = fresnel_reflectivity([0.0, 0.2, 0.31, 0.9], 3.3)
    assert np.isclose(r[0], (2.3 / 4.3) ** 2) and r[2] == r[3] == 1.0 and r[0] < r[1] < 1


def test_curve_geometry():
    lim = Curve.limacon(0.43)
    assert np.isclose(lim.area(), np.pi * (1 + 0.43**2 / 2))
    assert np.isclose(lim.arclength(2 * np.pi), lim.length())
    assert np.array_equal(lim.inside(np.array([0.0, 1.2, -0.6]), np.zeros(3)), [True, True, False])


def test_box_dimensions_of_a_binomial_cascade():
    p = 0.7
    v = np.array([1.0])
    for _ in range(8):
        v = np.kron(v, [p, 1 - p])
    q, d, _ = box_dimensions(np.outer(v, v), qs=(0, 1, 2))
    assert np.allclose(d, [2, -2 * (p * np.log2(p) + (1 - p) * np.log2(1 - p)), -2 * np.log2(p**2 + (1 - p) ** 2)])
