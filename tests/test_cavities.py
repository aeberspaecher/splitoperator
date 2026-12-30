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


def test_parity_blocks_factor_the_determinant():
    # the even/odd change of basis does not depend on k, so det A = const * det A_even * det A_odd
    cav = DielectricCavity(Curve.limacon(0.43), 3.3, n_points=64)
    ratios = [
        cav.log_det(k) - cav.log_det(k, "even") - cav.log_det(k, "odd")
        for k in (4.1 - 0.02j, 5.3 - 0.07j, 6.2 - 0.001j)
    ]
    ratios = np.array(ratios)
    assert np.allclose(ratios.real, ratios[0].real, atol=1e-8)
    assert np.allclose(np.exp(1j * (ratios.imag - ratios[0].imag)), 1, atol=1e-8)


def test_aaa_finder_agrees_with_contour_count():
    cav = DielectricCavity(Curve.limacon(0.43), 3.3, points_per_wavelength=5)
    contour = cav.resonances((6.0, 6.4), 0.13, "odd", method="contour")
    aaa = cav.resonances((6.0, 6.4), 0.13, "odd", shift=(0.03, 0.10))
    assert len(aaa) == len(contour) > 3
    assert np.max(np.abs(np.sort_complex(aaa) - np.sort_complex(contour))) < 1e-7


def test_asymptotic_bessel_functions():
    z = np.linspace(12, 300, 2000) * (1 - 0.004j)
    h0, h1, j0, j1 = cavities._bessel01(z)
    for ours, exact in ((h0, hankel1(0, z)), (h1, hankel1(1, z)), (j0, jv(0, z)), (j1, jv(1, z))):
        assert np.max(np.abs(ours - exact) / np.abs(hankel1(0, z))) < 1e-10


def test_disk_mode_field_and_far_field():
    # the m = 8 even mode is J_8(nkr) cos(8 theta) inside, J_8(nk)/H_8(k) H_8(kr) cos(8 theta) outside
    n, m = 1.5, 8
    cav = DielectricCavity(Curve.circle(), n, points_per_wavelength=8)
    k = cav.resonances((6.9, 7.0), 0.3, "even", method="contour", step=0.01)[0]
    r = np.array([0.5, 0.8, 1.3, 1.8])
    th = 0.1
    psi = cav.field(k, r * np.cos(th), r * np.sin(th), "even")
    inside = jv(m, n * k * r[:2])
    outside = jv(m, n * k) / hankel1(m, k) * hankel1(m, k * r[2:])
    exact = np.concatenate([inside, outside]) * np.cos(m * th)
    ratio = psi / exact
    assert np.allclose(ratio, ratio[0], rtol=1e-6)
    ff = cav.far_field(k, np.linspace(-np.pi, np.pi, 721), "even")
    theta = np.linspace(-np.pi, np.pi, 721)
    assert np.allclose(ff, np.cos(m * theta) ** 2, atol=1e-6)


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


def test_fresnel_rays_conserve_intensity_and_follow_snell():
    curve = Curve.limacon(0.43)
    rng = np.random.default_rng(0)
    phi = rng.uniform(-np.pi, np.pi, 300)
    x, y = 0.3 * np.cos(phi) + 0.3, 0.3 * np.sin(phi)
    theta = rng.uniform(-np.pi, np.pi, 300)
    times = np.linspace(0.0, 30.0, 61)
    rays = cavities.fresnel_rays(curve, 2.0, x, y, theta, times, min_weight=1e-12)
    assert rays.inside[0] == pytest.approx(1.0)
    # what left plus what is inside is what started
    for i in (10, 40, 60):
        left = rays.emission[4][rays.emission[0] <= times[i]].sum()
        assert left + rays.inside[i] == pytest.approx(1.0, abs=1e-9)
    # rays inside stay inside, and refracted rays obey Snell's law
    keep = rays.weight[30] > 0
    assert np.all(curve.inside(rays.x[30][keep], rays.y[30][keep]))
    assert np.all(np.abs(rays.p[30][keep & ~np.isnan(rays.p[30])]) <= 1)
    _, hist = rays.far_field()
    assert hist.sum() == pytest.approx(rays.emission[4].sum())
    # refracted rays move on straight lines at the outside speed
    t_end = times[-1]
    x1, y1, _ = rays.emitted(t_end + 1.0, max_age=t_end + 2.0)
    x0, y0, _ = rays.emitted(t_end, max_age=t_end + 1.0)
    old = rays.emission[0][rays.emission[0] <= t_end + 1.0] <= t_end
    assert np.allclose(np.hypot(x1[old] - x0, y1[old] - y0), 1.0)


def test_fresnel_rays_on_the_circle():
    # a whispering ray with p > 1/n never leaves; a ray through the center leaves (1 - R) at the first hit
    rays = cavities.fresnel_rays(Curve.circle(), 3.0, [0.0], [0.8], [np.pi], np.linspace(0, 5, 11))
    assert np.allclose(rays.inside, 1.0) and rays.emission.shape[1] == 0
    assert np.allclose(np.hypot(rays.x, rays.y).min(), 0.8, atol=0.01)
    rays = cavities.fresnel_rays(Curve.circle(), 3.0, [0.0], [0.0], [0.0], [0.0, 0.5], speeds=(1.0, 1.0))
    R = ((3.0 - 1.0) / (3.0 + 1.0)) ** 2
    t_e, xe, ye, th, w = rays.emission[:, :1]
    assert t_e[0] == pytest.approx(1.0) and xe[0] == pytest.approx(1.0) and th[0] == pytest.approx(0.0, abs=1e-9)
    assert w[0] == pytest.approx(1 - R)
