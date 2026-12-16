import numpy as np
import pytest
from scipy.optimize import brentq

from so_schroedinger.disks import (
    DiskScatterer,
    ThreeDisk,
    _rectangle,
    analytic_zeros,
    cycle_expansion,
    periodic_orbit,
    trace_rays,
)


def test_two_disk_orbit_and_classical_numbers():
    td = ThreeDisk(6.0)
    length, Lambda, _ = periodic_orbit(td, [0, 1])
    sigma = 6.0 - 1.0
    assert length == pytest.approx(8.0)
    assert abs(Lambda) == pytest.approx((sigma + np.sqrt(sigma**2 - 1)) ** 2)
    cycles = td.cycles(5)
    gamma = brentq(lambda s: cycle_expansion(cycles, lambda c: np.exp(s * c["length"]) / abs(c["Lambda"])).real, 0, 1)
    d_h = brentq(lambda b: cycle_expansion(cycles, lambda c: abs(c["Lambda"]) ** -b).real, 0.01, 1)
    assert gamma == pytest.approx(0.4103, abs=1e-4)  # Lu, Sridhar and Zworski (2003)
    assert d_h == pytest.approx(0.2895, abs=1e-4)


def test_symmetry_sectors_factor_the_full_determinant():
    td = ThreeDisk(6.0)
    full = analytic_zeros(lambda k: td.log_det(k), (3.0, 4.2), (-0.5, 0.0))
    parts = np.concatenate([td.resonances((3.0, 4.2), 0.5, s) for s in ("A1", "A2", "E", "E")])
    assert len(full) == len(parts)
    for z in parts:
        assert np.min(np.abs(full - z)) < 1e-4  # E pairs are double zeros of the full determinant


def test_semiclassical_zeta_is_close_to_exact_resonances():
    td = ThreeDisk(6.0)
    exact = td.resonances((21.0, 22.0), 0.3, "A1")
    cycles = td.cycles(5)

    def log_zeta(k):
        return np.log(
            cycle_expansion(cycles, lambda c: (-1) ** c["n"] * np.exp(1j * k * c["length"]) / np.sqrt(abs(c["Lambda"])))
        )

    semiclassical = analytic_zeros(log_zeta, (21.0, 22.0), (-0.3, 0.0))
    assert len(exact) == len(semiclassical) == 1
    assert abs(exact[0] - semiclassical[0]) < 0.02


def test_rays_bounce_on_the_two_disk_orbit_and_escape_otherwise():
    td = ThreeDisk(6.0)
    middle = td.centers[:2].mean(axis=0)
    toward = np.arctan2(*(td.centers[0] - middle)[::-1])
    bounces, last = trace_rays(td, [middle[0], 0.0], [middle[1], 0.0], [toward, 0.0], max_bounces=6)
    assert list(bounces) == [6, 1]  # the orbit, and a ray that hits disk 0 head on and leaves
    assert last[0] == pytest.approx(2.0 + 5 * 4.0)  # two to the first wall, then 4 = R - 2a per flight
    assert last[1] == pytest.approx(td.centers[0, 0] - 1.0)


def test_rational_poles_and_aaa_search_agree_with_contours():
    from so_schroedinger.disks import rational_poles

    x = np.linspace(-3, 3, 200)
    poles = np.array([0.3 - 0.2j, -1.1 - 0.05j, 2.0 - 0.4j])
    F = np.sum(1 / (x[:, None] - poles[None, :]), axis=1) + 0.5
    found = rational_poles(x, F)
    for p in poles:
        assert np.min(np.abs(found - p)) < 1e-8

    td = ThreeDisk(6.0)
    contour = td.resonances((20.0, 26.0), 0.5, "A1")
    aaa = td.resonances((20.0, 26.0), 0.5, "A1", method="aaa")
    assert len(contour) == len(aaa)
    assert np.max(np.abs(contour - aaa)) < 1e-6


def test_dielectric_disks():
    from scipy.special import h1vp, hankel1, jv, jvp

    td = ThreeDisk(6.0, index=1.0)
    assert np.max(np.abs(td.scattering_coefficients(3.0, np.arange(-4, 5)))) < 1e-14  # no contrast, no scattering
    n, m = 3.0, 8  # a whispering gallery mode of one disk, split by a distant second disk

    def single(k):
        return np.log(n * jvp(m, n * k) * hankel1(m, k) - jv(m, n * k) * h1vp(m, k))

    mode = analytic_zeros(single, (3.6, 3.7), (-0.01, 0.0), step=0.005)[0]
    pair = DiskScatterer([[0, 0], [30, 0]], 1.0, index=n)
    box = ((mode.real - 0.01, mode.real + 0.01), (-0.01, 0.0))
    _, log_det = _rectangle(pair.log_det, box, 0.001)
    assert round((log_det[-1] - log_det[0]).imag / (2 * np.pi)) == 4  # m = +-8 on each disk
    split = analytic_zeros(pair.log_det, *box, width=0.02, step=0.001)
    assert len(split) >= 2
    assert np.all(np.abs(split - mode) < 1e-4)
    # the normalized determinant changes little when the cutoff grows (it used to jump by ~13 per step)
    glass = ThreeDisk(6.0, index=1.5)
    L = glass.l_max(12.0)
    assert abs(glass.log_det(12.0 - 0.1j, "A1", L) - glass.log_det(12.0 - 0.1j, "A1", L + 5)) < 0.2


def test_resonance_state_vanishes_on_the_disks():
    three = ThreeDisk(6.0)
    stored = three.stored_resonances()
    k = stored[np.argmin(np.abs(stored - (22.72 - 0.13j)))]
    phi = np.linspace(0, 2 * np.pi, 50)
    cx, cy = three.centers[0]
    x, y = np.meshgrid(np.linspace(-4, 5, 60), np.linspace(-4, 4, 60))
    px = np.concatenate([cx + 1.0001 * np.cos(phi), x.ravel()])  # the surface of disk 0, then a grid
    py = np.concatenate([cy + 1.0001 * np.sin(phi), y.ravel()])
    psi = three.resonance_state(k, px, py)
    assert np.abs(psi[:50]).max() < 0.01  # Dirichlet condition, up to the 1e-4 offset (max |psi| is 1)
    assert np.all(psi[50:][np.hypot(x - cx, y - cy).ravel() < 1] == 0)
