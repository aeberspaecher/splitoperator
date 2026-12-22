import numpy as np
import pytest

import so_schroedinger as so
from so_schroedinger.billiards import Boundary, trace_rays

Shape = so.Shape


def test_diagonalize_harmonic_oscillator_degeneracies():
    trap = so.FunctionPotential(lambda r: (r[0] ** 2 + r[1] ** 2) / 2)
    grid = so.Grid2d(((-8, 8), (-8, 8)), (64, 64), trap, so.Gaussian2d(0, 0, 1))
    energies, states = so.diagonalize(grid, 10)
    expected = [1, 2, 2, 3, 3, 3, 4, 4, 4, 4]
    assert np.allclose(energies, expected, atol=1e-8)
    overlaps = np.einsum("ixy,jxy->ij", states, states) * grid.dV
    assert np.allclose(overlaps, np.eye(10), atol=1e-8)
    assert np.allclose(so.diagonalize(grid, 4, return_states=False), expected[:4], atol=1e-8)


def test_diagonalize_1d_oscillator():
    grid = so.Grid1d((-10, 10), 256, so.FunctionPotential(lambda x: x**2 / 2), so.Gaussian1d(0.5, 1.0, 0.0))
    energies, states = so.diagonalize(grid, 3)
    assert np.allclose(energies, [0.5, 1.5, 2.5], atol=1e-8)
    assert np.sum(states[0] ** 2) * grid.dV == pytest.approx(1.0)


def test_circle_rays_conserve_angular_momentum():
    circle = Shape.circle(1.0)
    boundary = Boundary(circle)
    assert boundary.length == pytest.approx(2 * np.pi, rel=1e-4)
    points, directions = trace_rays(circle, (0.3, 0.0), 1.0, n_bounces=30)
    assert np.allclose(np.hypot(*points.T), 1.0, atol=1e-6)
    s, p = boundary.birkhoff(points, directions)
    # a chord at distance 0.3 sin(1) from the center: |p| = 0.3 sin(1)
    assert np.allclose(np.abs(p), 0.3 * np.sin(1.0), atol=1e-5)
    assert np.all((s >= 0) & (s < boundary.length))
    # bounce points advance by the same arc length each time
    steps = np.diff(np.unwrap(s / boundary.length * 2 * np.pi))
    assert np.allclose(steps, steps[0], atol=1e-3)


def test_square_rays_reflect_specularly():
    square = Shape.rectangle(0, 1, 0, 1)
    points, directions = trace_rays(square, (0.5, 0.5), np.pi / 2, n_bounces=4)
    assert np.allclose(points[:2], [(0.5, 1.0), (0.5, 0.0)], atol=1e-8)
    assert np.allclose(directions[:2], [(0, -1), (0, 1)], atol=1e-6)
    with pytest.raises(ValueError):
        trace_rays(square, (2.0, 0.5), 0.0, n_bounces=1)


def test_boundary_husimi_of_whispering_gallery_mode():
    # the disk mode J_m(k r) exp(i m phi) circulates counterclockwise with p = m / (k R)
    from scipy.special import jn_zeros, jv

    R, m = 2.0, 12
    k = jn_zeros(m, 1)[0] / R
    grid = so.Grid2d(((-2.2, 2.2), (-2.2, 2.2)), (128, 128), so.ConstantPotential(0.0), so.Gaussian2d(0, 0, 0.3))
    X, Y = np.meshgrid(grid.x_vals, grid.y_vals, indexing="ij")
    psi = jv(m, k * np.hypot(X, Y)) * np.exp(1j * m * np.arctan2(Y, X))
    boundary = Boundary(Shape.circle(R))
    s, p, H = boundary.husimi(grid, psi, k, n_s=60, n_p=201)
    assert H.max() == pytest.approx(1.0)
    profile = H.mean(axis=0)
    assert p[np.argmax(profile)] == pytest.approx(m / (k * R), abs=0.03)
    # uniform along the boundary
    assert np.ptp(H[:, np.argmax(profile)]) < 0.05


@pytest.mark.parametrize("rho", [lambda p: 1 + 0.9 * np.cos(p), lambda p: 1 + 0.3 * np.cos(5 * p)])
def test_rays_stay_inside_shapes_with_an_approximate_distance(rho):
    shape = Shape.polar(rho)
    for angle in (0.3, 1.7, 4.0):
        points, directions = trace_rays(shape, (0.25, 0.05), angle, n_bounces=100)
        assert np.all(np.abs(shape.signed_distance(points.T)) < 1e-8)
        # and so do the chords between the bounces
        for a, b in zip(points[:-1], points[1:], strict=True):
            chord = a + np.linspace(0.01, 0.99, 50)[:, None] * (b - a)
            assert np.all(shape.signed_distance(chord.T) < 1e-8)
        assert np.allclose(np.hypot(*directions.T), 1.0)
