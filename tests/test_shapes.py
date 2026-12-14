import numpy as np
import pytest

import so_schroedinger as so

Shape = so.Shape
x = np.linspace(-3, 3, 241)
X, Y = np.meshgrid(x, x, indexing="ij")
R = (X, Y)


def test_polygon_matches_rectangle_and_orientation():
    square = Shape.polygon([(-1, -1), (1, -1), (1, 1), (-1, 1)])
    reversed_square = Shape.polygon([(-1, 1), (1, 1), (1, -1), (-1, -1)])
    rect = Shape.rectangle(-1, 1, -1, 1)
    assert np.allclose(square.signed_distance(R), rect.signed_distance(R))
    assert np.allclose(reversed_square.signed_distance(R), rect.signed_distance(R))
    assert rect.signed_distance((np.array([0.0]), np.array([0.0])))[0] == pytest.approx(-1.0)
    assert rect.signed_distance((np.array([2.0]), np.array([2.0])))[0] == pytest.approx(np.sqrt(2))
    with pytest.raises(ValueError):
        Shape.polygon([(0, 0), (1, 1)])


def test_nonconvex_polygon_inside():
    ell = Shape.polygon([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)])
    pts = (np.array([0.5, 1.5, 1.5, 0.5]), np.array([0.5, 0.5, 1.5, 1.5]))
    assert list(ell.contains(pts)) == [True, True, False, True]


def test_set_operations():
    a, b = Shape.circle(1.0), Shape.circle(1.0, center=(1.0, 0.0))
    da, db = a.signed_distance(R), b.signed_distance(R)
    assert np.array_equal((a | b).contains(R), (da < 0) | (db < 0))
    assert np.array_equal((a & b).contains(R), (da < 0) & (db < 0))
    assert np.array_equal((a - b).contains(R), (da < 0) & (db > 0))
    assert np.array_equal((~a).contains(R), da > 0)


def test_transformations():
    rect = Shape.rectangle(0, 2, 0, 1)
    moved = rect.shifted(1.0, -1.0)
    assert np.allclose(moved.signed_distance(R), rect.signed_distance((X - 1.0, Y + 1.0)))
    turned = rect.rotated(np.pi / 2)
    assert turned.contains((np.array([-0.5]), np.array([1.0])))[0]
    assert np.allclose(Shape.circle(1.0).scaled(2.0).signed_distance(R), Shape.circle(2.0).signed_distance(R))


def test_polar_cardioid_and_ellipse_boundaries():
    card = Shape.polar(lambda phi: 1.0 + np.cos(phi))
    phi = np.linspace(-3, 3, 50)
    rho = 1 + np.cos(phi)
    assert np.allclose(card.signed_distance((rho * np.cos(phi), rho * np.sin(phi))), 0.0, atol=1e-12)
    ell = Shape.ellipse(2.0, 1.0)
    assert np.allclose(ell.signed_distance((2 * np.cos(phi), np.sin(phi))), 0.0, atol=1e-12)


def test_mask_and_image():
    circle = Shape.circle(1.5)
    xs = np.linspace(-3, 3, 241)
    pixel = xs[1] - xs[0]
    extent = (xs[0] - pixel / 2, xs[-1] + pixel / 2) * 2
    from_mask = Shape.from_mask(circle.contains(R), extent)
    near = np.abs(circle.signed_distance(R)) < 0.5
    assert np.max(np.abs(from_mask.signed_distance(R) - circle.signed_distance(R))[near]) < pixel
    # an image is upside down and transposed with respect to the grids
    img = np.where(circle.contains(R) & (Y > 0), 0.0, 1.0)[:, ::-1].T  # dark upper half disk
    half = Shape.from_image(img, extent)
    assert half.contains((np.array([0.0, 0.0]), np.array([1.0, -1.0]))).tolist() == [True, False]
    # a shape touching the edge of the mask is closed there
    full = Shape.from_mask(np.ones((10, 10), dtype=bool), (0, 1, 0, 1))
    assert full.signed_distance((np.array([1.2]), np.array([0.5])))[0] > 0


def test_shape_potential_and_billiard_energy():
    pot = so.ShapePotential2d(Shape.rectangle(-1, 1, -1, 1), V_out=100.0, w=0.01, V_in=-1.0)
    V = pot.V(R, 0).real
    assert V[120, 120] == pytest.approx(-1.0)
    assert V[0, 0] == pytest.approx(100.0)
    # a deep square box: lowest level close to pi^2/4 for side 2 (smooth walls shift it by about 1%)
    grid = so.Grid2d(
        ((-1.5, 1.5), (-1.5, 1.5)),
        96,
        so.ShapePotential2d(Shape.rectangle(-1, 1, -1, 1), 4000.0, 0.02),
        so.Gaussian2d(0.0, 0.0, 0.5),
    )
    E0 = so.ground_state(grid, dt=0.0005)
    assert E0 == pytest.approx(np.pi**2 / 4, rel=0.03)
