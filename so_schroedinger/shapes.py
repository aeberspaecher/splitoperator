r"""Billiards and cavities of any shape.

A :class:`Shape` is a region of the plane given by its signed distance
function $d(x, y)$: negative inside, positive outside, zero on the boundary.
Shapes are made from primitives (circles, polygons, rectangles, polar curves,
boolean masks or images) and combined with ``|`` (union), ``&``
(intersection) and ``-`` (difference). :class:`ShapePotential2d` turns a
shape into a potential with smooth walls,

$$V = V_\mathrm{in} + \frac{V_\mathrm{out} - V_\mathrm{in}}{2}\,\big(1 + \tanh(d/w)\big),$$

a billiard for large $V_\mathrm{out}$ or a dielectric cavity for a well.

>>> sinai = Shape.rectangle(-2, 2, -1.5, 1.5) - Shape.circle(0.6)
>>> mushroom = (Shape.circle(2.0) & Shape.half_plane(0, 1)) | Shape.rectangle(-0.6, 0.6, -2.5, 0.5)
>>> pot = ShapePotential2d(sinai, V_out=400.0, w=0.04)

The combinations use $\min$ and $\max$ of distances, which keep the sign and
the zero set exact; away from the boundary they only bound the true
distance, which is all the smooth wall needs. One consequence: two shapes
that only touch along an edge leave a seam with $d = 0$ in their union, and
the smooth wall puts a barrier of height $V_\mathrm{out}/2$ there. Let the
parts of a union overlap instead, as the stem of the mushroom above
overlaps the cap.
"""

import numpy as np

from .potentials import Potential2d

__all__ = ["Shape", "ShapePotential2d"]


class Shape:
    """A region of the plane given by a signed distance function."""

    def __init__(self, sdf):
        """Create a shape from ``sdf(x, y)``, which must accept arrays and be
        negative inside and positive outside."""

        self._sdf = sdf

    def signed_distance(self, r):
        """Signed distance at the points ``r = (x, y)`` (negative inside)."""
        x, y = r
        return self._sdf(np.asarray(x, dtype=float), np.asarray(y, dtype=float))

    def contains(self, r):
        """Boolean mask of the points ``r = (x, y)`` inside the shape."""
        return self.signed_distance(r) < 0

    # set operations
    def __or__(self, other):
        return Shape(lambda x, y: np.minimum(self._sdf(x, y), other._sdf(x, y)))

    def __and__(self, other):
        return Shape(lambda x, y: np.maximum(self._sdf(x, y), other._sdf(x, y)))

    def __sub__(self, other):
        return Shape(lambda x, y: np.maximum(self._sdf(x, y), -other._sdf(x, y)))

    def __invert__(self):
        return Shape(lambda x, y: -self._sdf(x, y))

    def shifted(self, dx, dy):
        """The shape moved by (dx, dy)."""
        return Shape(lambda x, y: self._sdf(x - dx, y - dy))

    def rotated(self, angle, center=(0.0, 0.0)):
        """The shape rotated counterclockwise by ``angle`` around ``center``."""
        c, s = np.cos(angle), np.sin(angle)
        x0, y0 = center
        return Shape(lambda x, y: self._sdf(x0 + c * (x - x0) + s * (y - y0), y0 - s * (x - x0) + c * (y - y0)))

    def scaled(self, factor):
        """The shape scaled by ``factor`` around the origin."""
        return Shape(lambda x, y: factor * self._sdf(x / factor, y / factor))

    # primitives
    @classmethod
    def circle(cls, R, center=(0.0, 0.0)):
        """Disk of radius ``R``."""
        x0, y0 = center
        return cls(lambda x, y: np.hypot(x - x0, y - y0) - R)

    @classmethod
    def ellipse(cls, a, b, center=(0.0, 0.0)):
        """Ellipse with half axes ``a`` (x) and ``b`` (y); the distance is
        approximate away from the boundary."""
        x0, y0 = center
        return cls(lambda x, y: (np.hypot((x - x0) / a, (y - y0) / b) - 1.0) * min(a, b))

    @classmethod
    def rectangle(cls, x_min, x_max, y_min, y_max):
        """Axis parallel rectangle."""
        cx, cy = (x_min + x_max) / 2, (y_min + y_max) / 2
        hx, hy = (x_max - x_min) / 2, (y_max - y_min) / 2

        def sdf(x, y):
            qx, qy = np.abs(x - cx) - hx, np.abs(y - cy) - hy
            return np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0)

        return cls(sdf)

    @classmethod
    def half_plane(cls, nx, ny, offset=0.0):
        r"""The half plane $n\cdot r > \text{offset}$ with normal $(n_x, n_y)$."""
        norm = np.hypot(nx, ny)
        nx, ny = nx / norm, ny / norm
        return cls(lambda x, y: offset - (nx * x + ny * y))

    @classmethod
    def polygon(cls, vertices):
        """Polygon with the given vertices (in order, either orientation; the
        polygon may be non-convex but must not intersect itself). The distance
        is exact."""

        v = np.asarray(vertices, dtype=float)
        if v.ndim != 2 or v.shape[1] != 2 or len(v) < 3:
            raise ValueError("vertices must be an (n, 2) array with n >= 3")
        edges = [(v[i], v[(i + 1) % len(v)]) for i in range(len(v))]

        def sdf(x, y):
            d2 = np.full(np.shape(x), np.inf)
            inside = np.zeros(np.shape(x), dtype=bool)
            for (ax, ay), (bx, by) in edges:
                ex, ey = bx - ax, by - ay
                wx, wy = x - ax, y - ay
                t = np.clip((wx * ex + wy * ey) / (ex**2 + ey**2), 0.0, 1.0)
                d2 = np.minimum(d2, (wx - t * ex) ** 2 + (wy - t * ey) ** 2)
                # even-odd rule: does a ray to +x cross this edge?
                crosses = (ay > y) != (by > y)
                with np.errstate(divide="ignore", invalid="ignore"):
                    x_cross = ax + (y - ay) * ex / ey
                inside ^= crosses & (x < x_cross)
            return np.where(inside, -1.0, 1.0) * np.sqrt(d2)

        return cls(sdf)

    @classmethod
    def regular_polygon(cls, n, R, angle=0.0, center=(0.0, 0.0)):
        """Regular polygon with ``n`` corners on a circle of radius ``R``."""
        phi = angle + 2 * np.pi * np.arange(n) / n
        return cls.polygon(np.column_stack([center[0] + R * np.cos(phi), center[1] + R * np.sin(phi)]))

    @classmethod
    def polar(cls, rho, center=(0.0, 0.0), drho=None):
        r"""Star-shaped region $r < \rho(\varphi)$ around ``center``, e.g. the
        cardioid ``lambda phi: R * (1 + np.cos(phi))``.

        The distance is approximated by $(r - \rho)/\sqrt{1 + (\rho'/r)^2}$,
        exact on the boundary to first order; ``drho`` is $\rho'(\varphi)$,
        taken numerically if not given."""

        x0, y0 = center
        if drho is None:
            h = 1e-6
            drho = lambda phi: (rho(phi + h) - rho(phi - h)) / (2 * h)

        def sdf(x, y):
            dist, phi = np.hypot(x - x0, y - y0), np.arctan2(y - y0, x - x0)
            return (dist - rho(phi)) / np.sqrt(1 + (drho(phi) / np.maximum(dist, 1e-12)) ** 2)

        return cls(sdf)

    @classmethod
    def from_mask(cls, mask, extent):
        """Shape from a boolean array that is True inside, e.g. drawn by hand
        or read from an image (see :meth:`from_image`).

        Parameters
        ----------
        mask : 2d array of bool
            ``mask[i, j]`` is the pixel at ``x_i``, ``y_j`` (first index x,
            as on the grids).
        extent : tuple
            (x_min, x_max, y_min, y_max) covered by the mask.
        """

        from scipy.interpolate import RegularGridInterpolator
        from scipy.ndimage import distance_transform_edt

        mask = np.asarray(mask, dtype=bool)
        x_min, x_max, y_min, y_max = extent
        nx, ny = mask.shape
        px, py = (x_max - x_min) / nx, (y_max - y_min) / ny
        # pad with a frame of outside pixels, so a shape touching the edge of
        # the mask is closed there
        mask = np.pad(mask, 1)
        nx, ny = nx + 2, ny + 2
        x_min, x_max, y_min, y_max = x_min - px, x_max + px, y_min - py, y_max + py
        outside = distance_transform_edt(~mask, sampling=(px, py))
        inside = distance_transform_edt(mask, sampling=(px, py))
        sdf_pixels = np.where(mask, -inside, outside) + np.where(mask, 0.5, -0.5) * min(px, py)
        xs = x_min + (np.arange(nx) + 0.5) * px
        ys = y_min + (np.arange(ny) + 0.5) * py
        interp = RegularGridInterpolator((xs, ys), sdf_pixels, bounds_error=False, fill_value=None)

        def sdf(x, y):
            pts = np.stack([np.clip(x, xs[0], xs[-1]), np.clip(y, ys[0], ys[-1])], axis=-1)
            # outside the mask's extent, add the distance to it
            extra = np.hypot(
                np.maximum(np.abs(x - (x_min + x_max) / 2) - (x_max - x_min) / 2, 0.0),
                np.maximum(np.abs(y - (y_min + y_max) / 2) - (y_max - y_min) / 2, 0.0),
            )
            return interp(pts) + extra

        return cls(sdf)

    @classmethod
    def from_image(cls, image, extent, threshold=0.5, dark_inside=True):
        """Shape from an image file or array: dark pixels are inside (or
        bright ones, with ``dark_inside=False``).

        Parameters
        ----------
        image : str, path or array
            Image file (read with ``matplotlib.pyplot.imread``) or an array
            of gray values or RGB(A) colors, in the usual image orientation
            (first row at the top).
        extent : tuple
            (x_min, x_max, y_min, y_max) covered by the image.
        threshold : float, optional
            Gray value between 0 (black) and 1 (white) that separates the
            two.
        """

        if isinstance(image, np.ndarray):
            img = image.astype(float)
        else:
            import matplotlib.pyplot as plt

            img = plt.imread(image).astype(float)
        if img.ndim == 3:
            img = img[..., :3].mean(axis=2)
        if img.max() > 1.0:
            img = img / 255.0
        mask = img < threshold if dark_inside else img >= threshold
        return cls.from_mask(mask[::-1].T, extent)  # rows from the top -> x first, y upwards


class ShapePotential2d(Potential2d):
    r"""Potential $V_\mathrm{in}$ inside a :class:`Shape` and
    $V_\mathrm{out}$ outside, with walls smoothed over a width $w$."""

    is_time_dependent = False

    def __init__(self, shape, V_out, w=0.05, V_in=0.0):
        """Create a billiard or cavity potential.

        Parameters
        ----------
        shape : Shape
            The region.
        V_out : float
            Potential outside, e.g. a high wall.
        w : float, optional
            Width of the smoothed walls; a few grid spacings.
        V_in : float, optional
            Potential inside.
        """

        self.shape = shape
        self._V_out, self._w, self._V_in = float(V_out), float(w), float(V_in)

    def signed_distance(self, r):
        """Signed distance to the boundary (negative inside)."""
        return self.shape.signed_distance(r)

    def V(self, r, t):
        step = 0.5 * (1 + np.tanh(self.shape.signed_distance(r) / self._w))
        return self._V_in + (self._V_out - self._V_in) * step + 0.0j
