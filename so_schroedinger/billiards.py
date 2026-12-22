r"""Classical rays and boundary phase space of billiards.

The classical motion in a billiard is a straight flight with specular
reflections. It is often shown in the *Poincaré–Birkhoff section*: at each
bounce, the arc length $s$ of the bounce point along the boundary and the
tangential component $p = \sin\chi$ of the outgoing unit velocity, where
$\chi$ is the angle to the normal. Regular orbits trace curves in the
$(s, p)$ plane, chaotic ones fill areas.

The quantum counterpart is the *boundary Husimi function*: the wave along
a curve just inside the boundary, projected onto coherent states
localized at $s$ with tangential momentum $kp$ (Crespi, Perez and Chang,
Phys. Rev. E 47, 986 (1993); Bäcker, Fürstberger and Schubert, Phys. Rev. E
70, 036204 (2004)). On a hard wall $\psi$ vanishes and its normal derivative
carries the information; a curve a small distance $\delta$ inside sees
$\psi \approx \delta\,\partial_n\psi$.

>>> boundary = Boundary(shape)
>>> s, p = boundary.birkhoff(*trace_rays(shape, (0.1, 0.2), 0.7, n_bounces=500))
>>> S, P, H = boundary.husimi(grid, psi, k=np.sqrt(2 * E))
"""

import numpy as np

__all__ = ["trace_rays", "Boundary"]


def _normal(shape, x, y, h=1e-6):
    """Outward unit normal from the gradient of the signed distance."""
    d = shape.signed_distance
    gx = (d((x + h, y)) - d((x - h, y))) / (2 * h)
    gy = (d((x, y + h)) - d((x, y - h))) / (2 * h)
    norm = np.hypot(gx, gy)
    return gx / norm, gy / norm


def _step_inside(shape, x, y, vx, vy, step, n=8):
    """The step along the ray, cut back to the first wall if it leaves the
    shape at one of n points along it."""

    t = step * np.arange(1, n + 1) / n
    outside = np.flatnonzero(shape.signed_distance((x + t * vx, y + t * vy)) >= 0)
    if outside.size == 0:
        return step
    hi = t[outside[0]]
    lo = hi - step / n
    while hi - lo > 1e-15 * max(1.0, abs(x), abs(y)):
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            break
        if shape.signed_distance((np.array(x + mid * vx), np.array(y + mid * vy))) < 0:
            lo = mid
        else:
            hi = mid
    return lo


def trace_rays(shape, start, angle, n_bounces, tol=1e-10, safety=0.9, max_steps=100_000):
    r"""Follow a classical ray in a billiard with specular reflections.

    The ray is advanced by sphere tracing: each step is ``safety`` times the
    signed distance to the boundary. For shapes with an approximate distance
    (e.g. :meth:`~so_schroedinger.shapes.Shape.polar`), which can be larger
    than the true one, points along the step are checked, and a step that
    leaves the shape is cut back to the wall by bisection.

    Parameters
    ----------
    shape : Shape
        The billiard.
    start : tuple of float
        Starting point inside the billiard.
    angle : float
        Direction of the initial velocity (radians from the x axis).
    n_bounces : int
        Number of reflections.
    tol : float, optional
        Distance to the wall at which a bounce happens.

    Returns
    -------
    points : array, shape (n_bounces, 2)
        Bounce points.
    directions : array, shape (n_bounces, 2)
        Unit velocities just after each bounce.
    """

    x, y = map(float, start)
    if shape.signed_distance((np.array(x), np.array(y))) >= 0:
        raise ValueError("the start point must lie inside the shape")
    vx, vy = np.cos(angle), np.sin(angle)
    points, directions = [], []
    for _ in range(int(n_bounces)):
        for _step in range(max_steps):
            d = float(shape.signed_distance((np.array(x), np.array(y))))
            if -d < tol:
                break
            step = _step_inside(shape, x, y, vx, vy, safety * (-d))
            x, y = x + step * vx, y + step * vy
        else:
            raise RuntimeError("ray did not reach a wall; is the shape closed?")
        # step back onto the boundary from just inside and reflect
        nx, ny = _normal(shape, np.array(x), np.array(y))
        nx, ny = float(nx), float(ny)
        dot = vx * nx + vy * ny
        if dot > 0:  # moving outwards: reflect
            vx, vy = vx - 2 * dot * nx, vy - 2 * dot * ny
        points.append((x, y))
        directions.append((vx, vy))
        # move off the wall so the next search starts inside
        x, y = x + 10 * tol * vx - 10 * tol * nx, y + 10 * tol * vy - 10 * tol * ny
    return np.array(points), np.array(directions)


class Boundary:
    """The boundary of a :class:`~so_schroedinger.shapes.Shape` as a closed
    curve, parametrized by arc length, counterclockwise.

    Parameters
    ----------
    shape : Shape
        The billiard; its boundary must be a single closed curve.
    extent : tuple, optional
        (x_min, x_max, y_min, y_max) of the region searched for the
        boundary; found automatically from a coarse search if omitted.
    resolution : float, optional
        Spacing of the sampling grid used to find the boundary.
    """

    def __init__(self, shape, extent=None, resolution=0.005):
        import contourpy

        self.shape = shape
        if extent is None:
            extent = self._find_extent(shape)
        x_min, x_max, y_min, y_max = extent
        xs = np.arange(x_min, x_max + resolution, resolution)
        ys = np.arange(y_min, y_max + resolution, resolution)
        X, Y = np.meshgrid(xs, ys)
        d = shape.signed_distance((X, Y))
        lines = contourpy.contour_generator(X, Y, d).lines(0.0)
        if not lines:
            raise ValueError("no boundary found in the given extent")
        line = max(lines, key=len)
        if np.hypot(*(line[0] - line[-1])) > 2 * resolution:
            raise ValueError("the boundary is not closed in the given extent")
        line = line[:-1] if np.allclose(line[0], line[-1]) else line
        # counterclockwise
        area = 0.5 * np.sum(line[:, 0] * np.roll(line[:, 1], -1) - np.roll(line[:, 0], -1) * line[:, 1])
        if area < 0:
            line = line[::-1]
        self.points = line
        seg = np.hypot(*np.diff(np.vstack([line, line[:1]]), axis=0).T)
        self.s = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
        self.length = float(np.sum(seg))
        nx, ny = _normal(shape, line[:, 0], line[:, 1])
        self.normals = np.column_stack([nx, ny])
        self.tangents = np.column_stack([-ny, nx])  # counterclockwise

    @staticmethod
    def _find_extent(shape, size=20.0, n=801):
        xs = np.linspace(-size, size, n)
        X, Y = np.meshgrid(xs, xs)
        inside = shape.signed_distance((X, Y)) < 0
        if not inside.any():
            raise ValueError("shape not found within |x|, |y| < 20; give an extent")
        pad = 3 * (xs[1] - xs[0])
        return X[inside].min() - pad, X[inside].max() + pad, Y[inside].min() - pad, Y[inside].max() + pad

    def point(self, s):
        """Points on the boundary at arc length ``s`` (interpolated)."""
        s = np.mod(s, self.length)
        closed_s = np.append(self.s, self.length)
        closed = np.vstack([self.points, self.points[:1]])
        return np.interp(s, closed_s, closed[:, 0]), np.interp(s, closed_s, closed[:, 1])

    def birkhoff(self, points, directions):
        r"""Birkhoff coordinates $(s, p = \sin\chi)$ of bounces, e.g. from
        :func:`trace_rays`: arc length of the nearest boundary point and
        tangential component of the outgoing direction."""

        points, directions = np.atleast_2d(points), np.atleast_2d(directions)
        # arc length: project onto the nearest segment of the polyline
        a = self.points
        b = np.roll(a, -1, axis=0)
        seg = b - a
        seg_len2 = np.sum(seg**2, axis=1)
        w = points[:, None, :] - a[None, :, :]
        t = np.clip(np.sum(w * seg[None], axis=2) / seg_len2[None], 0.0, 1.0)
        dist2 = np.sum((w - t[..., None] * seg[None]) ** 2, axis=2)
        i = np.argmin(dist2, axis=1)
        s = (self.s[i] + t[np.arange(len(i)), i] * np.sqrt(seg_len2[i])) % self.length
        # tangential component, with the exact normal of the shape
        nx, ny = _normal(self.shape, points[:, 0], points[:, 1])
        p = directions[:, 0] * (-ny) + directions[:, 1] * nx
        return s, p

    def husimi(self, grid, psi, k, depth=None, n_s=400, n_p=200, sigma=None):
        r"""Boundary Husimi function of a 2d wavefunction.

        $\psi$ is sampled along the curve at the distance ``depth`` inside the
        boundary and projected onto periodic coherent states
        $c_{s,p}(s') \propto \sum_m e^{-(s' - s + mL)^2/(2\sigma^2) + ikp(s' - s + mL)}$:

        $$H(s, p) = \Big|\oint c_{s,p}^*(s')\,\psi(s')\,\mathrm{d}s'\Big|^2,$$

        normalized to a maximum of 1.

        Parameters
        ----------
        grid : Grid2d
        psi : array
            Wavefunction on the grid, e.g. an eigenstate.
        k : float
            Wave number $\sqrt{2E}$ that turns $p = \sin\chi$ into a momentum.
        depth : float, optional
            Distance of the sampling curve from the boundary; defaults to a
            tenth of the wavelength $2\pi/k$ or three grid spacings, whichever
            is larger (it must lie beyond the smoothed wall).
        n_s, n_p : int, optional
            Resolution in $s$ and $p \in [-1, 1]$.
        sigma : float, optional
            Width of the coherent states along the boundary; defaults to
            $\sqrt{L/(2k)}$, which gives the same resolution in $s/L$ and $p/2$.

        Returns
        -------
        s, p, H : arrays
            ``H[i, j]`` at ``s[i]``, ``p[j]``.
        """

        from scipy.interpolate import RegularGridInterpolator

        if depth is None:
            depth = max(0.1 * 2 * np.pi / k, 3 * max(grid.dx, grid.dy))
        L = self.length
        n_samples = max(int(np.ceil(L * k / np.pi * 4)), 4 * n_s)
        s_samples = np.linspace(0.0, L, n_samples, endpoint=False)
        bx, by = self.point(s_samples)
        nx, ny = _normal(self.shape, bx, by)
        px, py = bx - depth * nx, by - depth * ny
        interp_re = RegularGridInterpolator((grid.x_vals, grid.y_vals), np.real(psi), method="cubic")
        interp_im = RegularGridInterpolator((grid.x_vals, grid.y_vals), np.imag(psi), method="cubic")
        pts = np.column_stack([px, py])
        values = interp_re(pts) + 1j * interp_im(pts)
        ds = L / n_samples

        sigma = np.sqrt(L / (2 * k)) if sigma is None else sigma
        s = np.linspace(0.0, L, n_s, endpoint=False)
        p = np.linspace(-1.0, 1.0, n_p)
        H = np.zeros((n_s, n_p))
        for i, s0 in enumerate(s):
            delta = (s_samples - s0 + L / 2) % L - L / 2  # nearest periodic image
            envelope = np.exp(-(delta**2) / (2 * sigma**2)) * values * ds
            H[i] = np.abs(np.exp(-1j * k * np.outer(p, delta)) @ envelope) ** 2
        return s, p, H / H.max()
