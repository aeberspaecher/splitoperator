r"""Bohmian (de Broglie-Bohm) trajectories and the hydrodynamic picture of $\psi$.

Writing $\psi = R\,e^{iS}$ (with $\hbar = m = 1$) turns the Schroedinger
equation into a continuity equation for $\rho = R^2$ and a Hamilton-Jacobi
equation with an extra term, the quantum potential $Q$:

$$\partial_t\rho + \nabla\cdot(\rho\mathbf v) = 0, \qquad
-\partial_t S = \tfrac12|\nabla S|^2 + V + Q, \qquad
Q = -\frac{\nabla^2 R}{2R}.$$

The velocity field $\mathbf v = \nabla S = \operatorname{Im}(\nabla\psi/\psi)
= \mathbf j/\rho$ moves the probability like a fluid, and points that follow
it are the Bohmian trajectories. Points that start distributed as
$|\psi|^2$ stay distributed as $|\psi|^2$ (equivariance), so the trajectories
reproduce every position measurement of quantum mechanics. Along a
trajectory, $\ddot{\mathbf r} = -\nabla(V + Q)$: the quantum force
$-\nabla Q$ acts on top of the classical one.

With a rotation or a magnetic field on a 2d grid, the velocity is the
mechanical one, $\mathbf v = \operatorname{Im}(\nabla\psi/\psi) - w(-y, x)$
with $w = \Omega + B/2$ (``grid.lz_coefficient``), the vector potential of
the symmetric gauge.

On the grids of ``so.multicomponent`` (a spin or internal states), the
velocity is the current summed over the components divided by the total
density, $\mathbf v = \sum_i\operatorname{Im}(\psi_i^*\nabla\psi_i)/
\sum_i|\psi_i|^2$, the guidance law of a particle with internal states
(without the spin term of the Pauli current).

The fields use spectral derivatives on the periodic grid. They are
singular at nodes of $\psi$, where the density is zero; there, a small
fraction ``eps`` of the largest density regularizes the division.

>>> traj = BohmTrajectories.from_density(grid, 200, rng=1)
>>> prop.propagate(grid, dt, n_steps, callback=traj, every=5)
>>> traj.t, traj.positions  # shape (n_times, n_trajectories, dim)
"""

import numpy as np
from scipy.ndimage import map_coordinates

from .analyzers import Analyzer

__all__ = ["velocity_field", "quantum_potential", "quantum_force", "BohmTrajectories"]


def _geometry(grid):
    geo = grid._geometry()
    lower = [float(a) for a in geo["lower"]]
    extent = [float(a) for a in geo["extent"]]
    samples = [int(n) for n in geo["samples"]]
    return lower, extent, samples


def _wavenumbers(grid):
    """Wavenumbers along each axis, shaped to broadcast over the grid."""

    _, extent, samples = _geometry(grid)
    dim = len(samples)
    ks = []
    for axis, (length, n) in enumerate(zip(extent, samples, strict=True)):
        shape = [1] * dim
        shape[axis] = n
        ks.append((2 * np.pi * np.fft.fftfreq(n, length / n)).reshape(shape))
    return ks


def _gradient(grid, f):
    """Spectral gradient of the array f, one array per axis; the leading axis of components (if f has one more
    dimension than the grid) is left alone."""

    axes = tuple(range(f.ndim - grid.dim, f.ndim))
    F = np.fft.fftn(f, axes=axes)
    return [np.fft.ifftn(1j * k * F, axes=axes) for k in _wavenumbers(grid)]


def _components(grid, psi):
    """psi with a leading axis of components: one component for the plain grids."""

    psi = np.asarray(grid.psi if psi is None else psi)
    return psi if psi.ndim == grid.dim + 1 else psi[None]


def velocity_field(grid, psi=None, eps=1e-10):
    r"""Bohmian velocity field $\mathbf v = \operatorname{Im}(\psi^*\nabla\psi)/|\psi|^2$.

    Parameters
    ----------
    grid : Grid1d, Grid2d, Grid3d, MultiGrid1d or MultiGrid2d
        The grid; its current wavefunction is used unless ``psi`` is given.
    psi : array, optional
        Wavefunction on the grid, with a leading axis of components on
        the multi-component grids.
    eps : float, optional
        Regularization at nodes, relative to the largest density.

    Returns
    -------
    v : array, or tuple of arrays
        In 1d the velocity $v(x)$, otherwise one array per component.
    """

    psi = _components(grid, psi)
    rho = np.sum(np.abs(psi) ** 2, axis=0)
    rho_reg = rho + eps * rho.max()
    v = [np.sum(np.imag(np.conj(psi) * d), axis=0) / rho_reg for d in _gradient(grid, psi)]
    w = getattr(grid, "lz_coefficient", 0.0)
    if w and grid.dim == 2:
        v[0] = v[0] + w * grid.Y
        v[1] = v[1] - w * grid.X
    return v[0] if grid.dim == 1 else tuple(v)


def quantum_potential(grid, psi=None, eps=1e-10):
    r"""Quantum potential $Q = -\nabla^2 R/(2R)$ with $R = |\psi|$.

    It is computed as $Q = -\frac{\nabla^2\rho}{4\rho} +
    \frac{|\nabla\rho|^2}{8\rho^2}$, which avoids derivatives of $|\psi|$
    (not smooth at nodes); ``eps`` regularizes the division where the
    density vanishes, so $Q$ is meaningful only where $\rho$ is not tiny.
    One-component grids only.
    """

    psi = np.asarray(grid.psi if psi is None else psi)
    if psi.ndim != grid.dim:
        raise ValueError("quantum_potential needs a one-component wavefunction")
    rho = np.abs(psi) ** 2
    rho_reg = rho + eps * rho.max()
    grad = [np.real(g) for g in _gradient(grid, rho)]
    lap = np.real(np.fft.ifftn(-sum(k**2 for k in _wavenumbers(grid)) * np.fft.fftn(rho)))
    return -lap / (4 * rho_reg) + sum(g**2 for g in grad) / (8 * rho_reg**2)


def quantum_force(grid, psi=None, eps=1e-10):
    r"""Quantum force $-\nabla Q$; in 1d an array, otherwise one per component.

    Uses fourth order finite differences of :func:`quantum_potential`."""

    # fourth order finite differences: Q is not smooth across the region where the density vanishes,
    # and a spectral derivative would spread that error over the whole grid
    Q = quantum_potential(grid, psi, eps)
    _, extent, samples = _geometry(grid)
    F = []
    for axis, (length, n) in enumerate(zip(extent, samples, strict=True)):
        h = length / n
        d = (8 * (np.roll(Q, -1, axis) - np.roll(Q, 1, axis)) - (np.roll(Q, -2, axis) - np.roll(Q, 2, axis))) / (12 * h)
        F.append(-d)
    return F[0] if grid.dim == 1 else tuple(F)


class BohmTrajectories(Analyzer):
    r"""Follow Bohmian trajectories along with the propagation.

    Each call advances all points from the time of the previous call to
    ``grid.t`` with Heun's method (the trapezoidal rule), using the velocity
    field of the previous and the current wavefunction, interpolated
    between grid points with cubic splines. The interval between calls is the
    time step of the trajectories: call the analyzer often (every few
    propagation steps) where the velocity field changes quickly, and use
    ``substeps`` to split the interval further at the same cost in FFTs
    (the velocity field is then interpolated in time). Points wrap around
    the periodic grid.

    Attributes after a series of calls: ``t`` (times) and ``positions``,
    shape ``(n_times, n_points)`` in 1d and ``(n_times, n_points, dim)``
    otherwise.
    """

    def __init__(self, positions, substeps=4, eps=1e-10, order=3):
        """
        Parameters
        ----------
        positions : array
            Starting points, shape ``(n,)`` in 1d or ``(n, dim)``.
        substeps : int, optional
            Heun steps per interval between two calls.
        eps : float, optional
            Regularization of the velocity at nodes, see :func:`velocity_field`.
        order : int, optional
            Order of the spline that interpolates the velocity between grid
            points: 3 (cubic) is accurate for smooth fields, 1 (linear) is
            more robust near nodes, where the velocity is singular.
        """

        self._start = np.array(positions, dtype=float)
        self.substeps = int(substeps)
        self.eps = eps
        self.order = int(order)
        self._t, self._positions = [], []
        self._previous = None  # (t, velocity fields) of the last call

    @classmethod
    def from_density(cls, grid, n, rng=None, **kwargs):
        r"""Start ``n`` points drawn at random from $|\psi|^2$ on the grid
        (uniformly within the chosen cell)."""

        rng = np.random.default_rng(rng)
        lower, extent, samples = _geometry(grid)
        rho = np.sum(np.abs(_components(grid, None)) ** 2, axis=0)
        cells = rng.choice(rho.size, size=n, p=(rho / rho.sum()).ravel())
        index = np.array(np.unravel_index(cells, rho.shape), dtype=float).T
        spacing = np.array(extent) / np.array(samples)
        points = np.array(lower) + (index + rng.random(index.shape) - 0.5) * spacing
        return cls(points[:, 0] if grid.dim == 1 else points, **kwargs)

    @classmethod
    def from_quantiles(cls, grid, n, **kwargs):
        r"""1d only: start ``n`` points at the quantiles $(i + \frac12)/n$ of
        $|\psi|^2$, each carrying the same probability; the classic way of
        drawing Bohmian trajectories, since they never cross and keep their
        order."""

        if grid.dim != 1:
            raise ValueError("from_quantiles needs a 1d grid")
        # the density, Fourier-interpolated to a grid 16 times finer, integrated with the trapezoidal rule
        rho = np.sum(np.abs(_components(grid, None)) ** 2, axis=0)
        n_fine = 16 * rho.size
        spectrum = np.fft.fft(rho)
        half = rho.size // 2
        r_fine = np.zeros(n_fine, dtype=complex)
        r_fine[:half], r_fine[-half:] = spectrum[:half], spectrum[-half:]
        rho_fine = np.maximum(np.real(np.fft.ifft(r_fine)), 0.0)
        x = grid.x_vals[0] + grid.x_extent * np.arange(n_fine + 1) / n_fine
        rho_fine = np.append(rho_fine, rho_fine[0])
        cdf = np.concatenate(([0.0], np.cumsum((rho_fine[1:] + rho_fine[:-1]) / 2)))
        return cls(np.interp((np.arange(n) + 0.5) / n, cdf / cdf[-1], x), **kwargs)

    def _velocity_at(self, fields, points, grid_info):
        lower, extent, samples = grid_info
        coords = [(points[:, a] - lower[a]) / (extent[a] / samples[a]) for a in range(len(samples))]
        return np.stack(
            [map_coordinates(f, coords, order=self.order, mode="grid-wrap") for f in fields],
            axis=1,
        )

    def add_data(self, grid):
        info = _geometry(grid)
        v = velocity_field(grid, eps=self.eps)
        fields = (v,) if grid.dim == 1 else v
        if self._previous is None:
            points = self._start.reshape(len(self._start), -1).copy()
        else:
            t0, fields0, points = self._previous
            h = (grid.t - t0) / self.substeps
            for s in range(self.substeps):
                # velocity fields at the start and end of the substep, interpolated in time
                a, b = s / self.substeps, (s + 1) / self.substeps
                f_a = [(1 - a) * f0 + a * f1 for f0, f1 in zip(fields0, fields, strict=True)]
                f_b = [(1 - b) * f0 + b * f1 for f0, f1 in zip(fields0, fields, strict=True)]
                k1 = self._velocity_at(f_a, points, info)
                k2 = self._velocity_at(f_b, points + h * k1, info)
                points = points + h / 2 * (k1 + k2)
            lower, extent = np.array(info[0]), np.array(info[1])
            points = lower + np.mod(points - lower, extent)
        self._previous = (grid.t, fields, points)
        self._t.append(grid.t)
        self._positions.append(points[:, 0].copy() if grid.dim == 1 else points.copy())

    def __len__(self):
        return len(self._t)

    @property
    def t(self):
        """Times of the calls."""
        return np.array(self._t)

    @property
    def positions(self):
        """Positions at the times ``t``."""
        return np.array(self._positions)
