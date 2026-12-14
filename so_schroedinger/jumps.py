r"""Quantum jumps: measurement and decoherence by Monte Carlo wavefunctions.

An open system, coupled to an environment or watched by a detector, obeys a
Lindblad master equation for its density matrix,

$$\dot\rho = -i[H, \rho] + \sum_k \Big(L_k\rho L_k^\dagger - \tfrac12\{L_k^\dagger L_k, \rho\}\Big).$$

Instead of the density matrix, which would need $N^2$ numbers on a grid of
$N$ points, the *Monte Carlo wavefunction* method (Dalibard, Castin and
Mølmer 1992) follows single wavefunctions. Each evolves with the
non-Hermitian $H - \frac i2\sum_k L_k^\dagger L_k$, which slowly drains its
norm; when the norm has dropped below a random threshold, a *quantum jump*
$\psi \to L_k\psi$ happens, with $k$ chosen with probability
$\propto\Vert L_k\psi\Vert^2$, and the state is renormalized. Averaging over
many such trajectories reproduces $\rho$, and each trajectory is what one
run of the experiment records.

The monitors here have jump operators that act by multiplication in position
space, so the drain $\sum_k L_k^\dagger L_k$ is an imaginary potential:

- :class:`RegionMeasurement`: "is the particle in region $k$?", with
  $L_k = \sqrt\gamma\,P_k$ for projectors onto regions (or smooth versions),
  e.g. the two wells of a double well (quantum Zeno effect),
- :class:`Localization`: collisions with an environment that localize the
  particle to a width $s$ at a rate $\gamma$ (Joos-Zeh, GRW), which destroy
  the coherence between distant parts of a cat state,
- :class:`PositionMonitor`: continuous weak measurement of $x$, $L = \sqrt\gamma\,x$.

>>> monitor = RegionMeasurement.left_right(grid, rate=0.5, width=1.0)
>>> jumps = trajectory(grid, monitor, dt, n_steps, rng=1, callback=obs, every=10)
"""

import numpy as np

from .timeprop import SplitOperator

__all__ = ["Monitor", "RegionMeasurement", "Localization", "PositionMonitor", "trajectory", "master_equation"]


class Monitor:
    r"""Base class for a set of jump operators that act by multiplication.

    Derived classes implement :meth:`drain`, $\sum_k|L_k(\mathbf r)|^2$ on the
    grid, and :meth:`jump`, which applies a randomly chosen $L_k$ to
    ``grid.psi`` and returns a description of the jump.
    """

    def drain(self, grid):
        raise NotImplementedError

    def jump(self, grid, rng):
        raise NotImplementedError

    def kernel(self, grid):
        r"""$\sum_k L_k(x) L_k^*(x')$ on a 1d grid, shape ``(N, N)``, for
        :func:`master_equation`."""
        raise NotImplementedError


class RegionMeasurement(Monitor):
    r"""Repeated measurement of which of several regions holds the particle,
    $L_k = \sqrt{\gamma}\,f_k(\mathbf r)$, where $f_k$ is 1 in region $k$ and 0
    outside (a projector) or, for an unsharp measurement, goes smoothly from
    1 to 0 across the border.

    A jump multiplies the wave by $f_k$. If $\sum_k f_k^2 = 1$ everywhere,
    jumps happen at the constant rate $\gamma$. A sharp projector cuts the
    wave at the border, which kicks the particle to high energies; smooth
    $f_k$ avoid that.

    Parameters
    ----------
    regions : sequence of arrays
        The $f_k$ on the grid: boolean masks, or real arrays between 0 and 1.
    rate : float
        Measurement rate $\gamma$.
    """

    def __init__(self, regions, rate):
        self.regions = [np.asarray(r, dtype=float) for r in regions]
        self.rate = float(rate)

    @classmethod
    def left_right(cls, grid, rate, x0=0.0, width=0.0):
        r"""Measurement of the side of ``x0`` (in 2d: of the line $x = x_0$),
        with $f_{L,R} = \sqrt{(1 \mp \tanh((x - x_0)/w))/2}$ for ``width`` $w > 0$
        and sharp projectors for $w = 0$."""
        x = grid.x_vals if grid.dim == 1 else grid.X
        if width > 0:
            t = np.tanh((x - x0) / width)
            return cls([np.sqrt((1 - t) / 2), np.sqrt((1 + t) / 2)], rate)
        return cls([x < x0, x >= x0], rate)

    def drain(self, grid):
        return self.rate * np.sum([f**2 for f in self.regions], axis=0)

    def kernel(self, grid):
        return self.rate * sum(np.outer(f, f) for f in self.regions)

    def jump(self, grid, rng):
        rho = grid.density
        weights = np.array([np.sum(f**2 * rho) for f in self.regions])
        k = rng.choice(len(self.regions), p=weights / weights.sum())
        grid.psi = grid.psi * self.regions[k]
        return k


class Localization(Monitor):
    r"""Collisional decoherence: at the rate $\gamma$, the environment
    localizes the particle with a Gaussian of width $s$ at a random position
    $a$,

    $$L_a = \sqrt\gamma\,(2\pi s^2)^{-d/4}\,e^{-|\mathbf r - \mathbf a|^2/4s^2},$$

    with $a$ drawn from $\int |L_a\psi|^2$. Since $\int L_a^\dagger L_a\,da = \gamma$,
    jumps come at the constant rate $\gamma$. In the master equation the
    coherence $\rho(\mathbf r, \mathbf r')$ decays as
    $\exp\big(-\gamma t\,[1 - e^{-|\mathbf r - \mathbf r'|^2/8s^2}]\big)$: superpositions
    farther apart than $s$ lose their coherence at the rate $\gamma$.

    Parameters
    ----------
    rate : float
        Localization rate $\gamma$.
    width : float
        Localization width $s$.
    """

    def __init__(self, rate, width):
        self.rate, self.width = float(rate), float(width)

    def drain(self, grid):
        return np.full(np.shape(grid.density), self.rate)

    def kernel(self, grid):
        x = grid.x_vals
        return self.rate * np.exp(-((x[:, None] - x[None, :]) ** 2) / (8 * self.width**2))

    def _gaussian(self, grid, center):
        if grid.dim == 1:
            r2 = (grid.x_vals - center) ** 2
        else:
            r2 = (grid.X - center[0]) ** 2 + (grid.Y - center[1]) ** 2
        return np.exp(-r2 / (4 * self.width**2))

    def jump(self, grid, rng):
        from scipy.ndimage import gaussian_filter

        # probability density of the center: |psi|^2 smoothed with G^2, a
        # Gaussian of standard deviation s
        spacing = grid.dx if grid.dim == 1 else (grid.dx, grid.dy)
        sigma = self.width / np.asarray(spacing)
        weights = gaussian_filter(grid.density, sigma, mode="wrap").ravel()
        index = rng.choice(weights.size, p=weights / weights.sum())
        if grid.dim == 1:
            center = grid.x_vals[index] + rng.uniform(-0.5, 0.5) * grid.dx
        else:
            i, j = np.unravel_index(index, grid.density.shape)
            offset = rng.uniform(-0.5, 0.5, 2)
            center = (grid.x_vals[i] + offset[0] * grid.dx, grid.y_vals[j] + offset[1] * grid.dy)
        grid.psi = grid.psi * self._gaussian(grid, center)
        return center


class PositionMonitor(Monitor):
    r"""Continuous weak measurement of the position, $L = \sqrt\gamma\,x$
    (in 2d, of ``direction`` $\cdot\,\mathbf r$). A jump multiplies $\psi$ by $x$.
    For large $\gamma$ the jumps become frequent and small, the limit of
    continuous position measurement."""

    def __init__(self, rate, x0=0.0, direction=(1.0, 0.0)):
        self.rate, self.x0 = float(rate), x0
        self.direction = np.asarray(direction, dtype=float) / np.linalg.norm(direction)

    def _coordinate(self, grid):
        if grid.dim == 1:
            return grid.x_vals - self.x0
        x0 = (self.x0, 0.0) if np.isscalar(self.x0) else self.x0
        return self.direction[0] * (grid.X - x0[0]) + self.direction[1] * (grid.Y - x0[1])

    def drain(self, grid):
        return self.rate * self._coordinate(grid) ** 2

    def kernel(self, grid):
        x = self._coordinate(grid)
        return self.rate * np.outer(x, x)

    def jump(self, grid, rng):
        grid.psi = grid.psi * self._coordinate(grid)
        return None


def trajectory(grid, monitors, dt, n_steps, rng=None, callback=None, every=1, propagator=None):
    r"""Propagate one quantum jump trajectory.

    ``grid.psi`` evolves with $H - \frac i2\sum_k L_k^\dagger L_k$; when
    $\Vert\psi\Vert^2$ falls below a uniform random number, a jump is applied
    and $\psi$ renormalized. The callbacks see the normalized state. The time
    resolution of the jumps is ``dt``, so $\gamma\,\Delta t \ll 1$ is needed.
    The grid should have no absorber, since its losses would count as jumps.

    Parameters
    ----------
    grid : Grid
        The grid, with ``grid.psi`` the start state; it is modified.
    monitors : Monitor or sequence of Monitor
        The jump operators.
    dt : float
        Time step.
    n_steps : int
        Number of steps.
    rng : numpy.random.Generator or int, optional
        Random generator or seed.
    callback : callable or sequence of callables, optional
        Called as ``callback(grid)`` every ``every`` steps (after the first
        step), e.g. an analyzer.
    propagator : SplitOperator, optional
        Propagator to use; a second order SplitOperator by default.

    Returns
    -------
    jumps : list of (t, monitor index, outcome)
        Time of each jump, which monitor jumped, and what
        :meth:`Monitor.jump` returned (region index or localization center).
    """

    monitors = [monitors] if isinstance(monitors, Monitor) else list(monitors)
    callbacks = [] if callback is None else [callback] if callable(callback) else list(callback)
    rng = np.random.default_rng(rng)
    prop = SplitOperator() if propagator is None else propagator
    drains = [m.drain(grid) for m in monitors]
    absorber_before = grid._absorber0
    grid._absorber0 = absorber_before - 0.5j * np.sum(drains, axis=0)
    grid.update_potential(grid.t)
    grid.renormalize_psi()
    threshold = rng.uniform()
    jumps = []
    try:
        for step in range(1, int(n_steps) + 1):
            prop.step(grid, dt)
            norm = grid.psi_norm**2
            if norm < threshold:
                # which monitor: weights <psi|L_k^dagger L_k|psi> (before the step)
                rho = grid.density
                weights = np.array([np.sum(d * rho) for d in drains])
                k = rng.choice(len(monitors), p=weights / weights.sum()) if len(monitors) > 1 else 0
                outcome = monitors[k].jump(grid, rng)
                jumps.append((grid.t, k, outcome))
                grid.renormalize_psi()
                threshold = rng.uniform()
            else:
                # renormalize, and compare the next decay with what is left
                threshold = threshold / norm
                grid.renormalize_psi()
            if callbacks and step % every == 0:
                for cb in callbacks:
                    cb(grid)
    finally:
        grid._absorber0 = absorber_before
        grid.update_potential(grid.t)
    return jumps


def master_equation(grid, monitors, rho0, dt, n_steps, callback=None, every=1):
    r"""Solve the Lindblad master equation for the density matrix
    $\rho(x, x')$ on a 1d grid, as an exact reference for the trajectories.

    For jump operators that act by multiplication, the dissipator is
    elementwise, $\mathcal D[\rho](x, x') = \big(K(x, x') - \tfrac12 K(x, x) -
    \tfrac12 K(x', x')\big)\rho(x, x')$ with $K = \sum_k L_k(x)L_k^*(x')$, so a
    split operator step treats $\rho$ like a 2d wavefunction: the kinetic
    energy acts with opposite signs on $x$ and $x'$, and the potential and the
    dissipator are applied pointwise. This needs $N^2$ numbers, so it is
    meant for moderate grids.

    Parameters
    ----------
    grid : Grid1d
        Grid with the (time-independent) potential.
    monitors : Monitor or sequence of Monitor
    rho0 : array, shape (N, N)
        Initial density matrix, e.g. ``np.outer(psi, psi.conj()) * grid.dx``
        for a pure state (normalized so that ``trace(rho) = 1``).
    dt : float
        Time step.
    n_steps : int
        Number of steps.
    callback : callable, optional
        Called as ``callback(t, rho)`` every ``every`` steps.

    Returns
    -------
    rho : array
        The density matrix at the end.
    """

    import scipy.fft

    if grid.dim != 1:
        raise ValueError("master_equation works on 1d grids")
    monitors = [monitors] if isinstance(monitors, Monitor) else list(monitors)
    K = sum(m.kernel(grid) for m in monitors)
    diag = np.real(np.diag(K))
    V = np.real(np.asarray(grid.V) - grid._absorber0)
    half_potential = np.exp((-1j * (V[:, None] - V[None, :]) + K - 0.5 * (diag[:, None] + diag[None, :])) * dt / 2)
    k2 = grid.k_squared
    kinetic = np.exp(-0.5j * (k2[:, None] - k2[None, :]) * dt)
    rho = np.array(rho0, dtype=complex)
    t = grid.t
    for step in range(1, int(n_steps) + 1):
        rho *= half_potential
        rho = scipy.fft.ifft2(kinetic * scipy.fft.fft2(rho, workers=-1), workers=-1)
        rho *= half_potential
        t += dt
        if callback is not None and step % every == 0:
            callback(t, rho)
    return rho
