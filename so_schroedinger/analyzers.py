r"""Analyze wavepacket dynamics during time propagation.

An analyzer collects data from a grid at the times it is called with that
grid. Every analyzer is callable as ``analyzer(grid)``, so it can be passed
directly as ``callback`` to ``SplitOperator.propagate()`` or in the
``analyzers`` list of the animation functions:

>>> obs = Observables()
>>> obs(grid)  # record the initial state
>>> prop.propagate(grid, dt, n_steps, callback=obs, every=10)
>>> obs.t, obs.position

All analyzers except ``Wigner``, ``Husimi`` (1d only) and ``FarField`` (2d
only) work on 1d and 2d grids. Time integrals use the trapezoidal rule on the
sample times, which need not be equidistant (except for
``AutoCorrelation.spectrum()``). Analyzers copy what they need, so the grid
may change after each call. None of them plots or prints anything.
"""

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import get_window

from .phasespace import husimi, wigner

# list of exported names:
__all__ = [
    "Analyzer",
    "Observables",
    "AutoCorrelation",
    "EigenstateFilter",
    "EigenfunctionBuilder",
    "IntegratedDensity",
    "FarField",
    "Flux",
    "TransmissionSpectrum",
    "Wigner",
    "Husimi",
]


class Analyzer:
    """Base class: collects data from a grid each time it is called."""

    def add_data(self, grid):
        """Take data from the grid at its current time ``grid.t``."""

        raise NotImplementedError

    def __call__(self, grid):
        self.add_data(grid)


class _Trapezoid:
    """Trapezoidal weights for samples that arrive one at a time.

    The weight of a sample, $(t_{i+1} - t_{i-1})/2$, is known only once the
    next sample time is known, so each sample is held back by one call.
    """

    def __init__(self):
        self._t_before = None  # time of the sample before the pending one
        self._pending = None  # (t, item)

    def push(self, t, item):
        """Add a sample; return the previous ``(t, item, weight)`` or None."""

        done = None
        if self._pending is not None:
            t_pend, item_pend = self._pending
            t_before = t_pend if self._t_before is None else self._t_before
            done = (t_pend, item_pend, (t - t_before) / 2.0)
            self._t_before = t_pend
        self._pending = (t, item)
        return done

    def last(self):
        """The held back sample with its weight as last sample, or None."""

        if self._pending is None or self._t_before is None:
            return None
        t_pend, item_pend = self._pending
        return (t_pend, item_pend, (t_pend - self._t_before) / 2.0)


# -----------------------------------------------------------------------
class Observables(Analyzer):
    r"""Record norm and expectation values.

    After a series of calls, the attributes hold arrays with one entry per
    call:

    - ``t``: times
    - ``norm``: $\Vert\psi\Vert$ (decreases with absorbers)
    - ``position``: $\langle x\rangle$, in 2d $(\langle x\rangle, \langle y\rangle)$
    - ``momentum``: $\langle p\rangle$, in 2d $(\langle p_x\rangle, \langle p_y\rangle)$
    - ``width``: $\Delta x$, in 2d $(\Delta x, \Delta y)$
    - ``energy``: $\langle H\rangle$ (without the absorber); constant for
      time-independent potentials, so its drift is a check of the time step

    In 2d, ``position``, ``momentum`` and ``width`` have shape ``(n, 2)``.
    """

    def __init__(self):
        self._data = {"t": [], "norm": [], "position": [], "momentum": [], "width": [], "energy": []}

    def add_data(self, grid):
        self._data["t"].append(grid.t)
        self._data["norm"].append(grid.psi_norm)
        if grid.dim == 1:
            self._data["position"].append(grid.expectation_x())
            self._data["width"].append(grid.width_x())
        else:
            self._data["position"].append(grid.expectation_r())
            self._data["width"].append(grid.width_r())
        self._data["momentum"].append(grid.expectation_p())
        self._data["energy"].append(grid.energy())

    def __len__(self):
        return len(self._data["t"])

    @property
    def t(self):
        """Sample times."""
        return np.array(self._data["t"])

    @property
    def norm(self):
        r"""$\Vert\psi\Vert$."""
        return np.array(self._data["norm"])

    @property
    def position(self):
        r"""$\langle x\rangle$, in 2d $(\langle x\rangle, \langle y\rangle)$."""
        return np.array(self._data["position"])

    @property
    def momentum(self):
        r"""$\langle p\rangle$, in 2d $(\langle p_x\rangle, \langle p_y\rangle)$."""
        return np.array(self._data["momentum"])

    @property
    def width(self):
        r"""$\Delta x$, in 2d $(\Delta x, \Delta y)$."""
        return np.array(self._data["width"])

    @property
    def energy(self):
        r"""$\langle H\rangle$."""
        return np.array(self._data["energy"])


class AutoCorrelation(Analyzer):
    r"""Record the autocorrelation function $C(t) = \langle\psi_0|\psi(t)\rangle$
    and compute the spectrum from it.

    Parameters
    ----------
    reference : array, optional
        $\psi_0$. Defaults to the wavefunction of the first call.
    """

    def __init__(self, reference=None):
        self._reference = None if reference is None else np.array(reference, dtype=complex)
        self._t = []
        self._C = []

    def add_data(self, grid):
        if self._reference is None:
            self._reference = grid.psi.copy()
        self._t.append(grid.t)
        self._C.append(np.sum(np.conj(self._reference) * grid.psi) * grid.dV)

    @property
    def t(self):
        """Sample times."""
        return np.array(self._t)

    @property
    def C(self):
        r"""$C(t)$ at the sample times."""
        return np.array(self._C)

    def spectrum(self, window="hann"):
        r"""Spectrum $|\tilde C(E)| = \left|\int_0^T w(t)\,e^{iEt}\,C(t)\,\mathrm{d}t\right|$.

        Expanding $\psi_0$ in eigenstates, $C(t) = \sum_n |c_n|^2 e^{-iE_n t}$,
        so the spectrum has peaks at the eigenenergies $E_n$, weighted by
        $|c_n|^2$; cmp. Feit et al., J. Comp. Phys. 47, 412 (1982). The
        resolution is about $2\pi/T$, the largest energy $\pi/\Delta t$.

        Parameters
        ----------
        window : str or tuple, optional
            Window $w(t)$, as understood by ``scipy.signal.get_window()``.
            Only its second half is used, which decays from 1 at $t = 0$ to 0
            at $t = T$ (since $C(-t) = C(t)^*$). Defaults to Hann.

        Returns
        -------
        E : array
            Energies, ascending.
        amplitude : array
            $|\tilde C(E)|$.
        """

        t = self.t
        n = len(t)
        if n < 2:
            raise ValueError("at least two samples are needed for a spectrum")
        dt = t[1] - t[0]
        if not np.allclose(np.diff(t), dt, rtol=1e-6, atol=0.0):
            raise ValueError("the spectrum needs equidistant sample times")
        w = get_window(window, 2 * n, fftbins=False)[n:]
        E = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(n, dt))
        amplitude = np.abs(np.fft.fftshift(np.fft.ifft(self.C * w))) * n * dt
        return E, amplitude


class EigenstateFilter(Analyzer):
    r"""Build eigenstates for given energies on the fly, without storing the
    wavefunction at every time step.

    For each energy $E$ the filter accumulates
    $\varphi_E = \int_0^{T} w(t)\, e^{iEt}\,\psi(t)\,\mathrm{d}t$,
    with half a Hann window $w(t) = (1 + \cos(\pi t/T))/2$ that decays from 1
    at $t = 0$ to 0 at $t = T$. Times are counted from the first call.
    Cmp. Feit et al., J. Comp. Phys. 47, 412 (1982).

    The energy resolution is about $2\pi/T$; states closer in energy are
    mixed.

    Parameters
    ----------
    energies : float or array-like
        Energies to filter for.
    t_max : float
        Filter time $T$. Data added later than $T$ after the first call is
        ignored.
    """

    def __init__(self, energies, t_max):
        self.energies = np.atleast_1d(np.asarray(energies, dtype=float))
        self.t_max = float(t_max)
        self._t0 = None
        self._dV = None
        self._phi = None
        self._trapezoid = _Trapezoid()

    def add_data(self, grid):
        self._add(grid.t, grid.psi, grid.dV)

    def _add(self, t, psi, dV):
        if self._t0 is None:
            self._t0 = t
            self._dV = dV
            self._phi = np.zeros((len(self.energies),) + np.shape(psi), dtype=complex)
        t = t - self._t0
        if t > self.t_max * (1 + 1e-9):
            return
        done = self._trapezoid.push(t, np.array(psi, dtype=complex))
        if done is not None:
            self._accumulate(self._phi, *done)

    def _accumulate(self, phi, t, psi, weight):
        w = 0.5 * (1 + np.cos(np.pi * t / self.t_max)) * weight
        for i, E in enumerate(self.energies):
            phi[i] += w * np.exp(1j * E * t) * psi

    def eigenstates(self):
        r"""Return the filtered states, normalized to $\Vert\varphi_E\Vert = 1$.

        Returns
        -------
        phi : complex array
            ``phi[i]`` belongs to ``energies[i]``.
        """

        if self._phi is None:
            raise ValueError("no data has been added yet")
        phi = self._phi.copy()
        last = self._trapezoid.last()
        if last is not None:
            self._accumulate(phi, *last)
        norms = np.sqrt(np.sum(np.abs(phi) ** 2, axis=tuple(range(1, phi.ndim))) * self._dV)
        return phi / norms.reshape((-1,) + (1,) * (phi.ndim - 1))


class EigenfunctionBuilder(Analyzer):
    r"""Store $\psi(t)$ to build eigenstates for energies chosen after the
    propagation, e.g. from the peaks of ``AutoCorrelation.spectrum()``.

    This needs memory for all stored wavefunctions; use ``EigenstateFilter``
    if the energies are known in advance. The filter is the same, with $T$
    the time between the first and the last call.
    """

    def __init__(self):
        self._t = []
        self._psi = []
        self._dV = None

    def add_data(self, grid):
        self._t.append(grid.t)
        self._psi.append(grid.psi.copy())
        self._dV = grid.dV

    def eigenstates(self, energies):
        """Filtered states for the given energies, see ``EigenstateFilter``.

        Parameters
        ----------
        energies : float or array-like

        Returns
        -------
        phi : complex array
            ``phi[i]`` belongs to ``energies[i]``.
        """

        if len(self._t) < 2:
            raise ValueError("at least two samples are needed")
        filt = EigenstateFilter(energies, self._t[-1] - self._t[0])
        for t, psi in zip(self._t, self._psi, strict=True):
            filt._add(t, psi, self._dV)
        return filt.eigenstates()


class IntegratedDensity(Analyzer):
    r"""Time integrated density $\int |\psi(\mathbf{r}, t)|^2\,\mathrm{d}t$.

    Shows where a wave has been, e.g. the branches of branched flow.
    Subclasses integrate other densities by overriding ``_density(grid)``.
    """

    def __init__(self):
        self._acc = None
        self._trapezoid = _Trapezoid()

    def _density(self, grid):
        """The density to integrate, from the grid at its current time."""
        return grid.density

    def add_data(self, grid):
        rho = self._density(grid)
        if self._acc is None:
            self._acc = np.zeros(np.shape(rho))
        done = self._trapezoid.push(grid.t, rho)
        if done is not None:
            self._acc += done[2] * done[1]

    @property
    def density(self):
        """The integrated density so far."""
        if self._acc is None:
            raise ValueError("no data has been added yet")
        last = self._trapezoid.last()
        return self._acc if last is None else self._acc + last[2] * last[1]


class FarField(IntegratedDensity):
    r"""Far field of the waves emitted by a cavity or scatterer at ``center``.
    2d only.

    Far from its source, a wave moves along its momentum, so the far field
    is the distribution of the momentum directions of the emitted wave.
    The analyzer takes the wave in a ring $r_\mathrm{min} < |\mathbf{r} -
    \mathbf{r}_c| < r_\mathrm{max}$ (with edges smoothed over ``edge``),
    which excludes the source, Fourier transforms it and integrates the
    momentum density $|\tilde\psi(\mathbf{k}, t)|^2$ over time. Every part
    of the emitted wave crosses the ring once, in the same time for every
    direction, so

    $$I(\varphi) = \int_{k_\mathrm{min}}^{k_\mathrm{max}} \int
    |\tilde\psi(k\cos\varphi, k\sin\varphi, t)|^2\,\mathrm{d}t\;k\,\mathrm{d}k$$

    is proportional to the probability emitted per angle $\varphi$. The
    time integrated momentum density itself is in ``density``, on the
    momenta ``(grid.kx_vals, grid.ky_vals)`` in FFT order.

    The ring should start a few wavelengths outside the source, so that
    evanescent fields are excluded, end inside the absorber, and be wide
    enough to resolve the angles: its width $\Delta r$ blurs them by about
    $1/(k\Delta r)$. The propagation should last until the emission has
    passed the ring. Waves reflected back from the absorber are counted as
    well.

    Parameters
    ----------
    r_min, r_max : float
        Radii of the ring.
    center : tuple of float, optional
        Center $\mathbf{r}_c$ of the ring.
    k_range : tuple of float, optional
        Range of $|\mathbf{k}|$ in $I(\varphi)$, e.g. around the wavenumber
        of an emitting mode. Defaults to all momenta on the grid.
    n_angles : int, optional
        Number of angles $\varphi$ on $[-\pi, \pi)$.
    edge : float, optional
        Width of the smoothed edges; defaults to an eighth of the ring
        width.
    """

    def __init__(self, r_min, r_max, center=(0.0, 0.0), k_range=None, n_angles=360, edge=None):
        super().__init__()
        self.r_min, self.r_max = float(r_min), float(r_max)
        self.center = (float(center[0]), float(center[1]))
        self.k_range = k_range
        self.n_angles = int(n_angles)
        self.edge = (self.r_max - self.r_min) / 8 if edge is None else float(edge)
        self._window = None
        self._k = None

    def _density(self, grid):
        if grid.dim != 2:
            raise ValueError(f"{type(self).__name__} works on 2d grids only")
        if self._window is None:
            r = np.hypot(grid.X - self.center[0], grid.Y - self.center[1])
            self._window = (1 + np.tanh((r - self.r_min) / self.edge)) * (1 - np.tanh((r - self.r_max) / self.edge)) / 4
            self._k = (grid.kx_vals, grid.ky_vals)
            self._norm = grid.dV**2 / (4 * np.pi**2)  # psi(k) = dV/(2 pi) sum_r psi(r) exp(-ikr)
        return np.abs(np.fft.fft2(self._window * grid.psi)) ** 2 * self._norm

    @property
    def angles(self):
        r"""The angles $\varphi$, in $[-\pi, \pi)$."""
        return -np.pi + np.arange(self.n_angles) * 2 * np.pi / self.n_angles

    @property
    def intensity(self):
        r"""$I(\varphi)$ at ``angles``."""
        rho = np.fft.fftshift(self.density)
        kx, ky = np.fft.fftshift(self._k[0]), np.fft.fftshift(self._k[1])
        k_max = min(-kx[0], -ky[0])
        k_min, k_max = (0.0, k_max) if self.k_range is None else self.k_range
        dk = min(kx[1] - kx[0], ky[1] - ky[0]) / 2
        k = np.arange(k_min + dk / 2, k_max, dk)
        phi = self.angles
        interp = RegularGridInterpolator((kx, ky), rho, bounds_error=False, fill_value=0.0)
        points = np.stack(np.broadcast_arrays(k[None, :] * np.cos(phi[:, None]), k[None, :] * np.sin(phi[:, None])), -1)
        return np.sum(interp(points) * k, axis=1) * dk


class Flux(Analyzer):
    r"""Probability flux through a point (1d) or a line (2d).

    The current density is $j = \mathrm{Im}(\psi^*\nabla\psi)$ (atomic
    units, $m = 1$), with the derivative taken spectrally. In 1d the flux is
    $j(x_0, t)$, in 2d the flux through the line $x = x_0$ (``axis=0``) or
    $y = y_0$ (``axis=1``). The time integral of the flux is the probability
    that has passed, e.g. the transmission through a barrier. Unlike the
    probability to the right of the barrier, it counts the transmitted part
    even after an absorber has swallowed it.

    The flux at a single point is sensitive to high momentum components,
    e.g. from discontinuous potentials. Call the analyzer at every time step
    and use a time step that resolves the relevant momenta; otherwise the
    time integral can be off by several percent.

    Parameters
    ----------
    position : float
        $x_0$ (or $y_0$). The nearest grid point (line) is used.
    axis : int, optional
        In 2d, the axis normal to the line.
    """

    def __init__(self, position, axis=0):
        self.position = float(position)
        self.axis = int(axis)
        self._t = []
        self._flux = []

    def add_data(self, grid):
        axis = 0 if grid.dim == 1 else self.axis
        if grid.dim == 1:
            coords, k, d = grid.x_vals, grid.k_vals, None
        elif axis == 0:
            coords, k, d = grid.x_vals, grid.kx_vals, grid.dy
        else:
            coords, k, d = grid.y_vals, grid.ky_vals, grid.dx
        i = np.argmin(np.abs(coords - self.position))
        psi = grid.psi
        k_shape = [1] * psi.ndim
        k_shape[axis] = -1
        dpsi = np.fft.ifft(1j * k.reshape(k_shape) * np.fft.fft(psi, axis=axis), axis=axis)
        j = np.imag(np.conj(np.take(psi, i, axis=axis)) * np.take(dpsi, i, axis=axis))
        self._t.append(grid.t)
        self._flux.append(j if d is None else np.sum(j) * d)

    @property
    def t(self):
        """Sample times."""
        return np.array(self._t)

    @property
    def flux(self):
        """Flux at the sample times; positive in the direction of the axis."""
        return np.array(self._flux)

    @property
    def transferred(self):
        """Probability that has passed so far, $\\int j\\,\\mathrm{d}t$."""
        return trapezoid(self.flux, self.t) if len(self._t) > 1 else 0.0

    def cumulative(self):
        """Probability that has passed, at each sample time."""
        return cumulative_trapezoid(self.flux, self.t, initial=0.0)


class TransmissionSpectrum(Analyzer):
    r"""Transmission probability $T(E)$ for all energies from a single run
    (1d).

    A wavepacket $\psi_0(x) = (2\pi)^{-1/2}\int a(k) e^{ikx}\,\mathrm{d}k$
    starts on one side of a scatterer, moving towards it. Behind the
    scatterer, each of its plane wave components arrives multiplied by the
    transmission amplitude $t(k)$. The Fourier transform of the wave at a
    detector point $x_d$ there,
    $\tilde\psi(E) = \int\psi(x_d, t)\,e^{iEt}\,\mathrm{d}t$, picks out
    the component with $E = k^2/2$:

    $$T(E) = |t(k)|^2 = \frac{k^2\,|\tilde\psi(E)|^2}{2\pi\,|a(k)|^2}.$$

    This holds for every energy that the packet contains, so one packet that
    is short in space gives the whole curve $T(E)$ instead of one point per
    run. Requirements: the detector only sees waves moving away from the
    scatterer (an absorber behind it swallows them), the packet has
    no components moving the other way, and the run lasts until the wave at
    the detector has died out, also for slow components and long-lived
    resonances. Call the analyzer at every time step, from the start; the
    first call takes $\psi_0$.

    Parameters
    ----------
    x_detector : float
        Detector position $x_d$; the nearest grid point is used.
    direction : {+1, -1}, optional
        Direction of motion of the packet, i.e. the sign of $k$.
    """

    def __init__(self, x_detector, direction=+1):
        self.x_detector = float(x_detector)
        self.direction = 1 if direction > 0 else -1
        self._t = []
        self._psi_d = []
        self._psi0 = None

    def add_data(self, grid):
        if grid.dim != 1:
            raise ValueError("TransmissionSpectrum works on 1d grids only")
        if self._psi0 is None:
            self._psi0 = (grid.x_vals.copy(), grid.psi.copy(), grid.dx, grid.t)
        i = int(np.argmin(np.abs(grid.x_vals - self.x_detector)))
        self._t.append(grid.t)
        self._psi_d.append(grid.psi[i])

    @property
    def t(self):
        """Sample times."""
        return np.array(self._t)

    @property
    def signal(self):
        r"""$\psi(x_d, t)$ at the sample times."""
        return np.array(self._psi_d)

    def momentum_amplitude(self, k):
        r"""$a(k) = (2\pi)^{-1/2}\int\psi_0(x)\,e^{-ikx}\,\mathrm{d}x$ of the
        initial packet."""

        x, psi0, dx, _ = self._psi0
        k = np.atleast_1d(k)
        return np.exp(-1j * np.outer(k, x)) @ psi0 * dx / np.sqrt(2 * np.pi)

    def spectrum(self, E, min_weight=1e-6):
        r"""Transmission probability at the energies ``E``.

        Parameters
        ----------
        E : array
            Energies, > 0.
        min_weight : float, optional
            Energies at which the packet's momentum density $|a(k)|^2$ is
            below this fraction of its maximum carry no information and are
            returned as NaN.

        Returns
        -------
        T : array
            $T(E)$.
        """

        E = np.atleast_1d(np.asarray(E, dtype=float))
        k = self.direction * np.sqrt(2 * E)
        t = self.t - self._psi0[3]
        weights = np.gradient(t) if len(t) > 1 else np.ones_like(t)  # trapezoid weights
        if len(t) > 1:
            weights[0], weights[-1] = (t[1] - t[0]) / 2, (t[-1] - t[-2]) / 2
        psi_E = np.exp(1j * np.outer(E, t)) @ (weights * self.signal)
        a2 = np.abs(self.momentum_amplitude(k)) ** 2
        k_dense = self.direction * np.linspace(0.0, np.pi / self._psi0[2], 2048)
        a2_max = np.max(np.abs(self.momentum_amplitude(k_dense)) ** 2)
        T = k**2 * np.abs(psi_E) ** 2 / (2 * np.pi * np.maximum(a2, 1e-300))
        return np.where(a2 > min_weight * a2_max, T, np.nan)


class Wigner(Analyzer):
    r"""Record the Wigner function $W(x, p)$ at each call, see
    ``so_schroedinger.phasespace.wigner()``. 1d only.

    Each snapshot needs ``len(x) * len(p)`` floats (2N² for the full range on
    N grid points), so ``x_lim`` and ``p_lim`` help for many snapshots.

    Parameters
    ----------
    x_lim, p_lim : tuple of float, optional
        Phase space window to record.
    """

    def __init__(self, x_lim=None, p_lim=None):
        self.x_lim, self.p_lim = x_lim, p_lim
        self.x = self.p = None
        self._t = []
        self._W = []

    def _compute(self, grid):
        return wigner(grid, x_lim=self.x_lim, p_lim=self.p_lim)

    def add_data(self, grid):
        if grid.dim != 1:
            raise ValueError(f"{type(self).__name__} works on 1d grids only")
        self.x, self.p, W = self._compute(grid)
        self._t.append(grid.t)
        self._W.append(W)

    @property
    def t(self):
        """Sample times."""
        return np.array(self._t)

    @property
    def W(self):
        """Snapshots, ``W[n, i, j]`` at time ``t[n]`` and ``(x[i], p[j])``."""
        return np.array(self._W)


class Husimi(Wigner):
    r"""Record the Husimi function $Q(x, p)$ at each call, see
    ``so_schroedinger.phasespace.husimi()``. 1d only.

    The snapshots are in ``W``, as for ``Wigner``.

    Parameters
    ----------
    sigma : float, optional
        Position width of the coherent states.
    x_lim, p_lim : tuple of float, optional
        Phase space window to record.
    """

    def __init__(self, sigma=1.0, x_lim=None, p_lim=None):
        super().__init__(x_lim, p_lim)
        self.sigma = float(sigma)

    def _compute(self, grid):
        return husimi(grid, sigma=self.sigma, x_lim=self.x_lim, p_lim=self.p_lim)
