r"""Laser pulses and atoms in strong fields.

A laser pulse in the dipole approximation is a homogeneous, time-dependent
field $E(t)$. :class:`Pulse` derives it from a vector potential,
$E = -\mathrm{d}A/\mathrm{d}t$, with $A$ vanishing before and after the pulse,
so the field has no DC component and a free electron ends at rest.
:class:`LaserField` couples it to the electron, of charge $-1$, in the
length gauge, $V = E(t)\,x$, so the force on the electron is $-E(t)$.

Together with a soft-core Coulomb atom, :class:`~so_schroedinger.potentials.SoftCoulomb`,
and an absorber this covers Rabi oscillations, ionization and high harmonic
generation. :class:`DipoleResponse` records the dipole, its velocity and its
acceleration, and :func:`harmonic_spectrum` turns them into a spectrum:

>>> pulse = Pulse(E0=units.field_from_intensity(1e14), omega=units.omega_from_wavelength(800), n_cycles=8)
>>> potential = so.SoftCoulomb() + LaserField(pulse)
>>> response = DipoleResponse()
>>> prop.propagate(grid, dt, int(pulse.duration / dt), callback=response)
>>> order, power = harmonic_spectrum(response.t, response.acceleration, omega0=pulse.omega)

After the pulse, :func:`photoelectron_spectrum` gives the energy distribution
of the electron with the window operator method.
"""

import numpy as np

from .analyzers import Analyzer
from .potentials import Potential

__all__ = ["Pulse", "LaserField", "DipoleResponse", "harmonic_spectrum", "photoelectron_spectrum"]


class Pulse:
    r"""A laser pulse $E(t) = -\mathrm{d}A/\mathrm{d}t$ with the vector potential

    $$A(t) = -\frac{E_0}{\omega}\, f(t)\, \sin\big(\omega (t - t_c) + \varphi\big),$$

    where $f$ is the envelope, $t_c$ the center of the pulse and $\varphi$ the
    carrier-envelope phase. For a slowly varying envelope,
    $E(t) \approx E_0 f(t) \cos(\omega (t - t_c) + \varphi)$.

    Parameters
    ----------
    E0 : float
        Peak field amplitude, e.g. ``units.field_from_intensity(1e14)``.
    omega : float
        Carrier frequency, e.g. ``units.omega_from_wavelength(800)``.
    n_cycles : float
        Length of the pulse in optical cycles: the total length for
        ``"sin2"`` and ``"trapezoid"``, the FWHM of the intensity for
        ``"gaussian"``.
    envelope : {"sin2", "trapezoid", "gaussian"}, optional
        ``"sin2"``: $f = \sin^2(\pi (t - t_0)/T)$ over the duration $T$.
        ``"trapezoid"``: constant amplitude with $\sin^2$ ramps of ``ramp``
        cycles at both ends, e.g. for Rabi oscillations.
        ``"gaussian"``: $f = \exp(-2\ln 2\,(t - t_c)^2/\tau^2)$ with intensity
        FWHM $\tau$, cut off after $\pm 2\tau$ from the center (and shifted
        by $2^{-8}$ there to go to zero).
    cep : float, optional
        Carrier-envelope phase $\varphi$.
    t0 : float, optional
        Start of the pulse.
    ramp : float, optional
        Ramp length in cycles for the ``"trapezoid"`` envelope.
    """

    def __init__(self, E0, omega, n_cycles, envelope="sin2", cep=0.0, t0=0.0, ramp=2.0):
        if envelope not in ("sin2", "trapezoid", "gaussian"):
            raise ValueError("envelope must be 'sin2', 'trapezoid' or 'gaussian'")
        self.E0, self.omega, self.n_cycles = float(E0), float(omega), float(n_cycles)
        self.envelope, self.cep, self.t0 = envelope, float(cep), float(t0)
        self.period = 2 * np.pi / self.omega
        if envelope == "gaussian":
            self._tau = self.n_cycles * self.period
            self.duration = 4 * self._tau
        else:
            self.duration = self.n_cycles * self.period
        self._ramp = float(ramp) * self.period
        if envelope == "trapezoid" and 2 * self._ramp > self.duration:
            raise ValueError("the ramps are longer than the pulse")
        self.t_center = self.t0 + self.duration / 2

    def _envelope(self, t):
        """Envelope f(t) and its derivative."""

        s = np.asarray(t, dtype=float) - self.t0
        T = self.duration
        inside = (s >= 0) & (s <= T)
        if self.envelope == "sin2":
            f = np.sin(np.pi * s / T) ** 2
            df = np.pi / T * np.sin(2 * np.pi * s / T)
        elif self.envelope == "trapezoid":
            r = self._ramp
            up, down = s < r, s > T - r
            phase_up, phase_down = np.pi * s / (2 * r), np.pi * (T - s) / (2 * r)
            f = np.where(up, np.sin(phase_up) ** 2, np.where(down, np.sin(phase_down) ** 2, 1.0))
            df = np.where(
                up,
                np.pi / (2 * r) * np.sin(2 * phase_up),
                np.where(down, -np.pi / (2 * r) * np.sin(2 * phase_down), 0.0),
            )
        else:
            u = s - T / 2
            a = 2 * np.log(2) / self._tau**2
            g = np.exp(-a * u**2)
            edge = np.exp(-a * (T / 2) ** 2)  # shifted so that A vanishes at the ends
            f = (g - edge) / (1 - edge)
            df = -2 * a * u * g / (1 - edge)
        return np.where(inside, f, 0.0), np.where(inside, df, 0.0)

    def A(self, t):
        """Vector potential $A(t)$."""

        f, _ = self._envelope(t)
        return -self.E0 / self.omega * f * np.sin(self.omega * (np.asarray(t) - self.t_center) + self.cep)

    def E(self, t):
        r"""Electric field $E(t) = -\mathrm{d}A/\mathrm{d}t$."""

        f, df = self._envelope(t)
        phase = self.omega * (np.asarray(t) - self.t_center) + self.cep
        return self.E0 / self.omega * (df * np.sin(phase) + self.omega * f * np.cos(phase))

    __call__ = E

    @property
    def ponderomotive_energy(self):
        r"""Ponderomotive energy $U_p = E_0^2/(4\omega^2)$ at the peak, the mean
        quiver energy of a free electron."""
        return self.E0**2 / (4 * self.omega**2)

    @property
    def quiver_amplitude(self):
        r"""Classical excursion $\alpha = E_0/\omega^2$ of a free electron;
        the grid must hold a few of these."""
        return self.E0 / self.omega**2

    def cutoff(self, Ip):
        r"""High harmonic cutoff energy $I_p + 3.17\,U_p$ of the three step model."""
        return Ip + 3.17 * self.ponderomotive_energy

    def keldysh(self, Ip):
        r"""Keldysh parameter $\gamma = \sqrt{I_p/(2U_p)}$: below 1 tunnel
        ionization, above 1 multiphoton ionization."""
        return np.sqrt(Ip / (2 * self.ponderomotive_energy))


class LaserField(Potential):
    r"""A laser pulse in the dipole approximation and length gauge,
    $V(\mathbf{r}, t) = E(t)\, \hat{\mathbf{e}}\cdot\mathbf{r}$, in 1d, 2d or 3d.

    Parameters
    ----------
    field : Pulse or callable
        The field $E(t)$, a :class:`Pulse` or any function of time.
    polarization : tuple of float, optional
        Polarization direction $\hat{\mathbf{e}}$ in 2d or 3d (normalized
        here); ignored in 1d. Defaults to $x$.
    """

    is_time_dependent = True

    def __init__(self, field, polarization=(1.0, 0.0)):
        self.field = field
        e = np.asarray(polarization, dtype=float)
        self.polarization = e / np.linalg.norm(e)

    def V(self, r, t):
        E = float(self.field(t))
        if isinstance(r, tuple):
            e = np.zeros(len(r))
            e[: min(len(r), len(self.polarization))] = self.polarization[: len(r)]
            return E * sum(ei * ri for ei, ri in zip(e, r, strict=True)) + 0.0j
        return E * np.asarray(r) + 0.0j


class DipoleResponse(Analyzer):
    r"""Record the dipole $\langle x\rangle$, its velocity $\langle p\rangle$
    and its acceleration $\langle -\partial V/\partial x\rangle$ (Ehrenfest),
    the sources of the emitted radiation. In 2d, the components along
    ``direction``.

    The acceleration form is the most accurate for high harmonics, since it
    weights the region near the nucleus where they are emitted. The force is
    the gradient of the real part of the grid potential (with the laser, but
    without the absorber), from finite differences, or from ``force(r, t)`` if
    given. Expectation values are not renormalized, so absorbed (ionized)
    parts no longer radiate.

    Parameters
    ----------
    force : callable, optional
        Exact force $-\partial V/\partial x$ as ``force(r, t)``.
    direction : tuple of float, optional
        Projection direction in 2d.
    """

    def __init__(self, force=None, direction=(1.0, 0.0)):
        self.force = force
        e = np.asarray(direction, dtype=float)
        self.direction = e / np.linalg.norm(e)
        self._t, self._x, self._v, self._a, self._norm = [], [], [], [], []

    def add_data(self, grid):
        rho = grid.density
        dV = grid.dV
        V = np.real(np.asarray(grid.V) - grid._absorber0)
        if grid.dim == 1:
            x = grid.x_vals
            force = self.force(x, grid.t) if self.force is not None else -np.gradient(V, grid.dx)
            psi_k = np.fft.fft(grid.psi)
            p = np.sum(grid.k_vals * np.abs(psi_k) ** 2) / len(x) * dV
        else:
            X, Y = grid.X, grid.Y
            ex, ey = self.direction
            x = ex * X + ey * Y
            if self.force is not None:
                fx, fy = self.force((X, Y), grid.t)
            else:
                fx, fy = np.gradient(-V, grid.dx, grid.dy)
            force = ex * fx + ey * fy
            psi_k = np.fft.fft2(grid.psi)
            KX, KY = np.meshgrid(grid.kx_vals, grid.ky_vals, indexing="ij")
            p = np.sum((ex * KX + ey * KY) * np.abs(psi_k) ** 2) / psi_k.size * dV
        self._t.append(grid.t)
        self._x.append(np.sum(x * rho) * dV)
        self._v.append(p)
        self._a.append(np.sum(np.real(force) * rho) * dV)
        self._norm.append(np.sum(rho) * dV)

    def __len__(self):
        return len(self._t)

    @property
    def t(self):
        """Sample times."""
        return np.array(self._t)

    @property
    def dipole(self):
        r"""$\langle x\rangle$, not renormalized."""
        return np.array(self._x)

    @property
    def velocity(self):
        r"""$\langle p\rangle$, not renormalized."""
        return np.array(self._v)

    @property
    def acceleration(self):
        r"""$\langle -\partial V/\partial x\rangle$, not renormalized."""
        return np.array(self._a)

    @property
    def population(self):
        r"""Norm $\Vert\psi\Vert^2$; one minus this is the ionization probability
        once the ionized part has reached the absorber."""
        return np.array(self._norm)


def harmonic_spectrum(t, signal, omega0=None, window="hann", pad=4):
    r"""Power spectrum $|\tilde s(\omega)|^2$ of a dipole signal, e.g. the
    acceleration from :class:`DipoleResponse`.

    Parameters
    ----------
    t : array
        Equidistant sample times.
    signal : array
        Dipole, velocity or acceleration.
    omega0 : float, optional
        Laser frequency; if given, frequencies are returned as harmonic
        orders $\omega/\omega_0$.
    window : str, optional
        Window from ``scipy.signal.get_window`` against leakage, or None.
    pad : int, optional
        Zero padding factor, for a smoother spectrum.

    Returns
    -------
    omega : array
        Angular frequencies $\ge 0$, or harmonic orders.
    power : array
        $|\tilde s(\omega)|^2$.
    """

    from scipy.signal import get_window

    t, signal = np.asarray(t, dtype=float), np.asarray(signal)
    dt = t[1] - t[0]
    if not np.allclose(np.diff(t), dt, rtol=1e-6, atol=1e-12):
        raise ValueError("the samples must be equidistant")
    s = signal - np.mean(signal) if window is None else signal * get_window(window, len(t))
    n = int(pad) * len(t)
    spectrum = np.fft.rfft(s, n) * dt
    omega = 2 * np.pi * np.fft.rfftfreq(n, dt)
    if omega0 is not None:
        omega = omega / omega0
    return omega, np.abs(spectrum) ** 2


def photoelectron_spectrum(grid, energies, width, n=2, potential=None, psi=None):
    r"""Energy distribution $P(E)$ of a 1d wavefunction by the window operator
    method (Schafer and Kulander, Phys. Rev. A 42, 5794 (1990)).

    The window $W_\gamma(E) = \gamma^{2^n}/\big((H - E)^{2^n} + \gamma^{2^n}\big)$
    is close to 1 for eigenstates of $H$ within about $\gamma$ of $E$ and falls
    off fast outside, so $\langle\psi|W_\gamma(E)|\psi\rangle$ is the
    probability in a band of width $\sim 2\gamma$ around $E$, without any
    eigenstates of the continuum. Factorizing the polynomial into
    $A A^\dagger$ turns it into $2^{n-1}$ banded linear solves per energy,
    $\langle\psi|W|\psi\rangle = \gamma^{2^n}\Vert A^{-1}\psi\Vert^2$.

    The result is divided by $\int W\,\mathrm{d}E$, so it is a density:
    $\int P(E)\,\mathrm{d}E$ over an interval is the probability to find the
    electron there, with a resolution of about $\gamma$. Positive energies are
    the photoelectrons, negative ones the bound states, which appear as peaks
    of width $\gamma$.

    Parameters
    ----------
    grid : Grid1d
        The grid; it must be large enough to hold the outgoing electrons,
        since an absorber takes them out of the spectrum.
    energies : array
        Energies $E$ at which to evaluate the spectrum.
    width : float
        Resolution $\gamma$; resolving peaks a photon energy $\omega$ apart
        needs $\gamma \lesssim \omega/4$.
    n : int, optional
        Order of the window, exponent $2^n$; 2 or 3 are usual.
    potential : array, optional
        Real potential of $H$ on the grid; by default the real part of
        ``grid.V`` at the current time (call it after the pulse, when the
        laser field is off).
    psi : array, optional
        Wavefunction, by default ``grid.psi``.

    Returns
    -------
    P : array
        Spectral density at ``energies``.

    Notes
    -----
    $H$ is discretized with fourth order finite differences, which are
    accurate to $(k\,\Delta x)^4/90$ relative to the exact kinetic energy
    $k^2/2$: use a grid spacing with $k\,\Delta x \lesssim 0.5$ for the
    fastest electrons of interest.
    """

    from scipy.linalg import solve_banded

    if grid.dim != 1:
        raise ValueError("photoelectron_spectrum needs a 1d grid")
    psi = np.asarray(grid.psi if psi is None else psi, dtype=complex)
    V = np.real(np.asarray(grid.V if potential is None else potential))
    m = 2 ** int(n)
    gamma = float(width)
    N, c = psi.size, 1.0 / (24.0 * grid.dx**2)  # -1/2 d^2/dx^2 = c (f2 - 16 f1 + 30 f0 - 16 f-1 + f-2)
    diag = 30.0 * c + V
    # the roots of x^m + gamma^m in the upper half plane: A = prod (H - E - z_k)
    roots = gamma * np.exp(1j * np.pi * (2 * np.arange(m // 2) + 1) / m)
    ab = np.zeros((5, N), dtype=complex)
    ab[0, 2:], ab[1, 1:], ab[3, :-1], ab[4, :-2] = c, -16.0 * c, -16.0 * c, c
    P = np.empty(len(np.atleast_1d(energies)))
    for i, E in enumerate(np.atleast_1d(energies)):
        phi = psi
        for z in roots:
            ab[2] = diag - E - z
            phi = solve_banded((2, 2), ab, phi)
        P[i] = gamma**m * np.sum(np.abs(phi) ** 2) * grid.dx
    window_area = gamma * np.pi / (m / 2) / np.sin(np.pi / m)
    return P / window_area
