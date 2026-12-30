r"""Quantum Brownian motion: friction and temperature in phase space.

A particle coupled to a heat bath of many oscillators at temperature $T$
(the Caldeira–Leggett model) obeys, at high enough temperature, the master
equation

$$\dot\rho = -i[H, \rho] - \frac{i\gamma}{2}[x, \{p, \rho\}] - \gamma k_BT\,[x, [x, \rho]]$$

($\hbar = m = 1$). The second term is friction: it damps the momentum at the
rate $\gamma$. The third term is the thermal noise that goes with it, and it
is also what destroys the coherence between distant parts of a wave: in the
position representation it multiplies $\rho(x, x')$ by
$e^{-\gamma k_BT(x - x')^2 t}$, so that a cat state of two packets a distance
$d$ apart loses its interference at the rate $\gamma k_BT d^2$, far faster
than the packets themselves slow down when $d$ is larger than the thermal
wavelength (Zurek 1991).

For the Wigner function $W(x, p)$ the equation becomes a Kramers
(Fokker–Planck) equation with a quantum force term,

$$\partial_t W = -p\,\partial_x W + \frac{V(x + \frac{i}{2}\partial_p) - V(x - \frac{i}{2}\partial_p)}{i}\,W
+ \gamma\,\partial_p(pW) + \gamma k_BT\,\partial_p^2 W,$$

and each of its parts is simple in one of three representations
(Cabrera, Bondar, Jacobs and Rabitz 2015):

- free motion $-p\,\partial_x W$ is a shift in $x$, a phase factor
  $e^{-iqp\,\Delta t}$ after a Fourier transform $x \to q$;
- the potential is a phase factor $e^{-i[V(x + r/2) - V(x - r/2)]\Delta t}$
  in the mixed representation $\rho(x + r/2, x - r/2)$, a Fourier transform
  $p \to r$ away; in the classical limit the difference becomes $V'(x)\,r$;
- friction and noise form an Ornstein–Uhlenbeck process in $p$, which is
  solved exactly: in the $r$ representation it shrinks $r$ by
  $s = e^{-\gamma\Delta t}$ and multiplies by
  $e^{-k_BT r^2(1 - s^2)/2}$.

:class:`CaldeiraLeggett` composes them in a symmetric (Strang) splitting.
The steady state of a harmonic oscillator is the classical thermal state,
$\langle p^2\rangle = k_BT$, $\langle x^2\rangle = k_BT/\omega^2$: the
Caldeira–Leggett equation holds for $k_BT \gg \hbar\omega$, and below that it
can make the state slightly unphysical. ``lindblad=True`` adds the minimal
position diffusion $\frac{\gamma}{16k_BT}\partial_x^2 W$ that turns it into a
Lindblad equation and keeps $\rho$ positive. ``classical=True`` propagates
the classical Kramers equation with the same friction and noise instead, for
comparison.

>>> bath = CaldeiraLeggett((-10, 10), 256, 8.0, 256, potential=lambda x: x**2 / 2, gamma=0.1, temperature=0.5)
>>> bath.set_wavefunction(lambda x: np.exp(-((x - 4) ** 2) / 2) + np.exp(-((x + 4) ** 2) / 2))
>>> times, frames = bath.evolve(dt=0.02, n_steps=2000, every=20)
>>> anim = animate_wigner(bath.x, bath.p, frames, times)
"""

import inspect

import numpy as np
import scipy.fft

__all__ = ["CaldeiraLeggett", "thermal_wigner", "animate_wigner"]


def _takes_time(potential):
    try:
        params = inspect.signature(potential).parameters.values()
    except (TypeError, ValueError):
        return False
    positional = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL)]
    return len(positional) >= 2 or any(p.kind == p.VAR_POSITIONAL for p in positional)


class CaldeiraLeggett:
    r"""Wigner function of a particle in a heat bath, propagated by a split
    operator method.

    The Wigner function lives on the periodic grid of ``n_x`` positions in
    ``x_range`` and ``n_p`` momenta $p_j = (j - n_p/2)\,\Delta p$ up to
    ``p_max``. The momentum spacing fixes the largest distance
    $r_\mathrm{max} = \pi/\Delta p$ over which coherences are kept, so a cat
    state of separation $d$ needs $\Delta p < \pi/d$; free motion at the
    largest momenta must not wrap around in $x$ during the run.

    Parameters
    ----------
    x_range : tuple of float
        ``(x_min, x_max)`` of the periodic position grid.
    n_x : int
        Number of positions.
    p_max : float
        Largest momentum.
    n_p : int
        Number of momenta (even).
    potential : callable
        ``V(x)`` or ``V(x, t)``, vectorized. It is called at points between
        and beyond the grid positions, $x \pm r/2$.
    gamma : float, optional
        Friction rate $\gamma$: $\mathrm d\langle p\rangle/\mathrm dt =
        -\langle V'\rangle - \gamma\langle p\rangle$.
    temperature : float, optional
        $k_BT$ of the bath.
    lindblad : bool, optional
        Add the position diffusion $\frac{\gamma}{16k_BT}\partial_x^2W$ that
        makes the equation of Lindblad form (needs ``temperature > 0``).
    classical : bool, optional
        Propagate the classical Kramers equation (force $-V'(x)$ instead of
        the quantum potential term), with the same friction and noise.
    force : callable, optional
        $-V'(x)$ or $-V'(x, t)$ for ``classical=True``; by default a
        central difference of the potential.

    Attributes
    ----------
    x, p : array
        The positions and momenta of the grid.
    W : array, shape (n_x, n_p)
        The Wigner function, ``W[i, j]`` $= W(x_i, p_j)$, normalized to
        $\int\!\!\int W\,\mathrm dx\,\mathrm dp = 1$.
    t : float
        The time.
    """

    def __init__(
        self,
        x_range,
        n_x,
        p_max,
        n_p,
        potential,
        gamma=0.0,
        temperature=0.0,
        lindblad=False,
        classical=False,
        force=None,
    ):
        if n_p % 2:
            raise ValueError("n_p must be even")
        x_min, x_max = map(float, x_range)
        self.n_x, self.n_p = int(n_x), int(n_p)
        self.dx = (x_max - x_min) / self.n_x
        self.x = x_min + self.dx * np.arange(self.n_x)
        self.dp = float(p_max) / (self.n_p // 2)
        self.p = self.dp * (np.arange(self.n_p) - self.n_p // 2)
        self.dr = 2 * np.pi / (self.n_p * self.dp)
        self.r = self.dr * (np.arange(self.n_p) - self.n_p // 2)
        self.q = 2 * np.pi * np.fft.fftfreq(self.n_x, self.dx)
        self.gamma = float(gamma)
        self.temperature = float(temperature)
        if lindblad and self.temperature <= 0:
            raise ValueError("lindblad=True needs a positive temperature")
        self.lindblad = bool(lindblad)
        self.classical = bool(classical)
        self._potential = potential
        self._time_dependent = _takes_time(potential)
        self._force = force
        self.t = 0.0
        self.W = np.zeros((self.n_x, self.n_p))
        self._cache = {}

    # -- the potential ---------------------------------------------------------------------------------------------

    def V(self, x, t=None):
        """The potential at the positions ``x`` and time ``t`` (default: now)."""
        t = self.t if t is None else t
        return self._potential(x, t) if self._time_dependent else self._potential(x)

    def _force_at(self, x, t):
        if self._force is not None:
            return self._force(x, t) if _takes_time(self._force) else self._force(x)
        h = 1e-4 * max(1.0, float(np.max(np.abs(x))))
        return -(self.V(x + h, t) - self.V(x - h, t)) / (2 * h)

    # -- changes of representation ---------------------------------------------------------------------------------

    def _to_r(self, W):
        r""":math:`\rho(x, r) = \int W(x, p)\,e^{ipr}\,\mathrm dp` on the r grid."""
        n = self.n_p
        return n * self.dp * np.fft.fftshift(scipy.fft.ifft(np.fft.ifftshift(W, axes=1), axis=1), axes=1)

    def _to_p(self, rho):
        r""":math:`W(x, p) = \frac1{2\pi}\int\rho(x, r)\,e^{-ipr}\,\mathrm dr`, real part."""
        W = np.fft.fftshift(scipy.fft.fft(np.fft.ifftshift(rho, axes=1), axis=1), axes=1)
        return np.real(W) * self.dr / (2 * np.pi)

    # -- initial states --------------------------------------------------------------------------------------------

    def set_wavefunction(self, psi):
        r"""Start from the pure state $\psi$: a callable ``psi(x)`` or an
        object with a ``psi(x)`` method such as ``so.Gaussian1d``.

        $\rho(x + r/2, x - r/2) = \psi(x + r/2)\,\psi^*(x - r/2)$ is evaluated
        directly and Fourier transformed; the result is normalized."""
        f = psi.psi if hasattr(psi, "psi") else psi
        X, R = self.x[:, None], self.r[None, :]
        rho = f(X + R / 2) * np.conj(f(X - R / 2))
        self.set_wigner(self._to_p(rho))

    def set_density_matrix(self, rho):
        r"""Start from a density matrix given as a callable ``rho(x, x')``
        (vectorized), e.g. a mixture of states."""
        X, R = self.x[:, None], self.r[None, :]
        self.set_wigner(self._to_p(rho(X + R / 2, X - R / 2)))

    def set_wigner(self, W):
        """Start from the Wigner function ``W`` (shape ``(n_x, n_p)``); it is normalized."""
        W = np.array(W, dtype=float)
        if W.shape != (self.n_x, self.n_p):
            raise ValueError(f"W must have the shape {(self.n_x, self.n_p)}")
        self.W = W / (np.sum(W) * self.dx * self.dp)

    # -- propagation -----------------------------------------------------------------------------------------------

    def _factors(self, dt):
        """The parts of a step that depend only on ``dt``: the kinetic phase
        for half a step and the Ornstein-Uhlenbeck matrix in r for a full one."""
        if dt in self._cache:
            return self._cache[dt]
        kinetic = np.exp(-0.5j * self.q[:, None] * self.p[None, :] * dt)
        if self.lindblad:
            kinetic = kinetic * np.exp(-self.gamma / (16 * self.temperature) * self.q[:, None] ** 2 * dt / 2)
        ou = None
        if self.gamma != 0:
            s = np.exp(-self.gamma * dt)
            # band-limited interpolation rho(r s) from the samples rho(r'): (dp dr / 2pi) sum_p e^{ip(r s - r')},
            # with the unpaired momentum -p_max taken half at -p_max and half at +p_max, which keeps it real
            theta = self.dp * (self.r[:, None] * s - self.r[None, :])
            interp = np.cos(self.n_p // 2 * theta)
            for m in range(-self.n_p // 2 + 1, self.n_p // 2):
                interp += np.cos(m * theta)
            interp *= self.dp * self.dr / (2 * np.pi)
            damping = np.exp(-self.temperature * self.r**2 * (1 - s**2) / 2)
            ou = (damping[:, None] * interp).T  # acts on rows: rho @ ou
        self._cache[dt] = (kinetic, ou)
        return self._cache[dt]

    def _potential_phase(self, t, dt):
        X, R = self.x[:, None], self.r[None, :]
        if self.classical:
            return np.exp(1j * self._force_at(self.x, t)[:, None] * R * dt)
        return np.exp(-1j * (self.V(X + R / 2, t) - self.V(X - R / 2, t)) * dt)

    def _kinetic(self, kinetic):
        self.W = np.real(scipy.fft.ifft(kinetic * scipy.fft.fft(self.W, axis=0), axis=0))

    def step(self, dt):
        """One symmetric split step: half free motion, half potential,
        friction and noise, half potential, half free motion."""
        kinetic, ou = self._factors(dt)
        self._kinetic(kinetic)
        rho = self._to_r(self.W)
        t_mid = self.t + dt / 2
        if ou is None:
            rho *= self._potential_phase(t_mid, dt)
        else:
            half = self._potential_phase(t_mid, dt / 2)
            rho *= half
            rho = rho @ ou
            rho *= half
        self.W = self._to_p(rho)
        self._kinetic(kinetic)
        self.t += dt

    def evolve(self, dt, n_steps, every=None, callback=None):
        """Propagate for ``n_steps`` steps of ``dt``.

        Every ``every`` steps (and at the start) the Wigner function is
        stored, and ``callback(self)`` is called if given.

        Returns
        -------
        times : array
            The times of the stored frames.
        frames : array, shape (n_frames, n_x, n_p)
            The Wigner functions at these times (empty without ``every``).
        """
        times, frames = [], []

        def record():
            if every:
                times.append(self.t)
                frames.append(self.W.copy())
            if callback is not None:
                callback(self)

        record()
        for i in range(1, int(n_steps) + 1):
            self.step(dt)
            if every and i % every == 0:
                record()
            elif not every and callback is not None:
                callback(self)
        return np.array(times), np.array(frames)

    # -- observables -----------------------------------------------------------------------------------------------

    @property
    def norm(self):
        r"""$\int\!\!\int W\,\mathrm dx\,\mathrm dp$, the trace of $\rho$."""
        return float(np.sum(self.W) * self.dx * self.dp)

    @property
    def position_density(self):
        r"""The position density $\int W\,\mathrm dp$ on ``x``."""
        return self.W.sum(axis=1) * self.dp

    @property
    def momentum_density(self):
        r"""The momentum density $\int W\,\mathrm dx$ on ``p``."""
        return self.W.sum(axis=0) * self.dx

    def expectation(self, f):
        r"""$\int\!\!\int f(x, p)\,W\,\mathrm dx\,\mathrm dp$ for a vectorized ``f(x, p)``."""
        return float(np.sum(f(self.x[:, None], self.p[None, :]) * self.W) * self.dx * self.dp)

    @property
    def mean_x(self):
        r"""$\langle x\rangle$."""
        return float(np.sum(self.x * self.position_density) * self.dx)

    @property
    def mean_p(self):
        r"""$\langle p\rangle$."""
        return float(np.sum(self.p * self.momentum_density) * self.dp)

    @property
    def energy(self):
        r"""$\langle p^2/2 + V(x)\rangle$."""
        kinetic = np.sum(self.p**2 / 2 * self.momentum_density) * self.dp
        return float(kinetic + np.sum(self.V(self.x) * self.position_density) * self.dx)

    @property
    def purity(self):
        r"""$\mathrm{tr}\,\rho^2 = 2\pi\int\!\!\int W^2\,\mathrm dx\,\mathrm dp$: 1 for a pure state."""
        return float(2 * np.pi * np.sum(self.W**2) * self.dx * self.dp)

    @property
    def negativity(self):
        r"""$\int\!\!\int (|W| - W)/2\,\mathrm dx\,\mathrm dp$, the negative volume of $W$, a measure of
        interference that vanishes for classical-looking states."""
        return float(np.sum(np.abs(self.W) - self.W) / 2 * self.dx * self.dp)


def thermal_wigner(x, p, omega, temperature, x0=0.0):
    r"""Wigner function of the thermal state of a harmonic oscillator of
    frequency $\omega$ at $k_BT$, a Gaussian with
    $\langle p^2\rangle = \frac\omega2\coth\frac{\omega}{2k_BT}$ and
    $\langle x^2\rangle = \langle p^2\rangle/\omega^2$ (the ground state at
    $T = 0$, the classical Boltzmann distribution for $k_BT \gg \omega$).
    Returns ``W[i, j]`` at ``(x[i], p[j])``."""
    var_p = omega / 2 / np.tanh(omega / (2 * temperature)) if temperature > 0 else omega / 2
    var_x = var_p / omega**2
    X, P = np.asarray(x)[:, None] - x0, np.asarray(p)[None, :]
    return np.exp(-(X**2) / (2 * var_x) - P**2 / (2 * var_p)) / (2 * np.pi * np.sqrt(var_x * var_p))


def animate_wigner(
    x,
    p,
    frames,
    times=None,
    marginals=True,
    labels=None,
    potential=None,
    vmax=None,
    cmap="RdBu_r",
    interval=50,
    title=None,
    figsize=None,
    close_figure=True,
):
    r"""Animate a sequence of Wigner functions, or several side by side.

    Red is positive and blue negative, so interference fringes stand out;
    the colour scale is symmetric around zero.

    Parameters
    ----------
    x, p : array
        Positions and momenta.
    frames : array, shape (n_frames, len(x), len(p)), or a list of them
        The Wigner functions, e.g. from :meth:`CaldeiraLeggett.evolve`. A
        list of several such sequences (with the same number of frames) is
        shown as panels side by side, without marginals.
    times : array, optional
        The time of each frame, shown in the title.
    marginals : bool, optional
        Show the position and momentum densities beside a single panel.
    labels : list of str, optional
        Titles of the panels.
    potential : array, optional
        $V(x)$ on ``x``, drawn (scaled) under the position density.
    vmax : float, optional
        Colour scale limit; by default the largest $|W|$ of the first frame
        (of the first panel).
    cmap : str, optional
        A diverging colormap.
    interval : int, optional
        Delay between frames in milliseconds.
    title : str, optional
        Text before the time in the title.
    figsize : tuple, optional
    close_figure : bool, optional
        Close the figure so that a notebook shows only the animation.

    Returns
    -------
    matplotlib.animation.FuncAnimation
        Display it in a notebook with ``IPython.display.HTML(anim.to_jshtml())``.
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    panels = [np.asarray(f) for f in frames] if isinstance(frames, (list, tuple)) else [np.asarray(frames)]
    marginals = marginals and len(panels) == 1
    n_frames = len(panels[0])
    dx, dp = x[1] - x[0], p[1] - p[0]
    vmax = float(np.max(np.abs(panels[0][0]))) if vmax is None else vmax
    extent = (x[0] - dx / 2, x[-1] + dx / 2, p[0] - dp / 2, p[-1] + dp / 2)
    if marginals:
        fig = plt.figure(figsize=figsize or (7.5, 5.5))
        gs = fig.add_gridspec(2, 2, width_ratios=(4, 1), height_ratios=(1, 3), wspace=0.05, hspace=0.05)
        axes = [fig.add_subplot(gs[1, 0])]
        ax_x = fig.add_subplot(gs[0, 0], sharex=axes[0])
        ax_p = fig.add_subplot(gs[1, 1], sharey=axes[0])
    else:
        n = len(panels)
        fig, axes = plt.subplots(1, n, figsize=figsize or (3.6 * n + 0.6, 4.0), sharex=True, sharey=True, squeeze=False)
        axes = list(axes[0])
    images = []
    for i, (ax, frames_i) in enumerate(zip(axes, panels, strict=True)):
        images.append(
            ax.imshow(
                frames_i[0].T,
                origin="lower",
                extent=extent,
                aspect="auto",
                cmap=cmap,
                vmin=-vmax,
                vmax=vmax,
                interpolation="bilinear",
            )
        )
        ax.set_xlabel("$x$")
        if i == 0:
            ax.set_ylabel("$p$")
        if labels is not None:
            ax.set_title(labels[i], fontsize="medium")
    heading = (title + "   ") if title else ""
    label = fig.suptitle(heading + (f"$t$ = {times[0]:.1f}" if times is not None else ""))
    lines = []
    if marginals:
        rho_x = panels[0].sum(axis=2) * dp
        rho_p = panels[0].sum(axis=1) * dx
        top_x, top_p = 1.1 * rho_x.max(), 1.1 * rho_p.max()
        if potential is not None:
            v = np.asarray(potential, dtype=float)
            v = (v - v.min()) / (np.ptp(v) or 1.0) * top_x
            ax_x.plot(x, v, color="0.75", lw=1)
        fill = [ax_x.fill_between(x, 0, rho_x[0], color="C3", alpha=0.25)]
        lines.append(ax_x.plot(x, rho_x[0], color="C3")[0])
        lines.append(ax_p.plot(rho_p[0], p, color="C0")[0])
        ax_x.set_ylim(0, top_x)
        ax_p.set_xlim(0, top_p)
        ax_x.set_ylabel(r"$P(x)$")
        ax_p.set_xlabel(r"$P(p)$")
        ax_x.tick_params(labelbottom=False)
        ax_p.tick_params(labelleft=False)
        ax_x.set_yticks([])
        ax_p.set_xticks([])
    else:
        fig.tight_layout()

    def update(i):
        for image, frames_i in zip(images, panels, strict=True):
            image.set_data(frames_i[i].T)
        if times is not None:
            label.set_text(heading + f"$t$ = {times[i]:.1f}")
        if marginals:
            lines[0].set_ydata(rho_x[i])
            lines[1].set_xdata(rho_p[i])
            fill[0].remove()
            fill[0] = ax_x.fill_between(x, 0, rho_x[i], color="C3", alpha=0.25)
        return [*images, label, *lines]

    anim = FuncAnimation(fig, update, frames=n_frames, interval=interval, blit=False)
    if close_figure:
        plt.close(fig)
    return anim
