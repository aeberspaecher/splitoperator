r"""Semiclassical wavepacket propagation in 1d: Heller's thawed Gaussians and
the Herman-Kluk propagator.

Both follow classical trajectories $q(t), p(t)$ in the potential $V$ and
dress them with Gaussians; they are the wavepacket side of semiclassical
mechanics (Tannor, *Introduction to Quantum Mechanics: A Time-Dependent
Perspective*, ch. 10) and can be compared with the exact split operator
propagation on the same grid.

- :class:`ThawedGaussian`: a single Gaussian
  $\psi = \exp\{i[\alpha_t(x - q_t)^2 + p_t(x - q_t) + \gamma_t]\}$ whose
  center follows Hamilton's equations and whose complex width $\alpha_t$
  and phase $\gamma_t$ follow from a quadratic expansion of $V$ about the
  center (Heller, J. Chem. Phys. **62**, 1544 (1975)). Exact for
  potentials up to second order; elsewhere good while the packet stays
  narrower than the scale on which $V''$ changes.
- :class:`HermanKluk`: a phase space integral over frozen coherent states,
  each carried along its own trajectory with its classical action and a
  prefactor from the stability matrix (Herman and Kluk, Chem. Phys.
  **91**, 27 (1984); Kay, J. Chem. Phys. **100**, 4377 (1994)). It is the
  initial value form of the van Vleck-Gutzwiller propagator: no root
  search, no caustics, and it captures interference between trajectories,
  but needs many of them. Without the prefactor it is Heller's frozen
  Gaussian approximation (J. Chem. Phys. **75**, 2923 (1981)).

Units are atomic, $\hbar = m = 1$. Derivatives of the potential are taken
by central differences, so any :class:`~so_schroedinger.potentials.Potential`
or function ``V(x)`` works (the real part is used). Trajectories are
integrated with the classical fourth order Runge-Kutta scheme.
"""

import numpy as np

__all__ = ["ThawedGaussian", "HermanKluk", "coherent_state", "coherent_overlap"]


def _potential_function(potential, h):
    """V, V' and V'' as vectorized functions of (x, t)."""

    if hasattr(potential, "V"):

        def V(x, t):
            return np.real(np.asarray(potential.V(np.asarray(x, dtype=float), t)))

    else:

        def V(x, t):
            return np.real(np.asarray(potential(np.asarray(x, dtype=float)), dtype=complex))

    def derivatives(x, t):
        v0, vp, vm = V(x, t), V(x + h, t), V(x - h, t)
        return v0, (vp - vm) / (2 * h), (vp - 2 * v0 + vm) / h**2

    return derivatives


def coherent_state(x, q, p, gamma):
    r"""The coherent state $g_\gamma(x; q, p) = (\gamma/\pi)^{1/4}
    \exp(-\frac\gamma2(x - q)^2 + ip(x - q))$ at the positions ``x``;
    ``q`` and ``p`` may be arrays, which adds leading axes."""

    q, p = np.asarray(q)[..., None], np.asarray(p)[..., None]
    return (gamma / np.pi) ** 0.25 * np.exp(-gamma / 2 * (x - q) ** 2 + 1j * p * (x - q))


def coherent_overlap(q1, p1, q2, p2, gamma):
    r"""$\langle g_\gamma(q_1, p_1)|g_\gamma(q_2, p_2)\rangle = \exp\big(
    -\frac\gamma4(q_1 - q_2)^2 - \frac{(p_1 - p_2)^2}{4\gamma} +
    \frac i2(p_1 + p_2)(q_1 - q_2)\big)$."""

    dq, dp = np.subtract(q1, q2), np.subtract(p1, p2)
    return np.exp(-gamma * dq**2 / 4 - dp**2 / (4 * gamma) + 0.5j * np.add(p1, p2) * dq)


class ThawedGaussian:
    r"""Heller's thawed Gaussian wavepacket.

    $$\psi(x, t) = \exp\{i[\alpha_t(x - q_t)^2 + p_t(x - q_t) + \gamma_t]\},$$

    $$\dot q = p,\quad \dot p = -V'(q),\quad \dot\alpha = -2\alpha^2 -
    \tfrac12 V''(q),\quad \dot\gamma = i\alpha + \tfrac12 p^2 - V(q).$$

    It starts as ``so.Gaussian1d(x0, sigma, p0)``, i.e. $\alpha_0 =
    i/(2\sigma^2)$. The width equation is solved in its linear form,
    $\alpha = P/(2Q)$ with $\dot Q = P$, $\dot P = -V''(q)\,Q$ (the
    stability matrix acting on the complex vector $(Q, P)$), which stays
    regular where the Riccati equation for $\alpha$ is stiff; then
    $\gamma_t = \gamma_0 + S_t + \frac i2\ln Q_t$ with the classical action
    $S_t = \int(\frac12 p^2 - V)\,\mathrm{d}t$ and the branch of the
    logarithm followed in time. The norm is conserved exactly; the energy
    is not, since the potential is replaced by its local quadratic
    expansion.

    Parameters
    ----------
    potential : Potential or callable
        $V(x, t)$ as a :class:`~so_schroedinger.potentials.Potential`, or a
        function ``V(x)``.
    x0, sigma, p0 : float
        Initial center, width and momentum.
    h : float, optional
        Step of the finite differences for $V'$ and $V''$.
    """

    def __init__(self, potential, x0, sigma, p0, h=1e-4):
        self._derivatives = _potential_function(potential, h)
        self.t = 0.0
        self.q, self.p, self.S = float(x0), float(p0), 0.0
        self._QP = np.array([1.0, 1j / float(sigma) ** 2])  # Q, P with P/(2Q) = alpha
        self._gamma0 = 0.25j * np.log(np.pi * float(sigma) ** 2)
        self._phase_q = 0.0  # continuous arg Q

    @property
    def alpha(self):
        r"""Complex width parameter $\alpha_t$."""
        return self._QP[1] / (2 * self._QP[0])

    @property
    def gamma(self):
        r"""Complex phase $\gamma_t$ (its imaginary part keeps the norm)."""
        return self._gamma0 + self.S + 0.5j * (np.log(np.abs(self._QP[0])) + 1j * self._phase_q)

    def _rhs(self, y, t):
        q, p, _, big_q, big_p = y
        v, dv, d2v = self._derivatives(np.real(q), t)
        return np.array([p, -dv, p**2 / 2 - v, big_p, -d2v * big_q])

    def propagate(self, dt, n_steps, callback=None, every=1):
        """Do ``n_steps`` Runge-Kutta steps of length ``dt``;
        ``callback(self)`` after every ``every`` steps."""

        callbacks = [] if callback is None else [callback] if callable(callback) else list(callback)
        y = np.array([self.q, self.p, self.S, *self._QP], dtype=complex)
        for i in range(int(n_steps)):
            t = self.t
            k1 = self._rhs(y, t)
            k2 = self._rhs(y + dt / 2 * k1, t + dt / 2)
            k3 = self._rhs(y + dt / 2 * k2, t + dt / 2)
            k4 = self._rhs(y + dt * k3, t + dt)
            y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            self.t = t + dt
            self.q, self.p, self.S = float(y[0].real), float(y[1].real), float(y[2].real)
            step = np.angle(y[3] / self._QP[0])  # arg Q changes by less than pi per step
            self._QP = y[3:].copy()
            self._phase_q += step
            if callbacks and (i + 1) % every == 0:
                for cb in callbacks:
                    cb(self)

    def psi(self, x):
        """The wavepacket at the positions ``x``."""

        d = np.asarray(x) - self.q
        return np.exp(1j * (self.alpha * d**2 + self.p * d + self.gamma))

    @property
    def width(self):
        r"""Position width $\sigma$ in the convention of ``Gaussian1d``,
        $|\psi|^2 \propto e^{-(x - q)^2/\sigma^2}$."""
        return 1.0 / np.sqrt(2 * self.alpha.imag)


class HermanKluk:
    r"""Herman-Kluk semiclassical propagation of a 1d wavefunction.

    $$\psi(x, t) = \int\frac{\mathrm{d}q_0\,\mathrm{d}p_0}{2\pi}\,
    C_t\,e^{iS_t}\,g_\gamma(x; q_t, p_t)\,
    \langle g_\gamma(q_0, p_0)|\psi_0\rangle,$$

    with the coherent states $g_\gamma$ of :func:`coherent_state`, the
    trajectories $(q_t, p_t)$ from $(q_0, p_0)$, the action
    $S_t = \int (p^2/2 - V)\,\mathrm{d}t$ and the prefactor

    $$C_t = \Big[\tfrac12\Big(M_{qq} + M_{pp} - i\gamma M_{qp} +
    \frac{i}{\gamma}M_{pq}\Big)\Big]^{1/2}$$

    from the stability matrix $M_{ab} = \partial a_t/\partial b_0$, with
    the branch of the root followed continuously in time. The integral is a
    sum over a rectangular grid of initial points, keeping only those where
    $|\langle g_\gamma(q_0, p_0)|\psi_0\rangle|$ exceeds ``threshold`` times
    its maximum. At $t = 0$ the sum is the resolution of the identity, and
    for a quadratic potential the method is exact at all times. Elsewhere,
    the integrand oscillates more and more with time, and the phase space
    grid must be refined to follow it.

    Parameters
    ----------
    potential : Potential or callable
        $V(x, t)$ as a :class:`~so_schroedinger.potentials.Potential`, or a
        function ``V(x)``.
    x : array
        Positions at which $\psi_0$ is given and $\psi(x, t)$ is evaluated,
        e.g. ``grid.x_vals``.
    psi0 : array
        Initial wavefunction at ``x``.
    gamma : float, optional
        Width parameter of the coherent states. By default $1/(2\,\Delta
        x^2)$ from the position width of $\psi_0$, which matches a Gaussian
        $\psi_0$.
    dq, dp : float, optional
        Spacing of the initial points; by default $0.5/\sqrt\gamma$ and
        $0.5\sqrt\gamma$, a quarter of the coherent states' widths.
    threshold : float, optional
        Relative overlap below which initial points are dropped.
    prefactor : bool, optional
        With ``False``, $C_t = 1$: the frozen Gaussian approximation, which
        does not conserve the norm.
    h : float, optional
        Step of the finite differences for $V'$ and $V''$.
    """

    def __init__(self, potential, x, psi0, gamma=None, dq=None, dp=None, threshold=1e-4, prefactor=True, h=1e-4):
        self._derivatives = _potential_function(potential, h)
        self.x = np.asarray(x, dtype=float)
        psi0 = np.asarray(psi0, dtype=complex)
        dx = self.x[1] - self.x[0]
        rho = np.abs(psi0) ** 2
        rho = rho / (np.sum(rho) * dx)
        x_mean = np.sum(self.x * rho) * dx
        x_var = np.sum((self.x - x_mean) ** 2 * rho) * dx
        k = 2 * np.pi * np.fft.fftfreq(len(self.x), dx)
        rho_k = np.abs(np.fft.fft(psi0)) ** 2
        rho_k /= rho_k.sum()
        p_mean = np.sum(k * rho_k)
        p_var = np.sum((k - p_mean) ** 2 * rho_k)
        self.gamma = float(gamma) if gamma is not None else 1.0 / (2 * x_var)
        dq = 0.5 / np.sqrt(self.gamma) if dq is None else float(dq)
        dp = 0.5 * np.sqrt(self.gamma) if dp is None else float(dp)
        # initial points cover psi0 broadened by the coherent state
        wq = np.sqrt(x_var + 1 / (2 * self.gamma))
        wp = np.sqrt(p_var + self.gamma / 2)
        q0 = x_mean + dq * np.arange(-np.ceil(7 * wq / dq), np.ceil(7 * wq / dq) + 1)
        p0 = p_mean + dp * np.arange(-np.ceil(7 * wp / dp), np.ceil(7 * wp / dp) + 1)
        overlap = np.empty((len(q0), len(p0)), dtype=complex)
        for i, q in enumerate(q0):
            overlap[i] = np.conj(coherent_state(self.x, q, p0, self.gamma)) @ psi0 * dx
        keep = np.abs(overlap) > threshold * np.abs(overlap).max()
        q_all, p_all = np.meshgrid(q0, p0, indexing="ij")
        self.q0, self.p0 = q_all[keep], p_all[keep]
        self.weights = overlap[keep] * dq * dp / (2 * np.pi)
        self.prefactor = bool(prefactor)
        n = len(self.q0)
        self.t = 0.0
        self.q, self.p = self.q0.copy(), self.p0.copy()
        self.S = np.zeros(n)
        self.M = np.zeros((4, n))  # M_qq, M_qp, M_pq, M_pp
        self.M[0] = self.M[3] = 1.0
        self.C = np.ones(n, dtype=complex)

    @property
    def n_trajectories(self):
        """Number of trajectories."""
        return len(self.q0)

    def _rhs(self, y, t):
        q, p, _, m_qq, m_qp, m_pq, m_pp = y
        v, dv, d2v = self._derivatives(q, t)
        return np.array([p, -dv, p**2 / 2 - v, m_pq, m_pp, -d2v * m_qq, -d2v * m_qp])

    def _prefactor(self):
        m_qq, m_qp, m_pq, m_pp = self.M
        c2 = 0.5 * (m_qq + m_pp - 1j * self.gamma * m_qp + 1j / self.gamma * m_pq)
        c = np.sqrt(c2)
        # follow the branch: take the root closer to the previous value
        return np.where(np.abs(c - self.C) <= np.abs(c + self.C), c, -c)

    def propagate(self, dt, n_steps, callback=None, every=1):
        """Do ``n_steps`` Runge-Kutta steps of length ``dt`` for all
        trajectories; ``callback(self)`` after every ``every`` steps. Use a
        step that resolves the classical motion; the prefactor branch is
        followed from step to step."""

        callbacks = [] if callback is None else [callback] if callable(callback) else list(callback)
        y = np.vstack([self.q, self.p, self.S, self.M])
        for i in range(int(n_steps)):
            t = self.t
            k1 = self._rhs(y, t)
            k2 = self._rhs(y + dt / 2 * k1, t + dt / 2)
            k3 = self._rhs(y + dt / 2 * k2, t + dt / 2)
            k4 = self._rhs(y + dt * k3, t + dt)
            y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            self.t = t + dt
            self.q, self.p, self.S, self.M = y[0], y[1], y[2], y[3:]
            self.C = self._prefactor()
            if callbacks and (i + 1) % every == 0:
                for cb in callbacks:
                    cb(self)

    def project(self, q, p):
        r"""$\langle g_\gamma(q, p)|\psi(t)\rangle$, the overlap with a coherent
        state, computed analytically; for $\psi_0 = g_\gamma(q_0, p_0)$ the
        autocorrelation is ``project(q0, p0)``."""

        amplitude = self.weights * np.exp(1j * self.S) * (self.C if self.prefactor else 1.0)
        return complex(np.sum(amplitude * coherent_overlap(q, p, self.q, self.p, self.gamma)))

    def psi(self, x=None, chunk=2048):
        r"""$\psi(x, t)$ at the positions ``x`` (default: those of the
        initial wavefunction)."""

        x = self.x if x is None else np.asarray(x, dtype=float)
        amplitude = self.weights * np.exp(1j * self.S) * (self.C if self.prefactor else 1.0)
        result = np.zeros(len(x), dtype=complex)
        for start in range(0, len(self.q), chunk):
            s = slice(start, start + chunk)
            result += amplitude[s] @ coherent_state(x, self.q[s], self.p[s], self.gamma)
        return result
