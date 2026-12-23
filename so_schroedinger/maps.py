r"""The kicked rotor on the torus: the classical and quantum standard map,
for the Ehrenfest time of chaotic motion.

A rotor kicked periodically, $H = p^2/2 + K\cos x\sum_n\delta(t - n)$,
follows the (here symmetrized) standard map from kick to kick,

$$p_{1/2} = p + \tfrac{K}{2}\sin x,\qquad x' = x + p_{1/2},\qquad
p' = p_{1/2} + \tfrac{K}{2}\sin x',$$

which for $K \gtrsim 1$ is chaotic. Taking $x$ and $p$ both modulo $2\pi$
makes the phase space a torus of area $(2\pi)^2$. Quantum mechanically
the torus holds $N$ states, so that $2\pi\hbar N = (2\pi)^2$, i.e.
$\hbar = 2\pi/N$: the classical limit is $N \to \infty$. One kick is a
split-operator step (:class:`QuantumStandardMap`),

$$U = e^{-iK\cos\hat x/2\hbar}\,e^{-i\hat p^2/2\hbar}\,e^{-iK\cos\hat x/2\hbar},$$

exact on the $N$ grid points $x_j = 2\pi j/N$ with momenta $p = \hbar m$.

A minimum-uncertainty wave packet has a width $\sqrt{\hbar}$. Chaos
stretches it by $e^{\lambda}$ per kick, with the Lyapunov exponent
$\lambda$ (:meth:`StandardMap.lyapunov`), so after the *Ehrenfest time*

$$t_E \approx \frac{1}{\lambda}\ln\frac{1}{\hbar}$$

(up to factors of order one inside the logarithm) it covers the whole
phase space and interferes with itself: quantum and classical dynamics part
there, after a time that grows only logarithmically as $\hbar \to 0$
(Berman and Zaslavsky, Physica A **91**, 450 (1978); Chirikov, Izrailev and
Shepelyansky, Physica D **33**, 77 (1988)). The out-of-time-order
correlator (:meth:`QuantumStandardMap.otoc`) measures it directly: it grows
like $\hbar^2e^{2\lambda t}$ and saturates at $t_E$ (Larkin and
Ovchinnikov, Sov. Phys. JETP **28**, 1200 (1969); Rozenbaum, Ganeshan and
Galitski, Phys. Rev. Lett. **118**, 086801 (2017)).
"""

import numpy as np

__all__ = ["StandardMap", "QuantumStandardMap", "classical_otoc"]

TWO_PI = 2 * np.pi


def _wrap_p(p):
    return (p + np.pi) % TWO_PI - np.pi


class StandardMap:
    r"""The classical (symmetrized) standard map on the torus
    $[0, 2\pi) \times [-\pi, \pi)$.

    Parameters
    ----------
    K : float
        Kick strength; chaotic for $K \gtrsim 1$, with $\lambda \approx
        \ln(K/2)$ for large $K$.
    """

    def __init__(self, K):
        self.K = float(K)

    def step(self, x, p):
        """One kick, for arrays of points."""
        p = p + 0.5 * self.K * np.sin(x)
        x = (x + p) % TWO_PI
        p = p + 0.5 * self.K * np.sin(x)
        return x, _wrap_p(p)

    def orbit(self, x, p, n):
        """Points after 0, 1, ..., n kicks, arrays of shape ``(n + 1,) + x.shape``."""
        x, p = np.asarray(x, dtype=float), np.asarray(p, dtype=float)
        xs, ps = [x], [p]
        for _ in range(n):
            x, p = self.step(x, p)
            xs.append(x)
            ps.append(p)
        return np.array(xs), np.array(ps)

    def tangent_step(self, x, p, dx, dp):
        """One kick of the points and of tangent vectors (dx, dp) at them."""
        c = 0.5 * self.K * np.cos(x)
        dp = dp + c * dx
        p = p + 0.5 * self.K * np.sin(x)
        x = (x + p) % TWO_PI
        dx = dx + dp
        c = 0.5 * self.K * np.cos(x)
        dp = dp + c * dx
        p = p + 0.5 * self.K * np.sin(x)
        return x, _wrap_p(p), dx, dp

    def lyapunov(self, n=100_000, x=1.0, p=0.3):
        r"""The largest Lyapunov exponent along one orbit of ``n`` kicks
        (renormalizing the tangent vector after each)."""
        dx, dp, total = 1.0, 0.0, 0.0
        for _ in range(n):
            x, p, dx, dp = self.tangent_step(x, p, dx, dp)
            norm = np.hypot(dx, dp)
            total += np.log(norm)
            dx, dp = dx / norm, dp / norm
        return total / n


class QuantumStandardMap:
    r"""The quantum standard map on the torus with $N$ states,
    $\hbar = 2\pi/N$.

    Wavefunctions are arrays of length $N$ on the points $x_j = 2\pi j/N$,
    normalized to $\sum_j|\psi_j|^2 = 1$; their discrete Fourier transform
    holds the amplitudes of the momenta $p = \hbar m$, $m = -N/2, \dots,
    N/2 - 1$.

    Parameters
    ----------
    N : int
        Number of states (even).
    K : float
        Kick strength.
    """

    def __init__(self, N, K):
        if N % 2:
            raise ValueError("N must be even")
        self.N, self.K = int(N), float(K)
        self.hbar = TWO_PI / self.N
        self.x = TWO_PI * np.arange(self.N) / self.N
        self.m = np.fft.fftfreq(self.N, 1.0 / self.N)
        self.p = self.hbar * self.m
        self._kick = np.exp(-0.5j * self.K * np.cos(self.x) / self.hbar)
        self._free = np.exp(-0.5j * self.hbar * self.m**2)

    def step(self, psi, n=1):
        r"""``psi`` after ``n`` kicks (``n < 0`` goes back in time; $U$ is
        symmetric, so $U^{-1}\psi = (U\psi^*)^*$)."""
        psi = np.asarray(psi, dtype=complex)
        if n < 0:
            return np.conj(self.step(np.conj(psi), -n))
        for _ in range(n):
            psi = self._kick * np.fft.ifft(self._free * np.fft.fft(self._kick * psi))
        return psi

    def coherent_state(self, x0, p0):
        r"""The minimum-uncertainty wave packet at $(x_0, p_0)$, of widths
        $\sqrt{\hbar/2}$ in $x$ and $p$, periodized on the torus ($p_0$ is
        rounded to a multiple of $\hbar$)."""
        p0 = self.hbar * np.round(p0 / self.hbar)
        d = (self.x - x0 + np.pi) % TWO_PI - np.pi
        psi = np.exp(-(d**2) / (2 * self.hbar) + 1j * p0 * d / self.hbar)
        return psi / np.linalg.norm(psi)

    def momentum_distribution(self, psi):
        """Probabilities of the momenta ``self.p``."""
        rho = np.abs(np.fft.fft(psi)) ** 2
        return rho / rho.sum()

    def husimi(self, psi, n=None):
        r"""The Husimi function $Q(x, p) = |\langle x, p|\psi\rangle|^2$ on an
        $n \times n$ grid of phase space (default and largest: $N$), normalized
        so that its mean over the torus is one.

        Returns
        -------
        x, p, Q : arrays
            The grid ($x \in [0, 2\pi)$, $p \in [-\pi, \pi)$, sorted) and
            ``Q[i_p, i_x]``.
        """
        N = self.N  # noqa: N806
        n = N if n is None else int(n)
        stride = max(1, N // n)
        x0 = self.x[::stride]
        d = (self.x[None, :] - x0[:, None] + np.pi) % TWO_PI - np.pi
        windows = np.exp(-(d**2) / (2 * self.hbar))  # coherent states centered at each x0, momentum 0
        amps = np.fft.fft(windows * np.asarray(psi)[None, :], axis=1)  # shifting the momentum to p = hbar m
        order = np.argsort(self.p)
        q = (np.abs(amps) ** 2)[:, order][:, ::stride].T
        return x0, self.p[order][::stride], q / q.mean()

    def otoc(self, n_max, psi=None, shift=1, rng=None):
        r"""The out-of-time-order correlator $C(n) = 1 - \mathrm{Re}\langle
        W_n^\dagger V^\dagger W_n V\rangle$ for $n = 0, \dots,$ ``n_max``,
        with $W = e^{i\hat x}$, $W_n = U^{-n}WU^n$, and $V$ the shift by
        ``shift`` grid points, $x \to x - 2\pi\,$``shift``$/N$ (i.e.
        $e^{-i\hat pa/\hbar}$ with $a = \hbar\,$``shift``).

        $\frac12\|[W_n, V]\psi\|^2 = C(n)$: for small $a$ it is
        $\frac{a^2}{2}\langle(\partial x_n/\partial x_0)^2\rangle$, the
        classical growth $\propto e^{2\lambda n}$, until the commutator is
        of order one at the Ehrenfest time. With ``psi=None`` it is the
        infinite-temperature average $\mathrm{Tr}(\dots)/N$, estimated with a
        random state (error $\sim N^{-1/2}$).
        """
        if psi is None:
            rng = np.random.default_rng(rng)
            psi = np.exp(TWO_PI * 1j * rng.random(self.N)) / np.sqrt(self.N)
        w = np.exp(1j * self.x)
        out = []
        for n in range(n_max + 1):
            a = np.roll(psi, shift)  # V psi
            a = self.step(w * self.step(a, n), -n)  # W_n V psi
            a = np.roll(a, -shift)  # V^+
            a = self.step(np.conj(w) * self.step(a, n), -n)  # W_n^+
            out.append(1.0 - np.vdot(psi, a).real)
        return np.array(out)


def classical_otoc(K, hbar, n_max, n_samples=100_000, rng=None):
    r"""The classical counterpart of :meth:`QuantumStandardMap.otoc`,
    $\frac{\hbar^2}{2}\langle(\partial x_n/\partial x_0)^2\rangle$ over
    points spread uniformly on the torus, from the tangent map. It grows
    without bound (at a rate set by a generalized Lyapunov exponent, since
    the average of $e^{2\lambda_\mathrm{local}n}$ is dominated by the
    fastest-stretching orbits)."""
    rng = np.random.default_rng(rng)
    smap = StandardMap(K)
    x, p = rng.random(n_samples) * TWO_PI, (rng.random(n_samples) - 0.5) * TWO_PI
    dx, dp = np.ones(n_samples), np.zeros(n_samples)
    out = [0.5 * hbar**2]
    for _ in range(n_max):
        x, p, dx, dp = smap.tangent_step(x, p, dx, dp)
        out.append(0.5 * hbar**2 * np.mean(dx**2))
    return np.array(out)
