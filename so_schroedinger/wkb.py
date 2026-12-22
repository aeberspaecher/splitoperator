r"""The WKB approximation in 1d: phase integrals, Bohr-Sommerfeld (EBK)
quantization with Maslov indices, WKB and uniform (Airy) eigenfunctions,
barrier transmission and tunneling splittings.

For $\hbar \to 0$ the solutions of $-\frac12\psi'' + V\psi = E\psi$ are
built from the local momentum $p(x) = \sqrt{2(E - V(x))}$,

$$\psi(x) \approx \frac{C}{\sqrt{p(x)}}\cos\Big(\int_a^x p\,\mathrm{d}x' -
\frac\pi4\Big),$$

which breaks down at the turning points $V = E$, where $p = 0$. Matching
across them gives the phase loss of $\pi/2$ at each smooth turning point
and of $\pi$ at a hard wall; their sum in units of $\pi/2$ is the *Maslov
index* $\mu$ of the orbit. The quantization condition is then

$$\oint p\,\mathrm{d}x = 2\pi\Big(n + \frac\mu4\Big),\qquad n = 0, 1, \dots$$

(Bohr-Sommerfeld, or Einstein-Brillouin-Keller in more dimensions). Under a
barrier $p$ is imaginary and $\theta = \int|p|\,\mathrm{d}x$ gives the
tunneling exponent. See Berry and Mount, Rep. Prog. Phys. **35**, 315
(1972); Landau and Lifshitz, *Quantum Mechanics*, §§46-50; and Tannor,
*Introduction to Quantum Mechanics: A Time-Dependent Perspective*, ch. 10.

Units are atomic, $\hbar = m = 1$. The potential is a
:class:`~so_schroedinger.potentials.Potential` (evaluated at $t = 0$, real
part) or a function ``V(x)``. Turning points are found on a fine sample of
the range ``x_range`` and refined with Brent's method; phase integrals use
the substitution $x = c + h\sin\phi$, which removes the square root
singularities at the turning points.
"""

import numpy as np
from scipy.integrate import cumulative_trapezoid, quad
from scipy.optimize import brentq
from scipy.special import airy

__all__ = [
    "turning_points",
    "phase_integral",
    "classical_period",
    "bohr_sommerfeld",
    "wkb_state",
    "transmission",
    "tunneling_splitting",
]


def _V(potential):
    """V(x) as a real, vectorized function."""

    if hasattr(potential, "V"):
        return lambda x: np.real(np.asarray(potential.V(np.asarray(x, dtype=float), 0.0)))
    return lambda x: np.real(np.asarray(potential(np.asarray(x, dtype=float)), dtype=complex))


def turning_points(potential, E, x_range, n_samples=20001):
    r"""The points where $V(x) = E$ in ``x_range = (x_min, x_max)``, in
    increasing order.

    Roots closer together than the sample spacing $(x_\max - x_\min)/
    n_\mathrm{samples}$ can be missed (e.g. just below the top of a
    barrier)."""

    V = _V(potential)
    x = np.linspace(*x_range, int(n_samples))
    f = V(x) - E
    roots = []
    for i in np.flatnonzero(np.sign(f[:-1]) * np.sign(f[1:]) < 0):
        roots.append(brentq(lambda y: float(V(y)) - E, x[i], x[i + 1], xtol=1e-13, rtol=1e-13))
    roots.extend(x[f == 0])
    return np.sort(np.array(roots))


def phase_integral(potential, E, a, b):
    r"""$\int_a^b \sqrt{2|E - V(x)|}\,\mathrm{d}x$: the action $\int p\,
    \mathrm{d}x$ across a classically allowed interval, or the tunneling
    exponent $\theta = \int|p|\,\mathrm{d}x$ under a barrier, between two
    turning points (or a turning point and a wall)."""

    V = _V(potential)
    c, h = (a + b) / 2, (b - a) / 2
    value, _ = quad(
        lambda phi: np.sqrt(2 * abs(E - float(V(c + h * np.sin(phi))))) * h * np.cos(phi),
        -np.pi / 2,
        np.pi / 2,
        limit=200,
        epsabs=1e-13,
        epsrel=1e-12,
    )
    return value


def classical_period(potential, E, a, b):
    r"""The period $T = 2\int_a^b \mathrm{d}x/p$ of the classical orbit
    between the turning points $a$ and $b$ (or $dI/dE$ with the action
    $I = \oint p\,\mathrm{d}x/2\pi$, times $2\pi$)."""

    V = _V(potential)
    c, h = (a + b) / 2, (b - a) / 2

    def integrand(phi):
        p = np.sqrt(2 * max(E - float(V(c + h * np.sin(phi))), 0.0))
        if p == 0.0:  # at a smooth turning point the ratio stays finite; use the neighbour
            phi = phi * (1 - 1e-9)
            p = np.sqrt(2 * max(E - float(V(c + h * np.sin(phi))), 1e-300))
        return h * np.cos(phi) / p

    value, _ = quad(integrand, -np.pi / 2, np.pi / 2, limit=200, epsabs=1e-12, epsrel=1e-10)
    return 2 * value


def _well(potential, E, x_range, walls):
    """Left and right ends of the allowed region at energy E, and the
    Maslov index of the orbit between them."""

    V = _V(potential)
    roots = turning_points(potential, E, x_range)
    left = x_range[0] if walls[0] else (roots[0] if len(roots) else np.nan)
    right = x_range[1] if walls[1] else (roots[-1] if len(roots) else np.nan)
    if walls[0] and walls[1] and len(roots):
        raise ValueError("with walls on both sides, V must stay below E in x_range")
    if not (left < right) or V(0.5 * (left + right)) > E:
        raise ValueError(f"no single allowed interval at E = {E} in {x_range}")
    inner = roots[(roots > left) & (roots < right)]
    if np.any(V(0.5 * (np.concatenate(([left], inner)) + np.concatenate((inner, [right])))) > E):
        raise ValueError(f"a barrier divides the allowed region at E = {E} in {x_range}")
    mu = (2 if walls[0] else 1) + (2 if walls[1] else 1)
    return left, right, mu


def bohr_sommerfeld(potential, n_levels, x_range, walls=(False, False), maslov=None):
    r"""Semiclassical energy levels of a single well from

    $$2\int_a^b p\,\mathrm{d}x = 2\pi\Big(n + \frac\mu4\Big),\qquad n = 0,
    \dots, n_\mathrm{levels} - 1.$$

    Parameters
    ----------
    potential : Potential or callable
        The potential; it must have one classically allowed interval at
        each energy in ``x_range``.
    n_levels : int
        Number of levels.
    x_range : tuple of float
        ``(x_min, x_max)``, enclosing all turning points; with ``walls``,
        the positions of the walls.
    walls : tuple of bool, optional
        Hard (infinite) walls at ``x_min`` and/or ``x_max`` instead of smooth
        turning points.
    maslov : int, optional
        The Maslov index $\mu$. By default it is counted: 1 for each smooth
        turning point and 2 for each wall, so $\mu = 2$ for a smooth well
        ($n + \frac12$), 3 for a wall and a smooth side, and 4 for a box.
        Pass another value to see what a wrong count does.

    Returns
    -------
    energies : array
        $E_0 < E_1 < \dots$
    """

    V = _V(potential)
    x = np.linspace(*x_range, 20001)
    E_min = float(np.min(V(x)))
    E_lo, levels = E_min + 1e-12 * max(1.0, abs(E_min)), []

    def mismatch(E, n):
        a, b, mu = _well(potential, E, x_range, walls)
        mu = mu if maslov is None else maslov
        return 2 * phase_integral(potential, E, a, b) - 2 * np.pi * (n + mu / 4)

    for n in range(int(n_levels)):
        step = max(1e-6, 0.25 * (levels[-1] - levels[-2]) if len(levels) > 1 else 0.1 * max(1.0, abs(E_min)))
        lo, hi = E_lo, E_lo + step
        while True:  # bracket the level, backing off where the energy leaves the well
            try:
                if mismatch(hi, n) >= 0:
                    break
                lo, hi = hi, hi + step
                step *= 1.5
            except ValueError as err:
                step /= 4
                hi = lo + step
                if step < 1e-12 * max(1.0, abs(lo)):
                    raise ValueError(f"level {n} lies beyond the single well in {x_range}") from err
        while mismatch(lo, n) > 0 and lo > E_min:  # a wrong (negative) Maslov index can push E_0 down
            lo = E_min + (lo - E_min) / 2
        E = brentq(mismatch, lo, hi, args=(n,), xtol=1e-13, rtol=1e-13)
        levels.append(E)
        E_lo = E
    return np.array(levels)


def _zeta(potential, E, x, tp, side):
    r"""Langer's variable: $\frac23\zeta^{3/2} = |\int_x^{tp} p|$ with
    $\zeta > 0$ on the allowed side of the turning point ``tp``, which lies
    to the ``side`` ('left' or 'right') of the well."""

    V = _V(potential)
    lo, hi = min(np.min(x), tp), max(np.max(x), tp)
    fine = np.union1d(np.linspace(lo, hi, 40001), [tp])
    integral = cumulative_trapezoid(np.sqrt(2 * np.abs(E - V(fine))), fine, initial=0.0)
    integral -= integral[np.searchsorted(fine, tp)]
    s = np.interp(x, fine, integral)  # int_tp^x |p|
    allowed = (x > tp) if side == "left" else (x < tp)
    return np.where(allowed, 1, -1) * (1.5 * np.abs(s)) ** (2 / 3)


def wkb_state(potential, E, x, x_range, uniform=True):
    r"""The WKB eigenfunction at energy $E$ of a smooth single well, on the
    points ``x``, normalized on them.

    With ``uniform=False`` it is the primitive WKB form,
    $\cos(\int_a^x p - \pi/4)/\sqrt p$ inside and
    $e^{-\int|p|}/2\sqrt{|p|}$ outside, which diverges at the turning
    points. With ``uniform=True`` it is Langer's uniform approximation
    $(\zeta/p^2)^{1/4}\mathrm{Ai}(-\zeta)$, with
    $\frac23\zeta^{3/2} = \int p$ from the nearer turning point, which is
    finite everywhere and reduces to the primitive form away from them.
    The two halves are joined at the middle of the well with the sign
    $(-1)^n$ of a Bohr-Sommerfeld level, so $E$ should be one, e.g. from
    :func:`bohr_sommerfeld`; elsewhere they do not match.

    Parameters
    ----------
    potential : Potential or callable
    E : float
        Energy.
    x : array
        Positions, e.g. ``grid.x_vals``.
    x_range : tuple of float
        Range that encloses both turning points.
    uniform : bool, optional
        Uniform (Airy) or primitive WKB form.

    Returns
    -------
    psi : array
        Real wavefunction, positive near the left turning point.
    """

    V = _V(potential)
    x = np.asarray(x, dtype=float)
    a, b, _ = _well(potential, E, x_range, (False, False))
    n = int(np.round(phase_integral(potential, E, a, b) / np.pi - 0.5))
    middle = 0.5 * (a + b)
    psi = np.zeros_like(x)
    for tp, side, sign, part in ((a, "left", 1.0, x <= middle), (b, "right", (-1.0) ** n, x > middle)):
        zeta = _zeta(potential, E, x[part], tp, side)
        p2 = 2 * np.abs(E - V(x[part]))
        if uniform:
            ai = airy(-zeta)[0]
            ratio = np.where(p2 > 0, np.abs(zeta) / np.where(p2 > 0, p2, 1), 0.0)
            near = np.abs(x[part] - tp) < 1e-9
            if np.any(near):  # zeta/p^2 -> (2|V'|)^(-2/3) at the turning point
                h = 1e-5 * max(1.0, abs(b - a))
                slope = abs(float(V(tp + h)) - float(V(tp - h))) / (2 * h)
                ratio = np.where(near, (2 * slope) ** (-2 / 3), ratio)
            psi[part] = sign * np.sqrt(np.pi) * ratio**0.25 * ai
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                phase = 2 / 3 * np.abs(zeta) ** 1.5
                inside = np.cos(phase - np.pi / 4) / p2**0.25
                outside = 0.5 * np.exp(-phase) / p2**0.25
            psi[part] = sign * np.where(zeta > 0, inside, outside)
    dx = np.gradient(x)
    finite = np.isfinite(psi)
    norm = np.sqrt(np.sum(psi[finite] ** 2 * dx[finite]))
    if not uniform:  # scale it to the normalized uniform form, since it diverges itself
        return _match(psi, wkb_state(potential, E, x, x_range, uniform=True), x, a, b)
    return psi / norm


def _match(primitive, uniform, x, a, b):
    """Scale the primitive form so that it agrees with the (normalized)
    uniform form in the middle of the well."""

    middle = np.abs(x - 0.5 * (a + b)) < 0.25 * (b - a)
    good = middle & np.isfinite(primitive)
    scale = np.sum(primitive[good] * uniform[good]) / np.sum(primitive[good] ** 2)
    return primitive * scale


def transmission(potential, E, x_range, kind="kemble"):
    r"""WKB transmission probability through a single barrier.

    With the tunneling exponent $\theta = \int_a^b|p|\,\mathrm{d}x$ between
    the two turning points under the barrier,

    - ``kind="gamow"``: $T = e^{-2\theta}$, the leading order, good for
      thick barriers;
    - ``kind="kemble"``: $T = 1/(1 + e^{2\theta})$ (Kemble, Phys. Rev.
      **48**, 549 (1935)), which is exact for a parabolic barrier and also
      covers energies near and above the top. There $\theta$ is continued
      with the parabolic approximation $\theta = \pi(V_\max - E)/\omega_b$,
      $\omega_b = \sqrt{-V''(x_\max)}$, so $T = \frac12$ at the top.

    ``x_range`` must contain the whole barrier and only it.
    """

    V = _V(potential)
    x = np.linspace(*x_range, 20001)
    v = V(x)
    i_max = int(np.argmax(v))
    E = np.atleast_1d(np.asarray(E, dtype=float))
    theta = np.empty_like(E)
    h = 1e-4 * (x_range[1] - x_range[0])
    x_top = x[i_max]
    v_top = float(V(x_top))
    omega_b = np.sqrt(max(-(float(V(x_top + h)) - 2 * v_top + float(V(x_top - h))) / h**2, 1e-300))
    for i, e in enumerate(E):
        roots = turning_points(potential, e, x_range)
        if e < v_top and len(roots) >= 2:
            left, right = roots[roots < x_top], roots[roots > x_top]
            theta[i] = phase_integral(potential, e, left[-1], right[0])
        else:
            theta[i] = np.pi * (v_top - e) / omega_b
    if kind == "gamow":
        T = np.where(E < v_top, np.exp(-2 * np.maximum(theta, 0)), 1.0)
    elif kind == "kemble":
        T = 1 / (1 + np.exp(np.clip(2 * theta, -700, 700)))
    else:
        raise ValueError("kind must be 'gamow' or 'kemble'")
    return T if T.size > 1 else float(T[0])


def tunneling_splitting(potential, E, x_range, garg=False):
    r"""The WKB tunneling splitting of a doublet at energy $E$ in a
    symmetric double well,

    $$\Delta E = \frac{\omega}{\pi}\,e^{-\theta},\qquad
    \theta = \int_{-b}^{b}|p|\,\mathrm{d}x,$$

    with $\omega = 2\pi/T$ the classical frequency in one well and $\theta$
    the tunneling exponent between the inner turning points $\pm b$ (Landau
    and Lifshitz, *Quantum Mechanics*, §50). The formula assumes $n \gg 1$;
    for the lowest doublets ``garg=True`` multiplies it by
    $g_n = \sqrt{2\pi}\,(n + \frac12)^{n + 1/2}e^{-(n + 1/2)}/n!$ (Garg, Am.
    J. Phys. **68**, 430 (2000)), $g_0 = \sqrt{\pi/e} \approx 1.075$, with
    $n$ from the action in one well.

    ``x_range`` must enclose both wells; $E$ must lie below the barrier
    top, with four turning points.
    """

    roots = turning_points(potential, E, x_range)
    if len(roots) != 4:
        raise ValueError(f"expected four turning points at E = {E}, found {len(roots)}")
    period = classical_period(potential, E, roots[0], roots[1])
    theta = phase_integral(potential, E, roots[1], roots[2])
    split = 2 / period * np.exp(-theta)  # omega/pi = 2/T
    if garg:
        n = max(int(np.round(phase_integral(potential, E, roots[0], roots[1]) / np.pi - 0.5)), 0)
        m = n + 0.5
        from math import lgamma

        split *= np.exp(0.5 * np.log(2 * np.pi) + m * np.log(m) - m - lgamma(n + 1))
    return split
