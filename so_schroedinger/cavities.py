r"""Dielectric microcavities: resonances, modes and emission from the
boundary element method, and ray dynamics with Fresnel's laws.

A thin dielectric disk of refractive index $n$ confines light by total
internal reflection. For TM polarization (electric field perpendicular to
the plane) the field obeys the Helmholtz equation
$(\nabla^2 + n^2(\mathbf r)k^2)\,\psi = 0$, with $\psi$ and its normal
derivative continuous across the boundary and outgoing waves at infinity
(for TE, $\partial_\nu\psi/n^2$ is continuous instead). Resonances are the
complex $k$ where a solution exists; $\mathrm{Im}\,k < 0$ is the decay
rate of the field and $Q = -\mathrm{Re}\,k/(2\,\mathrm{Im}\,k)$.

Boundary integral equations
    Green's theorem inside (wave number $nk$) and outside ($k$) turns the
    problem into two equations on the boundary for $u = \psi$ and
    $\varphi = \partial_\nu\psi$ (Wiersig, J. Opt. A **5**, 53 (2003)):

    $$(I - K_k)\,u + S_k\,\varphi = 0, \qquad
    (I + K_{nk})\,u - \eta\,S_{nk}\,\varphi = 0,$$

    with the single and double layer operators
    $S_k\varphi(x) = 2\int G_k(x, y)\,\varphi(y)\,ds(y)$ and
    $K_k u(x) = 2\int \partial_{\nu(y)} G_k(x, y)\,u(y)\,ds(y)$,
    $G_k = \frac{i}{4}H^{(1)}_0(k|x - y|)$, and $\eta = 1$ (TM) or $n^2$
    (TE). Resonances are the zeros of the determinant of the discretized
    system.

Discretization
    On a smooth closed curve $x(t)$, $0 \le t < 2\pi$, the kernels have a
    logarithmic singularity. Kress's quadrature splits it off,
    $M(t, \tau) = M_1(t, \tau)\ln(4\sin^2\frac{t - \tau}{2}) + M_2(t, \tau)$,
    and integrates the logarithm exactly against trigonometric
    interpolants of the rest (Kress, Math. Comput. Modelling **15**, 229
    (1991); Colton and Kress, *Inverse Acoustic and Electromagnetic
    Scattering Theory*, sec. 3.5). The error falls exponentially with the
    number of points: about five points per wavelength inside give eight
    digits. Curves symmetric under $y \to -y$ split into even and odd
    modes, which halves the matrix.

Rays and Fresnel's laws
    In the ray picture light bounces inside the cavity; at each reflection
    with angle of incidence $\chi$ the fraction
    $R(\chi) = \sin^2(\chi - \chi_t)/\sin^2(\chi + \chi_t)$ (TM,
    $\sin\chi_t = n\sin\chi$) stays inside, and all of it for
    $\sin\chi > 1/n$. :func:`fresnel_repeller` weights the trapped set of
    the bounce map by these reflectivities, a multifractal whose
    dimensions predict the exponent of the fractal Weyl law (Wiersig and
    Main, Phys. Rev. E **77**, 036205 (2008)).
    :func:`fresnel_rays` follows rays with this splitting in time, for
    animations and decay curves.

Lengths are in units of the curve's size parameter (for the limaçon
$\rho = R(1 + \varepsilon\cos\varphi)$, of $R$), so $k$ means $kR$.
"""

import numpy as np
from scipy.special import hankel1, jv

from .disks import analytic_zeros, rational_poles
from .nep import Ellipse, general_nep

__all__ = [
    "Curve",
    "DielectricCavity",
    "fresnel_reflectivity",
    "fresnel_repeller",
    "ray_far_field",
    "fresnel_rays",
    "RaySplitting",
    "box_dimensions",
    "stored_resonances",
]

EULER = 0.5772156649015329


def _asymptotic_coefficients(nu, n_terms=26):
    a = [1.0]
    for k in range(1, n_terms + 1):
        a.append(a[-1] * (4 * nu * nu - (2 * k - 1) ** 2) / (8 * k))
    return np.array(a)


_ASYMPTOTIC = (_asymptotic_coefficients(0), _asymptotic_coefficients(1))
_Z_ASYMPTOTIC = 12.0  # |z| above which Hankel's expansion is used (error ~ 1e-11)


def _bessel01(z):
    r"""$H^{(1)}_0, H^{(1)}_1, J_0, J_1$ at complex ``z`` (1d array, small
    imaginary parts). For $|z| \ge 12$ from Hankel's asymptotic expansion
    with 24 terms (relative error below $10^{-11}$, three times faster
    than scipy's Amos routines), else from scipy."""

    out = [np.empty(z.shape, complex) for _ in range(4)]
    big = np.abs(z) >= _Z_ASYMPTOTIC
    small = ~big
    if small.any():
        zs = z[small]
        out[0][small], out[1][small] = hankel1(0, zs), hankel1(1, zs)
        out[2][small], out[3][small] = jv(0, zs), jv(1, zs)
    if big.any():
        zb = z[big]
        w = 1 / zb
        w2 = -(w * w)
        root = np.sqrt(2 / (np.pi * zb))
        for nu, a in enumerate(_ASYMPTOTIC):
            P = np.zeros_like(zb)
            Q = np.zeros_like(zb)
            for k in range(12, -1, -1):
                P = P * w2 + a[2 * k]
                Q = Q * w2 + a[2 * k + 1]
            Q = Q * w
            om = zb - (nu / 2 + 0.25) * np.pi
            out[nu][big] = root * np.exp(1j * om) * (P + 1j * Q)
            out[2 + nu][big] = root * (P * np.cos(om) - Q * np.sin(om))
    return out


class Curve:
    r"""A smooth closed curve $x(t)$, $0 \le t < 2\pi$, counterclockwise.

    ``func(t)`` returns the points, first and second derivatives, each of
    shape ``(2,) + t.shape``. ``symmetric`` declares the mirror symmetry
    $x(-t) = (x_1(t), -x_2(t))$, which :class:`DielectricCavity` uses to
    separate even and odd modes.
    """

    def __init__(self, func, symmetric=False, name="curve"):
        self.func = func
        self.symmetric = bool(symmetric)
        self.name = name

    def __call__(self, t):
        return self.func(np.asarray(t, dtype=float))

    @classmethod
    def polar(cls, rho, drho, ddrho, symmetric=False, name="polar curve"):
        r"""The curve $\rho(\varphi)(\cos\varphi, \sin\varphi)$, from
        $\rho$ and its first two derivatives (vectorized callables);
        ``symmetric`` if $\rho$ is even."""

        def func(t):
            r, dr, ddr = rho(t), drho(t), ddrho(t)
            c, s = np.cos(t), np.sin(t)
            x = np.stack([r * c, r * s])
            dx = np.stack([dr * c - r * s, dr * s + r * c])
            ddx = np.stack([ddr * c - 2 * dr * s - r * c, ddr * s + 2 * dr * c - r * s])
            return x, dx, ddx

        return cls(func, symmetric, name)

    @classmethod
    def circle(cls, a=1.0):
        """A circle of radius ``a`` around the origin."""
        a = float(a)
        zero = np.zeros_like
        return cls.polar(lambda t: a + zero(t), zero, zero, True, f"circle a={a:g}")

    @classmethod
    def limacon(cls, eps, R=1.0):
        r"""Pascal's limaçon $\rho = R(1 + \varepsilon\cos\varphi)$, convex
        for $\varepsilon \le 1/2$."""
        eps, R = float(eps), float(R)
        return cls.polar(
            lambda t: R * (1 + eps * np.cos(t)),
            lambda t: -R * eps * np.sin(t),
            lambda t: -R * eps * np.cos(t),
            True,
            f"limaçon eps={eps:g}",
        )

    @classmethod
    def ellipse(cls, a, b):
        """An ellipse with half axes ``a`` along x and ``b`` along y."""
        a, b = float(a), float(b)

        def func(t):
            c, s = np.cos(t), np.sin(t)
            return np.stack([a * c, b * s]), np.stack([-a * s, b * c]), np.stack([-a * c, -b * s])

        return cls(func, True, f"ellipse a={a:g} b={b:g}")

    # -- geometry -------------------------------------------------------------

    def length(self, n=2048):
        """The perimeter (trapezoidal rule, spectrally accurate)."""
        _, dx, _ = self(2 * np.pi * np.arange(n) / n)
        return 2 * np.pi * np.mean(np.hypot(*dx))

    def area(self, n=2048):
        """The enclosed area."""
        x, dx, _ = self(2 * np.pi * np.arange(n) / n)
        return np.pi * np.mean(x[0] * dx[1] - x[1] * dx[0])

    def arclength(self, t, n=2048):
        r"""Arclength $s(t)$ from $t = 0$, from the Fourier series of the
        speed $|x'(t)|$."""
        tt = 2 * np.pi * np.arange(n) / n
        speed = np.hypot(*self(tt)[1])
        c = np.fft.rfft(speed) / n
        m = np.arange(1, len(c))
        t = np.asarray(t, dtype=float)
        tm = t[..., None] * m
        # integral of c0 + 2 Re sum c_m e^{imt}
        return c[0].real * t + 2 * np.sum((c[1:] * (np.exp(1j * tm) - 1) / (1j * m)).real, axis=-1)

    def inside(self, x, y, n=1024):
        """True for points inside the curve (winding number)."""
        bx, _, _ = self(2 * np.pi * np.arange(n) / n)
        z = np.asarray(x) + 1j * np.asarray(y)
        b = bx[0] + 1j * bx[1]
        ang = np.angle((b[1:, None] - z.ravel()) / (b[:-1, None] - z.ravel())).sum(0)
        ang += np.angle((b[0] - z.ravel()) / (b[-1] - z.ravel()))
        return (np.abs(ang) > np.pi).reshape(np.shape(z))

    # -- rays -----------------------------------------------------------------

    def bounce(self, t, p, iterations=60):
        r"""The bounce map in Birkhoff-like coordinates: a ray leaves the
        boundary point $x(t)$ with tangential momentum $p = \sin\chi$
        ($\chi$ the angle to the inward normal, positive counterclockwise)
        and hits it again at $t'$ with $p'$. Vectorized; for convex curves.
        """

        t, p = np.broadcast_arrays(np.asarray(t, dtype=float), np.asarray(p, dtype=float))
        x0, dx0, _ = self(t)
        tau = dx0 / np.hypot(*dx0)
        nu = np.stack([tau[1], -tau[0]])  # outward normal
        cos = np.sqrt(np.clip(1 - p**2, 0, None))
        d = -cos * nu + p * tau

        def g(u):
            x = self(t + u)[0]
            return (x[0] - x0[0]) * d[1] - (x[1] - x0[1]) * d[0]

        # g > 0 just after t and < 0 just before t + 2 pi: bisect for the exit
        lo = np.full(t.shape, 1e-12)
        hi = np.full(t.shape, 2 * np.pi - 1e-12)
        for _ in range(iterations):
            mid = 0.5 * (lo + hi)
            pos = g(mid) > 0
            lo = np.where(pos, mid, lo)
            hi = np.where(pos, hi, mid)
        t1 = (t + 0.5 * (lo + hi)) % (2 * np.pi)
        _, dx1, _ = self(t1)
        tau1 = dx1 / np.hypot(*dx1)
        p1 = d[0] * tau1[0] + d[1] * tau1[1]
        return t1, p1


def fresnel_reflectivity(p, index, polarization="TM"):
    r"""Reflectivity at a boundary hit with $\sin\chi = p$ from inside:
    1 for $|p| \ge 1/n$, else Fresnel's
    $\sin^2(\chi - \chi_t)/\sin^2(\chi + \chi_t)$ (TM) or
    $\tan^2(\chi - \chi_t)/\tan^2(\chi + \chi_t)$ (TE)."""

    p = np.abs(np.asarray(p, dtype=float))
    out = np.ones_like(p)
    leak = p < 1 / index
    chi = np.arcsin(p[leak])
    chi_t = np.arcsin(index * p[leak])
    with np.errstate(divide="ignore", invalid="ignore"):
        if polarization == "TM":
            r = (np.sin(chi - chi_t) / np.sin(chi + chi_t)) ** 2
        else:
            r = (np.tan(chi - chi_t) / np.tan(chi + chi_t)) ** 2
    # normal incidence: ((n - 1)/(n + 1))^2
    out[leak] = np.where(np.isfinite(r), r, ((index - 1) / (index + 1)) ** 2)
    return out


def fresnel_repeller(
    curve, index, n_boxes=256, per_box=4, n_bounces=12, polarization="TM", weighting="fresnel", rng=None
):
    r"""The Fresnel-weighted repeller of a dielectric cavity on the surface
    of section $(s/L, p)$, $s$ the arclength and $L$ the perimeter.

    Rays start at ``per_box`` random points in each of ``n_boxes``
    $\times$ ``n_boxes`` cells of $[0, 1) \times [-1, 1)$ and are followed
    ``n_bounces`` bounces forward and backward (the backward map is the
    forward one with $p \to -p$); their intensity is multiplied by the
    reflectivity at every hit (``weighting="fresnel"``), or set to zero at
    the first hit with $|p| < 1/n$ (``weighting="escape"``: the
    conventional repeller of rays that never leave). The weight of a cell is the mean of forward
    times backward intensity (Wiersig and Main 2008 use the sum; both give
    the same scaling). Returns the normalized weights, shape
    ``(n_boxes, n_boxes)``, indexed ``[i_p, i_s]``.
    """

    rng = np.random.default_rng(rng)
    L = curve.length()
    # invert s(t) on a fine grid
    tt = np.linspace(0, 2 * np.pi, 4097)
    ss = curve.arclength(tt) / L
    i_s, i_p = np.meshgrid(np.arange(n_boxes), np.arange(n_boxes))
    s = (i_s[..., None] + rng.random((n_boxes, n_boxes, per_box))) / n_boxes
    p = -1 + 2 * (i_p[..., None] + rng.random((n_boxes, n_boxes, per_box))) / n_boxes
    t = np.interp(s, ss, tt)
    weights = np.ones_like(s)
    for direction in (1, -1):
        tc, pc = t.ravel(), direction * p.ravel()
        intensity = np.ones_like(tc)
        for _ in range(n_bounces):
            tc, pc = curve.bounce(tc, pc)
            if weighting == "fresnel":
                intensity *= fresnel_reflectivity(pc, index, polarization)
            else:
                intensity *= np.abs(pc) >= 1 / index
        weights *= intensity.reshape(s.shape)
    w = weights.mean(axis=-1)
    return w / w.sum()


def ray_far_field(curve, index, n_rays=100_000, n_bounces=60, skip=10, n_bins=360, polarization="TM", rng=None):
    r"""Far-field emission of the ray model: the histogram of the
    directions $\theta$ of the light refracted out of the cavity.

    ``n_rays`` rays start uniformly on the surface of section. At every
    hit with $|p| < 1/n$ the fraction $1 - R$ of the ray's intensity leaves
    in the direction given by Snell's law, and $R$ stays. Emission after
    the first ``skip`` bounces only is counted, when the intensity left
    inside is concentrated near the unstable manifold of the repeller,
    which shapes the far field of long-lived modes (Schwefel et al., J. Opt.
    Soc. Am. B **21**, 923 (2004); Wiersig and Hentschel 2008). Returns bin
    centers in $(-\pi, \pi]$ and the normalized intensity (maximum 1)."""

    rng = np.random.default_rng(rng)
    t = rng.random(n_rays) * 2 * np.pi
    p = rng.uniform(-1, 1, n_rays)
    intensity = np.ones(n_rays)
    hist = np.zeros(n_bins)
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    for bounce in range(n_bounces):
        t, p = curve.bounce(t, p)
        r = fresnel_reflectivity(p, index, polarization)
        if bounce >= skip:
            leak = np.abs(p) < 1 / index
            _, dx, _ = curve(t[leak])
            tau = dx / np.hypot(*dx)
            nu = np.stack([tau[1], -tau[0]])
            sin_t = index * p[leak]
            d = np.sqrt(1 - sin_t**2) * nu + sin_t * tau
            theta = np.arctan2(d[1], d[0])
            hist += np.histogram(theta, edges, weights=intensity[leak] * (1 - r[leak]))[0]
        intensity *= r
    centers = 0.5 * (edges[1:] + edges[:-1])
    return centers, hist / hist.max()


class RaySplitting:
    r"""Rays in a dielectric cavity followed in time, split at every hit by
    Fresnel's laws: the result of :func:`fresnel_rays`.

    Attributes
    ----------
    times : array, shape (n_frames,)
        The frame times.
    x, y : arrays, shape (n_frames, n_rays)
        Positions of the rays inside the cavity at the frame times (NaN
        once a ray has been dropped).
    weight : array, shape (n_frames, n_rays)
        Intensity each ray still carries inside (0 once dropped). The rays
        start with weight ``1/n_rays`` each.
    s, p : arrays, shape (n_frames, n_rays)
        Birkhoff coordinates of each ray's last hit: arclength $s/L$ from
        $t = 0$ in $[0, 1)$ and $p = \sin\chi$ (NaN before the first hit).
    emission : array, shape (5, n_emitted)
        The refracted rays, one column per hit with $|p| < 1/n$: time,
        $x$, $y$, direction $\theta$ and intensity.
    speeds : tuple of float
        Ray speeds inside and outside.
    """

    def __init__(self, times, x, y, weight, s, p, emission, speeds):
        self.times, self.x, self.y, self.weight, self.s, self.p = times, x, y, weight, s, p
        self.emission = emission
        self.speeds = speeds

    @property
    def inside(self):
        """Total intensity inside at the frame times."""
        return self.weight.sum(axis=1)

    def emitted(self, t, max_age=np.inf):
        """Positions and intensities of the refracted rays at time ``t``:
        those that left at most ``max_age`` before. Returns ``x, y, w``."""
        t_e, x, y, theta, w = self.emission
        sel = (t_e <= t) & (t_e > t - max_age)
        age = self.speeds[1] * (t - t_e[sel])
        return x[sel] + age * np.cos(theta[sel]), y[sel] + age * np.sin(theta[sel]), w[sel]

    def far_field(self, t_min=0.0, t_max=np.inf, n_bins=360):
        r"""Histogram of the emission directions $\theta$ of the rays that
        left between ``t_min`` and ``t_max``. Returns bin centers in
        $(-\pi, \pi]$ and the emitted intensity per bin."""
        t_e, _, _, theta, w = self.emission
        sel = (t_e >= t_min) & (t_e < t_max)
        edges = np.linspace(-np.pi, np.pi, n_bins + 1)
        return 0.5 * (edges[1:] + edges[:-1]), np.histogram(theta[sel], edges, weights=w[sel])[0]


def _first_hit(curve, x, y, theta, n_table=2048, iterations=50):
    """Curve parameter t of the first wall hit of rays from inside points."""
    d = np.stack([np.cos(theta), np.sin(theta)])
    tt = 2 * np.pi * np.arange(n_table + 1) / n_table
    b = curve(tt)[0]
    rel = b[:, :, None] - np.stack([x, y])[:, None, :]  # (2, n_table + 1, n_rays)
    g = d[0] * rel[1] - d[1] * rel[0]
    ahead = d[0] * rel[0] + d[1] * rel[1] > 0
    # the line crosses the curve where g changes sign; keep the crossing ahead (the curve runs
    # counterclockwise, so g goes from negative to positive there)
    cross = (g[:-1] <= 0) & (g[1:] > 0) & ahead[:-1]
    i = np.argmax(cross, axis=0)
    lo, hi = tt[i], tt[i + 1]

    def g_of(t):
        p = curve(t)[0]
        return d[0] * (p[1] - y) - d[1] * (p[0] - x)

    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        pos = g_of(mid) > 0
        hi = np.where(pos, mid, hi)
        lo = np.where(pos, lo, mid)
    return 0.5 * (lo + hi)


def fresnel_rays(curve, index, x, y, theta, times, speeds=None, polarization="TM", min_weight=1e-6):
    r"""Follow rays in a dielectric cavity in time, splitting them at every
    hit by Fresnel's laws.

    The rays start at the points ``(x, y)`` inside a convex ``curve``,
    in the directions ``theta``, each with intensity ``1/n_rays``. At a
    hit with $|p| = |\sin\chi| < 1/n$ the fraction $R(\chi)$
    (:func:`fresnel_reflectivity`) is reflected and $1 - R$ leaves in the
    direction given by Snell's law; at larger $|p|$ the ray is totally
    reflected. This is the time-resolved version of
    :func:`ray_far_field`: it gives the rays inside at the frame
    ``times`` and every refracted ray with the time it left, which suits
    animations and decay curves.

    Parameters
    ----------
    curve : Curve
        A convex curve.
    index : float
        Refractive index inside.
    x, y, theta : arrays
        Starting points (inside the curve) and directions.
    times : array
        Increasing frame times, from 0.
    speeds : tuple of float, optional
        Ray speeds inside and outside; defaults to light, ``(1/index, 1)``.
        For the Schrödinger picture of a cavity (a well of depth
        $(n^2 - 1)E$, see
        :meth:`~so_schroedinger.potentials.LimaconPotential2d.dielectric`)
        rays move with the group velocity $p$: ``(n*k, k)``, faster inside.
    polarization : {"TM", "TE"}, optional
    min_weight : float, optional
        Rays are dropped once their intensity falls below ``min_weight``
        times their initial one, and refracted rays weaker than that are
        not kept.

    Returns
    -------
    RaySplitting
    """

    v_in, v_out = (1 / index, 1.0) if speeds is None else (float(speeds[0]), float(speeds[1]))
    x, y, theta = (np.asarray(a, dtype=float).ravel() for a in np.broadcast_arrays(x, y, theta))
    times = np.asarray(times, dtype=float)
    n_rays, n_frames = len(x), len(times)
    L = curve.length()
    t_table = np.linspace(0, 2 * np.pi, 4097)
    s_table = curve.arclength(t_table) / L
    w0 = 1.0 / n_rays
    out = {key: np.full((n_frames, n_rays), np.nan) for key in ("x", "y", "s", "p")}
    weight = np.zeros((n_frames, n_rays))
    emission = []

    def record(t_a, t_b, xa, ya, xb, yb, w, s, p):
        # frames with t_a <= t_f < t_b see the ray on the segment from a to b
        i0, i1 = np.searchsorted(times, t_a), np.searchsorted(times, t_b)
        for j in range(int(np.max(i1 - i0, initial=0))):
            rays = np.flatnonzero(i0 + j < i1)
            f = i0[rays] + j
            frac = (times[f] - t_a[rays]) / (t_b[rays] - t_a[rays])
            out["x"][f, rays] = xa[rays] + frac * (xb[rays] - xa[rays])
            out["y"][f, rays] = ya[rays] + frac * (yb[rays] - ya[rays])
            out["s"][f, rays], out["p"][f, rays] = s[rays], p[rays]
            weight[f, rays] = w[rays]

    t_par = _first_hit(curve, x, y, theta)
    xb = curve(t_par)[0]
    t_now = np.zeros(n_rays)
    t_hit = np.hypot(xb[0] - x, xb[1] - y) / v_in
    w = np.full(n_rays, w0)
    nan = np.full(n_rays, np.nan)
    record(t_now, t_hit, x, y, xb[0], xb[1], w, nan, nan)
    _, dx, _ = curve(t_par)
    tau = dx / np.hypot(*dx)
    p = np.cos(theta) * tau[0] + np.sin(theta) * tau[1]
    alive = np.arange(n_rays)
    t_now, xa = t_hit, xb
    t_max = times[-1]
    while len(alive):
        # the hit at t_now, at the curve parameter t_par with p: split it
        r = fresnel_reflectivity(p, index, polarization)
        leak = (np.abs(p) < 1 / index) & (w * (1 - r) > min_weight * w0)
        if leak.any():
            _, dx, _ = curve(t_par[leak])
            tau = dx / np.hypot(*dx)
            nu = np.stack([tau[1], -tau[0]])
            sin_t = index * p[leak]
            d = np.sqrt(1 - sin_t**2) * nu + sin_t * tau
            emission.append(
                np.stack([t_now[leak], xa[0][leak], xa[1][leak], np.arctan2(d[1], d[0]), (w * (1 - r))[leak]])
            )
        w = w * r
        keep = (t_now <= t_max) & (w > min_weight * w0)
        alive, t_par, p, w, t_now, xa = alive[keep], t_par[keep], p[keep], w[keep], t_now[keep], xa[:, keep]
        if not len(alive):
            break
        s = np.interp(t_par % (2 * np.pi), t_table, s_table) % 1.0
        t_next, p_next = curve.bounce(t_par, p)
        xb = curve(t_next)[0]
        t_b = t_now + np.hypot(xb[0] - xa[0], xb[1] - xa[1]) / v_in
        full = {key: np.full(n_rays, np.nan) for key in ("ta", "tb", "xa", "ya", "xb", "yb", "s", "p")}
        wf = np.zeros(n_rays)
        for key, val in zip(("ta", "tb", "xa", "ya", "xb", "yb", "s", "p"), (t_now, t_b, *xa, *xb, s, p), strict=True):
            full[key][alive] = val
        wf[alive] = w
        full["ta"][np.isnan(full["ta"])] = np.inf
        full["tb"][np.isnan(full["tb"])] = np.inf
        record(full["ta"], full["tb"], full["xa"], full["ya"], full["xb"], full["yb"], wf, full["s"], full["p"])
        t_par, p, t_now, xa = t_next, p_next, t_b, xb
    emission = np.concatenate(emission, axis=1) if emission else np.zeros((5, 0))
    weight[np.isnan(out["x"])] = 0.0
    return RaySplitting(times, out["x"], out["y"], weight, out["s"], out["p"], emission, (v_in, v_out))


def stored_resonances():
    r"""Precomputed TM resonances of the limaçon $\varepsilon = 0.43$,
    $n = 3.3$ (lengths in units of $R$) with $3 \le \mathrm{Re}\,kR < 25$
    and $-0.13 < \mathrm{Im}\,kR < 0$, shipped with the package: a dict
    with arrays ``"even"`` and ``"odd"`` (the two symmetry classes), from
    :meth:`DielectricCavity.resonances` with ``shift=(0.03, 0.10)`` in windows of
    width 0.5 and five points per wavelength (``examples/limacon_resonances.py``)."""

    from importlib.resources import files

    with files("so_schroedinger").joinpath("data/limacon_resonances_n3.3.npz").open("rb") as f:
        data = np.load(f)
        return {"even": data["even"], "odd": data["odd"]}


def box_dimensions(weights, qs=(0.0, 1.0, 2.0), levels=None):
    r"""Generalized (Rényi) dimensions $d(q)$ of a measure given on a
    square grid of $2^m \times 2^m$ cells, from
    $\sum_\text{boxes} w^q \sim \epsilon^{(q - 1)d(q)}$ (and
    $-\sum w\ln w \sim d(1)\ln(1/\epsilon)$ for $q = 1$), fitted over
    coarser grids obtained by merging cells. Returns ``(qs, d)``, and the
    box sizes and partition sums used, as a dict."""

    w = np.asarray(weights, dtype=float)
    m = int(round(np.log2(w.shape[0])))
    levels = range(max(m - 5, 1), m + 1) if levels is None else levels
    eps, sums = [], {q: [] for q in qs}
    for lev in levels:
        f = 2 ** (m - lev)
        coarse = w.reshape(2**lev, f, 2**lev, f).sum(axis=(1, 3))
        c = coarse[coarse > 0]
        eps.append(2.0**-lev)
        for q in qs:
            sums[q].append(-np.sum(c * np.log(c)) if q == 1 else np.log(np.sum(c**q)))
    log_eps = np.log(eps)
    d = []
    for q in qs:
        y = np.array(sums[q])
        if q == 1:
            d.append(-np.polyfit(log_eps, y, 1)[0])
        else:
            d.append(np.polyfit(log_eps, y, 1)[0] / (q - 1))
    return np.array(qs), np.array(d), {"eps": np.array(eps), "sums": sums}


def _aaa_candidates(log_f, k_range, depth, width, step, shifts):
    """Poles of AAA fits of 1/f on lines Im k = -shift, with their distance
    from the sampling line (unpolished: DielectricCavity._clean polishes
    them once).

    Each line is sampled once over the whole range; rational fits on
    windows of ``width`` keep the poles in the middle third. Two staggered
    sets of windows fit every stretch twice, since a fit occasionally fails
    (spurious poles along the sampling line instead of the zeros)."""

    third = width / 3
    found = []
    for shift in shifts:
        x_all = np.arange(max(k_range[0] - third, 0.25), k_range[1] + third + step / 2, step)
        logf_all = np.asarray(log_f(x_all - 1j * shift), dtype=complex)
        for offset in (0.0, third / 2):
            start = k_range[0] - offset
            while start < k_range[1]:
                sel = (x_all >= start - third) & (x_all <= start + 2 * third) & np.isfinite(logf_all)
                x, logf = x_all[sel], logf_all[sel]
                if len(x) > 8:
                    trend = np.polyval(np.polyfit(x - x.mean(), logf.real, 2), x - x.mean())
                    logf = logf.real - trend + 1j * np.unwrap(logf.imag)
                    for z in rational_poles(x, np.exp(-logf)) - 1j * shift:
                        if start <= z.real < start + third and k_range[0] <= z.real < k_range[1]:
                            if -depth < z.imag < 0.005:
                                found.append((z, abs(z.imag + shift)))
                start += third
    return found


def _newton(log_f, z, tol=1e-10, max_iter=30, max_step=0.05, first_step=None):
    """A zero of f near ``z`` by the secant method on f itself (f, unlike
    log f, is smooth at the zero, so this converges superlinearly to the
    rounding level). None unless it converges within ``max_step`` of the
    start, or if the first step is longer than ``first_step`` (a poor
    start, such as a spurious pole of a rational fit)."""

    z0 = complex(z)
    ref = log_f(z0)
    if not np.isfinite(ref):
        return None
    z_prev, z = z0, z0 + 1e-5
    f_prev = 1.0 + 0.0j
    for it in range(max_iter):
        f = np.exp(log_f(z) - ref)
        if not np.isfinite(f) or f == f_prev:
            return None
        dz = -f * (z - z_prev) / (f - f_prev)
        if it == 0 and first_step is not None and abs(dz) > first_step:
            return None
        z_prev, f_prev = z, f
        z = z + dz
        if abs(z - z0) > max_step:
            return None
        if abs(dz) < tol * max(1.0, abs(z)):
            return z
    return None


class DielectricCavity:
    r"""A dielectric cavity of refractive index ``index`` bounded by a
    :class:`Curve`, in vacuum.

    Parameters
    ----------
    curve : Curve
    index : float
        Refractive index $n$ inside.
    polarization : {"TM", "TE"}
    points_per_wavelength : float, optional
        Boundary points per wavelength $2\pi/(n\,\mathrm{Re}\,k)$ inside;
        the number of points is chosen for each $k$ (at least
        ``min_points``) unless ``n_points`` fixes it.
    """

    def __init__(self, curve, index, polarization="TM", points_per_wavelength=6.0, min_points=32, n_points=None):
        if polarization not in ("TM", "TE"):
            raise ValueError("polarization must be 'TM' or 'TE'")
        self.curve = curve
        self.index = float(index)
        self.polarization = polarization
        self.points_per_wavelength = float(points_per_wavelength)
        self.min_points = int(min_points)
        self.n_points = n_points
        self._length = curve.length()
        self._geometry = {}

    # -- discretization -------------------------------------------------------

    def points(self, k):
        """Number of boundary points (even) used at wave number ``k``."""
        if self.n_points is not None:
            return 2 * (int(self.n_points) // 2)
        n = self.points_per_wavelength * self.index * abs(np.real(k)) * self._length / (2 * np.pi)
        return 2 * int(np.ceil(max(n, self.min_points) / 16) * 8)

    def _geo(self, N):
        if N in self._geometry:
            return self._geometry[N]
        n = N // 2
        t = np.pi * np.arange(N) / n
        x, dx, ddx = self.curve(t)
        speed = np.hypot(*dx)
        diff = x[:, :, None] - x[:, None, :]
        r = np.hypot(*diff)
        np.fill_diagonal(r, 1.0)
        num = dx[1][None, :] * diff[0] - dx[0][None, :] * diff[1]
        logw = np.log(4 * np.sin((t[:, None] - t[None, :]) / 2) ** 2 + np.eye(N))
        m = np.arange(N)
        p = np.arange(1, n)
        rm = -(2 * np.pi / n) * (np.cos(np.outer(m, p) * np.pi / n) / p).sum(1) - np.pi / n**2 * np.cos(m * np.pi)
        idx = np.arange(N)
        geo = {
            "n": n,
            "t": t,
            "x": x,
            "dx": dx,
            "speed": speed,
            "r": r,
            "num": num,
            "logw": logw,
            "R": rm[np.abs(idx[:, None] - idx[None, :])],
            "curv": (dx[0] * ddx[1] - dx[1] * ddx[0]) / speed**2,
        }
        if len(self._geometry) > 8:
            self._geometry.clear()
        self._geometry[N] = geo
        return geo

    @staticmethod
    def _operators(g, k, rows):
        """Kress-discretized S and K at wave number k, for the given rows."""
        r = g["r"][rows]
        h0, h1, j0, j1 = (f.reshape(r.shape) for f in _bessel01((k * r).ravel()))
        sp = g["speed"][None, :]
        logw = g["logw"][rows]
        num = g["num"][rows]
        m1 = -j0 * sp / (2 * np.pi)
        m2 = 0.5j * h0 * sp - m1 * logw
        l1 = -k / (2 * np.pi) * num * j1 / r
        l2 = 0.5j * k * num * h1 / r - l1 * logw
        diag = (np.arange(len(rows)), rows)
        spd = g["speed"][rows]
        m1[diag] = -spd / (2 * np.pi)
        m2[diag] = (0.5j - EULER / np.pi - np.log(k * spd / 2) / np.pi) * spd
        l1[diag] = 0.0
        l2[diag] = -g["curv"][rows] / (2 * np.pi)
        w = np.pi / g["n"]
        rr = g["R"][rows]
        return rr * m1 + w * m2, rr * l1 + w * l2

    def matrix(self, k, parity=None, n_points=None):
        r"""The BEM matrix acting on $(u, \partial_\nu u)$ at the boundary
        points. With ``parity`` "even" or "odd" (symmetric curves only),
        the matrix restricted to that symmetry class: unknowns at
        $t_0, \dots, t_n$ (even) or $t_1, \dots, t_{n-1}$ (odd)."""

        N = self.points(k) if n_points is None else 2 * (int(n_points) // 2)
        g = self._geo(N)
        n = g["n"]
        if parity is None:
            rows = np.arange(N)
        elif not self.curve.symmetric:
            raise ValueError("parity needs a symmetric curve")
        elif parity == "even":
            rows = np.arange(n + 1)
        elif parity == "odd":
            rows = np.arange(1, n)
        else:
            raise ValueError("parity must be None, 'even' or 'odd'")
        s_out, k_out = self._operators(g, k, rows)
        s_in, k_in = self._operators(g, self.index * k, rows)
        eta = 1.0 if self.polarization == "TM" else self.index**2
        eye = np.zeros((len(rows), N))
        eye[np.arange(len(rows)), rows] = 1.0
        blocks = [[eye - k_out, s_out], [eye + k_in, -eta * s_in]]
        if parity is not None:
            sign = 1.0 if parity == "even" else -1.0
            mirror = (-np.arange(N)) % N  # t_j -> -t_j

            def fold(B):
                return (B + sign * B[:, mirror])[:, rows] * np.where((rows == 0) | (rows == n), 0.5, 1.0)

            blocks = [[fold(B) for B in row] for row in blocks]
        return np.block(blocks)

    def log_det(self, k, parity=None, n_points=None):
        r"""$\log\det$ of the BEM matrix (complex; the imaginary part is
        defined modulo $2\pi$). Accepts arrays of $k$."""
        k = np.asarray(k, dtype=complex)
        if k.ndim:
            return np.array([self.log_det(kk, parity, n_points) for kk in k.ravel()]).reshape(k.shape)
        sign, logabs = np.linalg.slogdet(self.matrix(complex(k), parity, n_points))
        return logabs + np.log(sign)

    def resonances(
        self, k_range, depth, parity=None, method="aaa", step=None, shift=0.0, width=None, n_points=None, n_nodes=None
    ):
        r"""Resonances with ``k_range[0] <= Re k < k_range[1]`` and
        ``-depth < Im k < 0``, as zeros of the BEM determinant.

        ``method="aaa"`` fits $1/\det$ on lines below the real axis
        (:func:`~so_schroedinger.disks.real_axis_zeros`, with ``shift`` one
        or several depths of the sampling lines, negative for lines above
        the axis; default ``step`` a quarter of the mean spacing, at most
        0.01); ``method="contour"`` counts zeros by
        the argument principle in boxes
        (:func:`~so_schroedinger.disks.analytic_zeros`; default ``step`` a
        fifth of the mean level spacing at ``k_range[1]``);
        ``method="beyn"`` finds the eigenvalues of the BEM matrix inside
        ellipses around boxes of ``width`` (default 0.5) by Beyn's contour
        integral method (:func:`~so_schroedinger.nep.general_nep`, with
        ``n_nodes`` quadrature nodes, default 48), from solves with the
        matrix alone, without its determinant.

        The number of boundary points is fixed for the whole range, by its
        upper end (the determinant jumps where the discretization changes),
        so long ranges are best split into pieces. Every zero is polished
        by Newton's method to $10^{-9}$ (relative) and kept once. As a
        safeguard against spurious solutions of the integral equations,
        zeros within $10^{-4}$ of the real axis must move when $n$ changes
        by $10^{-3}$ (physical resonances do; for the limaçon all did, down
        to $Q \sim 10^6$)."""

        if n_points is None:  # one discretization for the whole range: log det jumps where it changes
            n_points = self.points(k_range[1] + 0.5)
        f = lambda k: self.log_det(k, parity, n_points)  # noqa: E731
        if method == "contour":
            if step is None:
                step = min(0.05, 1 / (5 * self.weyl_density(k_range[1], parity)))
            # the box reaches just above the axis, past the spurious real zeros
            zeros = analytic_zeros(f, k_range, (-depth, 0.01), width=1.0 if width is None else width, step=step)
            raw = [(z, 0.0) for z in zeros]
        elif method == "beyn":
            raw = self._beyn_candidates(k_range, depth, parity, n_points, width, n_nodes)
        elif method == "aaa":
            if step is None:
                step = min(0.01, 1 / (4 * self.weyl_density(k_range[1], parity)))
            width = max(80 * step, 2 * depth) if width is None else width
            raw = _aaa_candidates(f, k_range, depth, width, step, np.atleast_1d(shift))
        else:
            raise ValueError("method must be 'aaa', 'contour' or 'beyn'")
        return self._clean(raw, k_range, depth, parity, n_points)

    def _beyn_candidates(self, k_range, depth, parity, n_points, width, n_nodes):
        """Unpolished eigenvalues of the BEM matrix from Beyn's method on
        ellipses around rectangles of ``width`` that tile the range."""

        width = 0.5 if width is None else float(width)
        n_nodes = 48 if n_nodes is None else int(n_nodes)
        edges = np.linspace(k_range[0], k_range[1], max(1, int(np.ceil((k_range[1] - k_range[0]) / width))) + 1)
        found = []
        for x0, x1 in zip(edges[:-1], edges[1:], strict=True):
            contour = Ellipse.around((x0, x1), (-depth, 0.0))
            res = general_nep(
                lambda k: self.matrix(k, parity, n_points), contour, n_nodes=n_nodes, polish=False, max_residual=1e-3
            )
            for z in res.values:
                if x0 <= z.real < x1 and -depth < z.imag < 0.005:
                    found.append((z, 0.0))
        return found

    def _clean(self, raw, k_range, depth, parity, n_points):
        """Polish to convergence, merge duplicates, drop the spurious real
        zeros (which do not move with the refractive index)."""

        f = lambda k: self.log_det(k, parity, n_points)  # noqa: E731
        # candidates from different lines and windows agree to ~1e-4: keep
        # the one sampled closest to it (the most accurate) per cluster
        raw = sorted(raw, key=lambda z: z[1])
        picked = []
        for z, _ in raw:
            if all(abs(z - w) > 5e-4 for w in picked):
                picked.append(z)
        raw = sorted(picked, key=lambda z: z.real)
        shifted = DielectricCavity(
            self.curve, self.index * (1 + 1e-3), self.polarization, self.points_per_wavelength, self.min_points
        )
        g = lambda k: shifted.log_det(k, parity, n_points)  # noqa: E731
        out = []
        # Within one symmetry class resonances repel, and a candidate close to
        # a zero already found is the same zero seen from another line. Without
        # the classes, even and odd partners can be almost degenerate.
        near = 2e-3 if parity is not None else 1e-6
        for z in raw:
            if any(abs(z - w) < near for w in out):  # found on another line or window
                continue
            z = _newton(f, z, first_step=5e-3)
            if z is None or not (k_range[0] <= z.real < k_range[1] and -depth < z.imag < 1e-12):
                continue
            if any(abs(z - w) < 1e-7 * max(1.0, abs(z)) for w in out):
                continue
            if abs(z.imag) < 1e-4:
                moved = _newton(g, z)
                if moved is not None and abs(moved - z) < 1e-7 * abs(z):
                    continue  # an eigenvalue of the interior at the vacuum wave number
            out.append(z)
        return np.array(sorted(out, key=lambda z: z.real))

    def weyl_density(self, k, parity=None):
        r"""Mean density of resonances per unit $\mathrm{Re}\,k$ from the
        leading Weyl term, $n^2 A k / 2\pi$ (half of it per parity
        class)."""
        rho = self.index**2 * self.curve.area() * k / (2 * np.pi)
        return rho / 2 if parity is not None else rho

    # -- modes and emission ---------------------------------------------------

    def boundary_data(self, k, parity=None, n_points=None):
        r"""$(t, u, \partial_\nu u)$ on the boundary for a resonance $k$:
        the null vector of the BEM matrix (smallest singular vector),
        expanded to all points for a parity class."""

        A = self.matrix(k, parity, n_points)
        v = np.linalg.svd(A)[2][-1].conj()
        N = self.points(k) if n_points is None else 2 * (int(n_points) // 2)
        g = self._geo(N)
        n = g["n"]
        if parity is None:
            u, phi = v[:N], v[N:]
        else:
            m = len(v) // 2
            rows = np.arange(n + 1) if parity == "even" else np.arange(1, n)
            sign = 1.0 if parity == "even" else -1.0
            u, phi = np.zeros(N, complex), np.zeros(N, complex)
            for full, half in ((u, v[:m]), (phi, v[m:])):
                full[rows] = half
                full[(-rows) % N] = sign * half
        return g["t"], u, phi

    def field(self, k, x, y, parity=None, n_points=None, data=None):
        r"""The resonance field $\psi(x, y)$, from Green's representation
        inside and outside with the boundary data (trapezoidal rule, so
        accurate except within a few point spacings of the boundary).
        Normalized to maximum modulus 1 inside."""

        t, u, phi = self.boundary_data(k, parity, n_points) if data is None else data
        N = len(t)
        g = self._geo(N)
        xb, dx, speed = g["x"], g["dx"], g["speed"]
        X, Y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        shape = X.shape
        X, Y = X.ravel(), Y.ravel()
        inside = self.curve.inside(X, Y)
        eta = 1.0 if self.polarization == "TM" else self.index**2
        psi = np.zeros(X.shape, complex)
        w = 2 * np.pi / N
        for start in range(0, len(X), 2000):
            sl = slice(start, start + 2000)
            ddx = X[sl, None] - xb[0][None, :]
            ddy = Y[sl, None] - xb[1][None, :]
            r = np.hypot(ddx, ddy)
            nr = (dx[1][None, :] * ddx - dx[0][None, :] * ddy) / r  # nu . (x - y) |x'| / r
            for is_in, kk, sgn, dphi in ((True, self.index * k, -1, eta * phi), (False, k, 1, phi)):
                sel = inside[sl] == is_in
                if not sel.any():
                    continue
                green = 0.25j * hankel1(0, kk * r[sel])
                dgreen = 0.25j * kk * hankel1(1, kk * r[sel]) * nr[sel]  # d green / d nu(y), times |x'|
                val = (dgreen @ u - (green * speed[None, :]) @ dphi) * w
                psi[np.flatnonzero(sel) + start] = sgn * val
        psi = psi.reshape(shape)
        scale = np.max(np.abs(psi[inside.reshape(shape)])) if inside.any() else np.max(np.abs(psi))
        return psi / scale

    def far_field(self, k, angles, parity=None, n_points=None, data=None):
        r"""Far-field intensity $|amp(\theta)|^2$ of a resonance, normalized
        to maximum 1, where
        $\psi \sim amp(\theta)\,e^{ikr}/\sqrt r$ for $r \to \infty$ and
        $amp \propto \oint (-ik\,\nu\cdot\hat e_\theta\,u - \partial_\nu u)
        e^{-ik\hat e_\theta\cdot y}\,ds$. (For complex $k$ the field grows
        with $r$; the angular pattern is taken at fixed $r$.)"""

        t, u, phi = self.boundary_data(k, parity, n_points) if data is None else data
        g = self._geo(len(t))
        xb, dx = g["x"], g["dx"]
        th = np.asarray(angles, dtype=float)
        e = np.stack([np.cos(th), np.sin(th)])
        nu_e = dx[1][None, :] * e[0][:, None] - dx[0][None, :] * e[1][:, None]  # nu . e |x'|
        phase = np.exp(-1j * k * (e[0][:, None] * xb[0][None, :] + e[1][:, None] * xb[1][None, :]))
        amp = ((-1j * k * nu_e * u[None, :] - g["speed"][None, :] * phi[None, :]) * phase).sum(1)
        intensity = np.abs(amp) ** 2
        return intensity / intensity.max()
