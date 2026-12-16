r"""Scattering off hard disks: exact quantum resonances, classical periodic
orbits, cycle expansions and the fractal Weyl law.

A few hard disks in the plane form the simplest open chaotic system
(Eckhardt, J. Phys. A **20**, 5971 (1987); Gaspard and Rice, J. Chem.
Phys. **90**, 2225, 2242, 2255 (1989)). A classical particle bounces between
them for a while and escapes, except on a fractal set of trapped orbits,
the *repeller*. The quantum mechanical counterpart is a set of resonances,
poles $k_n$ of the S-matrix in the lower half of the complex wavenumber
plane, whose imaginary parts give the decay rates.

Quantum part
    The field scattered by disk $j$ is $\sum_l c^j_l H^{(1)}_l(kr_j)
    e^{il\theta_j}$. Graf's addition theorem expresses it around another
    disk, and the Dirichlet condition on every disk gives the
    Korringa-Kohn-Rostoker (KKR) system
    $\sum_{j'l} M^{jj'}_{ml}(k)\,c^{j'}_l = 0$ with

    $$M^{jj'}_{ml} = \delta_{jj'}\delta_{ml} + (1 - \delta_{jj'})
    \frac{J_m(ka)}{H^{(1)}_m(ka)}\,H^{(1)}_{l - m}(kd_{jj'})\,
    e^{i(l - m)\phi_{jj'}},$$

    where $d_{jj'}$ and $\phi_{jj'}$ are the length and direction of the
    vector from disk $j'$ to disk $j$ (for dielectric disks, see
    :class:`DiskScatterer`). Resonances are the zeros of $\det M(k)$
    (Gaspard and Rice 1989; Wirzba, Phys. Rep. **309**, 1 (1999)). :class:`ThreeDisk` reduces $M$ to the irreducible
    representations of the symmetry group $C_{3v}$, and
    :func:`analytic_zeros` finds the zeros of an analytic function in a
    rectangle of the complex plane by the argument principle.

Classical and semiclassical part
    A periodic orbit is labelled by its sequence of disks. Its length
    $L_p$ and stability eigenvalue $\Lambda_p$ (:func:`periodic_orbit`)
    enter the cycle expansions of zeta functions
    $1/\zeta = \prod_p(1 - t_p)$ (Cvitanović and Eckhardt, Phys. Rev. Lett.
    **63**, 823 (1989); Artuso, Aurell and Cvitanović, Nonlinearity **3**,
    325, 361 (1990)): the classical escape rate $\gamma_0$, the partial
    Hausdorff dimension $d_H$ of the repeller, and the Gutzwiller-Voros
    zeta function whose zeros are the semiclassical resonances.

Fractal Weyl law
    Closed billiards have $N(k) \sim k^2$ levels below $k$. For the open
    system, the number of resonances in a strip $\mathrm{Im}\,k > -C$ grows
    as $N(k) \sim k^{1 + d_H}$ (Sjöstrand, Duke Math. J. **60**, 1 (1990);
    Lu, Sridhar and Zworski, Phys. Rev. Lett. **91**, 154101 (2003); in
    three dimensions Eberspächer, Main and Wunner, Phys. Rev. E **82**,
    046201 (2010)).

Lengths are in units of the disk radius when ``a = 1``; with $\hbar = m =
1$, the energy is $k^2/2$ and the speed is $k$.
"""

import itertools

import numpy as np
from scipy.optimize import minimize
from scipy.special import h1vp, hankel1, jv, jvp

__all__ = [
    "DiskScatterer",
    "ThreeDisk",
    "analytic_zeros",
    "rational_poles",
    "real_axis_zeros",
    "periodic_orbit",
    "trace_rays",
    "three_disk_cycles",
    "cycle_expansion",
]


class DiskScatterer:
    r"""Hard disks of equal radius ``a`` at the given centers, with Dirichlet
    boundary conditions.

    With ``index`` set, the disks are instead dielectric cylinders with
    refractive index $n$, for light polarized with the electric (TM) or
    magnetic (TE) field along the axis: the field and its normal derivative
    (divided by $n^2$ for TE) are continuous, and the ratio $J_m/H_m$
    becomes the single-disk (Mie) coefficient

    $$S_m = \frac{\nu J_m'(nka)J_m(ka) - J_m(nka)J_m'(ka)}
    {\nu J_m'(nka)H_m(ka) - J_m(nka)H_m'(ka)},$$

    with $\nu = n$ for TM and $1/n$ for TE. The matching of partial waves
    across all boundaries is the same; it is also called wave matching.

    Parameters
    ----------
    centers : array of shape (n, 2)
        Disk centers.
    a : float, optional
        Disk radius.
    index : complex, optional
        Refractive index of dielectric disks; None for hard (Dirichlet)
        disks.
    polarization : {'TM', 'TE'}, optional
        For dielectric disks.
    """

    def __init__(self, centers, a=1.0, index=None, polarization="TM"):
        self.centers = np.asarray(centers, dtype=float)
        self.a = float(a)
        self.index = None if index is None else complex(index)
        if polarization not in ("TM", "TE"):
            raise ValueError("polarization must be 'TM' or 'TE'")
        self.polarization = polarization
        d = np.hypot(*(self.centers[:, None, :] - self.centers[None, :, :]).transpose(2, 0, 1))
        if np.any(d[~np.eye(len(self.centers), dtype=bool)] <= 2 * self.a):
            raise ValueError("the disks overlap")

    def scattering_coefficients(self, k, ls):
        r"""$S_m(k)$ for the orders ``ls``: the outgoing amplitude $-S_m$ that
        one disk sends out for a regular incoming wave $J_m$."""

        num, den = self._mie(k, ls)
        return num / den

    def _mie(self, k, ls):
        """Numerator and denominator of S_m."""

        x = k * self.a
        if self.index is None:
            return jv(ls, x), hankel1(ls, x)
        n = self.index
        nu = n if self.polarization == "TM" else 1 / n
        j_in, dj_in = jv(ls, n * x), jvp(ls, n * x)
        return nu * dj_in * jv(ls, x) - j_in * jvp(ls, x), nu * dj_in * hankel1(ls, x) - j_in * h1vp(ls, x)

    def _rows(self, k, ls):
        """Diagonal and coupling factors of the rows of M. For dielectric
        disks, each row is multiplied by the denominator of S_m, so that
        det M has no poles at the resonances of a single disk."""

        num, den = self._mie(k, ls)
        if self.index is None:
            return np.ones(len(ls), dtype=complex), num / den
        # For |m| >> nka, J_m(z) H_m(z) -> -i / (pi m) and J_m'(z) -> (m/z) J_m(z),
        # so den -> -i (nu/n + 1) H_m(ka) / (pi ka H_m(nka)). Dividing by this
        # limit, analytic and free of zeros near the real axis, makes the
        # diagonal tend to 1, so det M hardly changes when l_max grows.
        n = self.index
        nu = n if self.polarization == "TM" else 1 / n
        x = k * self.a
        scale = -1j * (nu / n + 1) * hankel1(ls, x) / (np.pi * x * hankel1(ls, n * x))
        return den / scale, num / scale

    def l_max(self, k):
        r"""Angular momentum cutoff: $J_l(ka)/H_l(ka)$ is negligible for
        $|l| > ka + 8(ka)^{1/3} + 12$ (with $nka$ for dielectric disks)."""
        x = abs(k) * self.a * (1.0 if self.index is None else max(1.0, abs(self.index)))
        return int(np.ceil(x + 8 * x ** (1 / 3) + 12))

    def kkr_matrix(self, k, l_max=None):
        r"""The KKR matrix $M(k)$ for all disks and $|l| \le l_\max$, of
        size $n(2l_\max + 1)$; its determinant vanishes at the resonances."""

        L = self.l_max(k) if l_max is None else int(l_max)
        ls = np.arange(-L, L + 1)
        N, n = len(ls), len(self.centers)
        diag, ratio = self._rows(k, ls)
        diff = ls[None, :] - ls[:, None]  # l - m; rows m, columns l
        M = np.diag(np.tile(diag, n)).astype(complex)  # noqa: N806
        for j, jp in itertools.permutations(range(n), 2):
            dx, dy = self.centers[j] - self.centers[jp]
            orders = np.arange(-2 * L, 2 * L + 1)
            h = hankel1(orders, k * np.hypot(dx, dy)) * np.exp(1j * orders * np.arctan2(dy, dx))
            M[j * N : (j + 1) * N, jp * N : (jp + 1) * N] = ratio[:, None] * h[diff + 2 * L]
        return M

    def log_det(self, k, **kwargs):
        r"""$\log\det M(k)$ (complex, the imaginary part modulo $2\pi$)."""
        sign, logabs = np.linalg.slogdet(self.kkr_matrix(k, **kwargs))
        return logabs + 1j * np.angle(sign)

    def resonance_state(self, k, x, y, tol=1e-12):
        r"""The wavefunction of the resonance (or bound state) at $k$ on the
        points ``x``, ``y``.

        The coefficients $c^j_l$ are the null vector of the full KKR matrix
        (its smallest right singular vector), and the field outside the
        disks is $\sum_{j,l} c^j_l H^{(1)}_l(kr_j)e^{il\theta_j}$. Inside a
        hard disk it is zero; inside a dielectric disk it is
        $\sum_l d_l J_l(nkr_j)e^{il\theta_j}$, matched on the surface. Since
        $\mathrm{Im}\,k < 0$, a resonance state grows away from the disks
        like $e^{|\mathrm{Im}\,k|r}$: it is the part near the disks that
        shows where the wave lives. Normalized to a maximum modulus of 1 on
        the points given.

        Parameters
        ----------
        k : complex
            A resonance, e.g. from :meth:`ThreeDisk.resonances`.
        x, y : array_like
            Points, of any (equal) shape.
        tol : float
            Orders whose outgoing amplitudes are below ``tol`` times the
            largest are left out of the sum.
        """

        L = self.l_max(k)
        ls = np.arange(-L, L + 1)
        N, n = len(ls), len(self.centers)
        _, _, vh = np.linalg.svd(DiskScatterer.kkr_matrix(self, k, L))  # all disks, no symmetry reduction
        c = vh[-1].conj().reshape(n, N)
        # The regular wave b^j arriving at each disk from the others, and the
        # outgoing wave c^j = -S b^j it sends back. Recomputing c from b removes
        # the rounding noise of the null vector in high orders, which H_l(kr)
        # would amplify near the disk, and makes the boundary condition exact.
        orders = np.arange(-2 * L, 2 * L + 1)
        diff = ls[None, :] - ls[:, None]
        b = np.zeros((n, N), dtype=complex)
        for j, jp in itertools.permutations(range(n), 2):
            dx, dy = self.centers[j] - self.centers[jp]
            h = hankel1(orders, k * np.hypot(dx, dy)) * np.exp(1j * orders * np.arctan2(dy, dx))
            b[j] += h[diff + 2 * L] @ c[jp]
        c = -self.scattering_coefficients(k, ls) * b
        size = np.abs(c).max(0)
        keep = size > tol * size.max()
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        psi = np.zeros(x.shape, dtype=complex)
        x_out = k * self.a
        inside = np.zeros(x.shape, dtype=bool)
        for cx, cy in self.centers:
            inside |= np.hypot(x - cx, y - cy) < self.a
        for j, (cx, cy) in enumerate(self.centers):
            r, theta = np.hypot(x - cx, y - cy), np.arctan2(y - cy, x - cx)
            out = ~inside
            psi[out] += _hankel_sum(c[j], L, k * r[out], theta[out], keep)
            here = r < self.a
            if self.index is not None and here.any():
                # inside: J_l(n k r), matched to b J_l(ka) + c H_l(ka) on the surface
                x_in = self.index * k * self.a
                d = (b[j] * jv(ls, x_out) + c[j] * hankel1(ls, x_out)) / jv(ls, x_in)
                for l in ls[keep]:  # noqa: E741
                    psi[here] += d[l + L] * jv(l, self.index * k * r[here]) * np.exp(1j * l * theta[here])
        return psi / np.abs(psi).max()


class ThreeDisk(DiskScatterer):
    r"""Three disks of radius $a$ at the corners of an equilateral triangle
    with side $R$ (the center-to-center distance), the system of Gaspard
    and Rice. Disk 0 lies on the positive $x$ axis.

    The symmetry group $C_{3v}$ splits the resonances into the
    representations A1 (symmetric under rotations and reflections), A2
    (symmetric under rotations, antisymmetric under reflections) and the
    two-dimensional E. Each has its own, smaller KKR matrix: with the
    rotation eigenvalue $\lambda$, $c^j_l = \lambda^j e^{-2\pi ilj/3}b_l$,
    and for $\lambda = 1$, $b_{-l} = \pm(-1)^l b_l$.

    Parameters
    ----------
    R : float
        Distance between the disk centers.
    a : float, optional
        Disk radius.
    index, polarization : optional
        Dielectric disks, see :class:`DiskScatterer`.
    """

    def __init__(self, R, a=1.0, index=None, polarization="TM"):
        self.R = float(R)
        rho = self.R / np.sqrt(3)
        angles = 2 * np.pi * np.arange(3) / 3
        super().__init__(np.c_[rho * np.cos(angles), rho * np.sin(angles)], a, index, polarization)

    def kkr_matrix(self, k, sector=None, l_max=None):
        r"""The KKR matrix, for all of $C_{3v}$ (``sector=None``) or reduced
        to ``sector`` 'A1', 'A2' or 'E' (one copy of the doubly degenerate
        E resonances)."""

        if sector is None:
            return super().kkr_matrix(k, l_max)
        L = self.l_max(k) if l_max is None else int(l_max)
        orders = np.arange(-2 * L, 2 * L + 1)
        hank = hankel1(orders, k * self.R)
        phis = [np.arctan2(*(self.centers[0] - self.centers[jp])[::-1]) for jp in (1, 2)]
        if sector == "E":
            ls = np.arange(-L, L + 1)
            diag, ratio = self._rows(k, ls)
            lam = np.exp(2j * np.pi / 3)
            B = np.diag(diag).astype(complex)
            for jp, phi in zip((1, 2), phis, strict=True):
                h = hank * np.exp(1j * orders * phi)
                B += (
                    ratio[:, None]
                    * h[ls[None, :] - ls[:, None] + 2 * L]
                    * (lam**jp * np.exp(-2j * np.pi * ls * jp / 3))
                )
            return B
        if sector not in ("A1", "A2"):
            raise ValueError("sector must be None, 'A1', 'A2' or 'E'")
        # For lambda = 1 the coupling is H_{l-m}(kR) sum_j' e^{i(l-m)phi_j'} e^{-2 pi i l j'/3}, a Toeplitz
        # matrix times a sum of two rank-one phase factors. A reflection y -> -y maps H_l e^{il theta} to
        # (-1)^l H_{-l} e^{-il theta}, so A1 has b_{-l} = (-1)^l b_l and A2 has b_{-l} = -(-1)^l b_l.
        first = 0 if sector == "A1" else 1
        sign = 1.0 if sector == "A1" else -1.0
        m = np.arange(first, L + 1)
        diag, ratio = self._rows(k, m)
        A = np.diag(diag).astype(complex)  # noqa: N806
        for jp, phi in zip((1, 2), phis, strict=True):
            row = ratio * np.exp(-1j * m * phi)
            for lsign in (1, -1):
                l_signed = lsign * m
                col = np.exp(1j * l_signed * (phi - 2 * np.pi * jp / 3))
                if lsign == -1:
                    col = col * sign * (-1.0) ** m
                    if first == 0:
                        col[0] = 0.0  # l = 0 is counted once
                A += row[:, None] * hank[l_signed[None, :] - m[:, None] + 2 * L] * col[None, :]
        return A

    def log_det(self, k, sector=None, l_max=None):
        sign, logabs = np.linalg.slogdet(self.kkr_matrix(k, sector, l_max))
        return logabs + 1j * np.angle(sign)

    def resonances(self, k_range, depth, sector="A1", method="contour", width=None, step=0.05, shift=0.0):
        r"""Resonances $k$ with ``k_range[0] < Re k < k_range[1]`` and
        ``-depth < Im k < 0`` in one symmetry sector, sorted by real part.

        ``method="contour"`` applies :func:`analytic_zeros` to $\det M$ in
        boxes of ``width`` (default 1): slow, but it counts the zeros and
        misses none. ``method="aaa"`` samples $\det M$ only on the real
        axis, with spacing ``step``, and finds the zeros as poles of a
        rational approximation of $1/\det M$ in overlapping windows of
        ``width`` (default 6), polished with Newton's method
        (:func:`real_axis_zeros`); it needs ten times fewer evaluations of $M$ and is reliable
        for resonances not much deeper than their spacing (true for hard
        disks). For the denser resonances of dielectric disks, sample more
        finely and on several lines below the axis, e.g. ``step=0.02,
        shift=(0, 0.5)``.
        """

        f = lambda k: self.log_det(k, sector)  # noqa: E731
        if method == "contour":
            return analytic_zeros(f, k_range, (-depth, 0.0), width=1.0 if width is None else width, step=step)
        if method != "aaa":
            raise ValueError("method must be 'contour' or 'aaa'")
        return real_axis_zeros(f, k_range, depth, width=6.0 if width is None else width, step=step, shift=shift)

    def stored_resonances(self):
        r"""Precomputed A1 resonances with $0.5 < \mathrm{Re}\,k < 400.5$ and
        $-0.5 < \mathrm{Im}\,k < 0$, shipped with the package for $R = 6$,
        $a = 1$ (hard disks); see ``examples/three_disk_resonances.py``."""

        from importlib.resources import files

        if (self.R, self.a, self.index) != (6.0, 1.0, None):
            raise ValueError("resonances are stored only for R = 6, a = 1, hard disks")
        with files("so_schroedinger").joinpath("data/three_disk_A1_R6.npz").open("rb") as f:
            return np.load(f)["k"]

    # -- classical mechanics -------------------------------------------------

    def cycles(self, n_max):
        r"""Prime cycles of the fundamental domain up to ``n_max`` bounces:
        see :func:`three_disk_cycles`."""
        return three_disk_cycles(self, n_max)


def _hankel_sum(c, L, z, theta, keep):
    """sum_l c_l H_l(z) e^{il theta} for |l| <= L, with H_l from the upward
    recurrence H_{l+1} = (2l/z) H_l - H_{l-1} (stable for Hankel functions)
    and H_{-l} = (-1)^l H_l."""

    l_top = int(np.nonzero(keep)[0].max() - L) if keep.any() else 0
    l_top = max(l_top, int(L - np.nonzero(keep)[0].min())) if keep.any() else 0
    h_prev, h = hankel1(0, z), hankel1(1, z)
    total = c[L] * h_prev
    rot = np.exp(1j * theta)
    phase = rot.copy()
    for l in range(1, l_top + 1):  # noqa: E741
        total = total + h * (c[L + l] * phase + (-1) ** l * c[L - l] / phase)
        h_prev, h = h, (2 * l / z) * h - h_prev
        phase = phase * rot
    return total


def _edge(f, z0, z1, step, max_jump=0.8):
    """log f sampled along the segment z0 -> z1, refined until the phase of
    neighbouring samples differs by less than max_jump; returns (z, log f)
    with the phase unwrapped."""

    n = max(2, int(np.ceil(abs(z1 - z0) / step)) + 1)
    z = list(z0 + (z1 - z0) * np.linspace(0, 1, n))
    v = [f(zz) for zz in z]
    i = 0
    while i < len(z) - 1:
        jump = np.angle(np.exp(1j * (v[i + 1].imag - v[i].imag)))
        big = abs(jump) > max_jump or abs(v[i + 1].real - v[i].real) > 3.0
        if big and abs(z[i + 1] - z[i]) > 1e-9:
            zm = 0.5 * (z[i] + z[i + 1])
            z.insert(i + 1, zm)
            v.insert(i + 1, f(zm))
        else:
            i += 1
    z, v = np.array(z), np.array(v)
    phase = v[0].imag + np.concatenate(([0.0], np.cumsum(np.angle(np.exp(1j * np.diff(v.imag))))))
    return z, v.real + 1j * phase


def _polish(f, z, box, tol=1e-10, max_iter=12):
    """Newton's method on log f, with a numerical derivative whose step
    shrinks with the Newton step (log f is singular at the zero)."""

    (x0, x1), (y0, y1) = box
    pad = max(x1 - x0, y1 - y0)
    h = 1e-6
    for _ in range(max_iter):
        if not (x0 - pad <= z.real <= x1 + pad and y0 - pad <= z.imag <= y1 + pad):
            return None  # Newton ran away, possibly to where M is too large to build
        delta = f(z + h) - f(z - h)
        delta = delta.real + 1j * np.angle(np.exp(1j * delta.imag))  # the phase is defined modulo 2 pi
        d = delta / (2 * h)  # (log f)' = f'/f
        if not np.isfinite(d) or d == 0:
            return None
        dz = -1.0 / d
        z = z + dz
        if abs(dz) < tol * max(1.0, abs(z)):
            break
        h = min(1e-6, max(1e-10, 0.1 * abs(dz)))
    return z if (x0 - 1e-9 <= z.real <= x1 + 1e-9 and y0 - 1e-9 <= z.imag <= y1 + 1e-9) else None


def _box_zeros(f, box, contour, depth=0):
    """Zeros inside box from the argument principle and contour moments."""

    z, logf = contour
    count = int(np.round((logf[-1] - logf[0]).imag / (2 * np.pi)))
    if count <= 0:
        return []
    (x0, x1), (y0, y1) = box

    def split():  # into halves along the longer side
        if x1 - x0 >= y1 - y0:
            xm = 0.5 * (x0 + x1)
            halves = [((x0, xm), (y0, y1)), ((xm, x1), (y0, y1))]
        else:
            ym = 0.5 * (y0 + y1)
            halves = [((x0, x1), (y0, ym)), ((x0, x1), (ym, y1))]
        step = abs(z[1] - z[0])
        return [r for half in halves for r in _box_zeros(f, half, _rectangle(f, half, step), depth + 1)]

    if count > 3 and depth < 8:
        return split()
    # moments s_p = (1/2 pi i) oint z^p dlog f, then Newton's identities
    zm, dlog = 0.5 * (z[1:] + z[:-1]), np.diff(logf)
    center = 0.5 * (x0 + x1) + 0.5j * (y0 + y1)
    s = [np.sum((zm - center) ** p * dlog) / (2j * np.pi) for p in range(1, count + 1)]
    e = [1.0]
    for p in range(1, count + 1):
        e.append(sum((-1) ** (i - 1) * e[p - i] * s[i - 1] for i in range(1, p + 1)) / p)
    guesses = np.roots([(-1) ** i * e[i] for i in range(count + 1)]) + center
    roots = [r for r in (_polish(f, g, box) for g in guesses) if r is not None]
    unique = []
    for r in roots:
        if all(abs(r - u) > 1e-7 for u in unique):
            unique.append(r)
    if len(unique) < count and depth < 8:  # Newton merged close zeros
        return split()
    return unique


def _rectangle(f, box, step):
    (x0, x1), (y0, y1) = box
    corners = [complex(x0, y0), complex(x1, y0), complex(x1, y1), complex(x0, y1), complex(x0, y0)]
    zs, vs = [], []
    for a, b in zip(corners[:-1], corners[1:], strict=True):
        z, v = _edge(f, a, b, step)
        if vs:
            v = v - v[0] + vs[-1][-1]  # continue the unwrapped phase
            z, v = z[1:], v[1:]
        zs.append(z)
        vs.append(v)
    return np.concatenate(zs), np.concatenate(vs)


def real_axis_zeros(log_f, re_range, depth, width=6.0, step=0.05, x_min=0.25, shift=0.0):
    r"""Zeros of an analytic function $f$ below the real axis, with
    ``re_range[0] <= Re z < re_range[1]`` and ``-depth < Im z < 0``, from
    samples of $f$ on the real axis only.

    In overlapping windows of ``width``, $1/f$ is sampled with spacing
    ``step`` and approximated by a rational function (:func:`rational_poles`);
    its poles near the window's center are the zeros, which Newton's method
    on $\log f$ then polishes. This needs far fewer evaluations than the
    contour integrals of :func:`analytic_zeros`, but it does not count the
    zeros: it is reliable for zeros not much deeper than their spacing, and
    can be checked against :func:`analytic_zeros` on a stretch.

    ``log_f(z)`` returns $\log f$ at $z$ (or at an array of them). With
    ``shift`` $> 0$, $f$ is sampled on the line $\mathrm{Im}\,z = -$``shift``
    instead of the real axis, which reaches zeros deeper in the plane (the
    shift trick of harmonic inversion); a sequence of shifts samples several
    lines and merges the zeros.
    """

    margin = width / 6
    found = []
    for sh in np.atleast_1d(shift):
        _window_zeros(log_f, re_range, depth, width, step, x_min, float(sh), margin, found)
    return np.array(sorted(found, key=lambda z: z.real))


def _window_zeros(log_f, re_range, depth, width, step, x_min, shift, margin, found):
    """One pass of real_axis_zeros along Im z = -shift; appends to found."""

    start = re_range[0]
    while start < re_range[1]:
        stop = min(start + width - 2 * margin, re_range[1])
        x = np.arange(max(start - margin, x_min), stop + margin + step / 2, step)
        try:
            logf = np.asarray(log_f(x - 1j * shift), dtype=complex)
            if logf.shape != x.shape:
                raise ValueError
        except (TypeError, ValueError):
            logf = np.array([log_f(xx - 1j * shift) for xx in x])
        good = np.isfinite(logf)
        x, logf = x[good], logf[good]
        # Dividing f by exp(quadratic) keeps its zeros and flattens the trend
        # of |f| along the window, which the rational fit could not follow.
        trend = np.polyval(np.polyfit(x - x.mean(), logf.real, 2), x - x.mean())
        logf = logf.real - trend + 1j * np.unwrap(logf.imag)
        for z in rational_poles(x, np.exp(-logf)) - 1j * shift:
            if start <= z.real < stop and -depth < z.imag < 0:
                box = ((z.real - 0.05, z.real + 0.05), (z.imag - 0.05, min(z.imag + 0.05, 0.0)))
                polished = _polish(log_f, z, box)
                # A pole where Newton does not converge is spurious (checked
                # against analytic_zeros); a zero found twice is kept once.
                if polished is not None and all(abs(polished - w) > 1e-6 for w in found):
                    found.append(polished)
        start = stop


def rational_poles(z, F, tol=1e-11, max_degree=200):
    r"""Poles of the AAA rational approximation of the samples $F(z)$
    (Nakatsukasa, Sète and Trefethen, SIAM J. Sci. Comput. **40**, A1494
    (2018)).

    Support points are added greedily where the barycentric approximation
    is worst; its weights are the smallest right singular vector of the
    Loewner matrix. The poles are the finite eigenvalues of the arrowhead
    pencil. If `pyharminv <https://github.com/aeberspaecher/pyharminv>`_ is
    installed, its ``aaa`` is used; otherwise a minimal implementation
    here.
    """

    z, F = np.asarray(z, dtype=complex), np.asarray(F, dtype=complex)
    try:  # pyharminv (github.com/aeberspaecher/pyharminv), if installed
        from pyharminv import aaa
    except ImportError:
        pass
    else:
        poles = aaa(z, F, tol=tol, max_degree=max_degree).poles()
        return poles[np.isfinite(poles)]
    mask = np.ones(len(z), dtype=bool)
    R = np.full(len(z), F.mean())
    support, values = [], []
    scale = np.max(np.abs(F))
    for _ in range(int(max_degree)):
        j = np.argmax(np.where(mask, np.abs(F - R), -1))
        support.append(z[j])
        values.append(F[j])
        mask[j] = False
        zs, fs = np.array(support), np.array(values)
        C = 1 / (z[mask, None] - zs[None, :])
        A = (F[mask, None] - fs[None, :]) * C
        _, _, Vh = np.linalg.svd(A, full_matrices=False)
        w = Vh[-1].conj()
        R = F.copy()
        R[mask] = (C @ (w * fs)) / (C @ w)
        if np.max(np.abs(F - R)) <= tol * scale:
            break
    m = len(support)
    B = np.eye(m + 1, dtype=complex)
    B[0, 0] = 0
    E = np.zeros((m + 1, m + 1), dtype=complex)
    E[0, 1:], E[1:, 0] = w, 1
    E[1:, 1:] = np.diag(zs)
    from scipy.linalg import eigvals

    poles = eigvals(E, B)
    return poles[np.isfinite(poles)]


def analytic_zeros(log_f, re_range, im_range, width=1.0, step=0.05):
    r"""All zeros of an analytic function $f$ in the rectangle
    ``re_range`` $\times$ ``im_range``, from $\log f$.

    The rectangle is cut into boxes of the given ``width``. In each box the
    argument principle counts the zeros, from the change of $\arg f$ along
    the boundary (sampled with ``step`` and refined where the phase jumps);
    boxes with more than three zeros are split. The contour moments
    $\frac{1}{2\pi i}\oint z^p\,\mathrm{d}\log f$ give the zeros as the
    roots of a polynomial (Delves and Lyness, Math. Comp. **21**, 543
    (1967)), which Newton's method polishes.

    Parameters
    ----------
    log_f : callable
        $\log f(z)$; its imaginary part may jump by $2\pi$.
    re_range, im_range : tuple of float
        The rectangle; $f$ must not vanish on its boundary.
    width : float, optional
        Width of the boxes along the real axis.
    step : float, optional
        Initial sampling step along the box edges.

    Returns
    -------
    zeros : array
        Sorted by real part.
    """

    edges = np.arange(re_range[0], re_range[1] + 1e-12, width)
    if edges[-1] < re_range[1] - 1e-12:
        edges = np.append(edges, re_range[1])
    zeros = []
    for x0, x1 in zip(edges[:-1], edges[1:], strict=True):
        box = ((x0, x1), tuple(im_range))
        zeros.extend(_box_zeros(log_f, box, _rectangle(log_f, box, step)))
    zeros = np.array(sorted(zeros, key=lambda z: z.real))
    return zeros


# -- classical periodic orbits --------------------------------------------------


def periodic_orbit(scatterer, itinerary):
    r"""The periodic orbit that visits the disks in the order ``itinerary``
    (indices into ``scatterer.centers``, cyclic, no index twice in a row).

    It is the shortest closed path that touches the disks in this order
    (for disks that do not shadow each other, every itinerary has exactly
    one such orbit). Its stability follows from the product of free flight
    and reflection matrices in the transverse coordinates,
    $\begin{pmatrix}1 & \ell\\0 & 1\end{pmatrix}$ and
    $-\begin{pmatrix}1 & 0\\2/(a\cos\varphi) & 1\end{pmatrix}$, with the
    flight length $\ell$ and the angle of incidence $\varphi$.

    Returns
    -------
    length : float
        $L_p$.
    Lambda : float
        The expanding eigenvalue of the monodromy matrix (with its sign).
    points : array of shape (n, 2)
        The bounce points.
    """

    c, a = scatterer.centers[list(itinerary)], scatterer.a
    n = len(c)
    if n < 2 or any(itinerary[i] == itinerary[(i + 1) % n] for i in range(n)):
        raise ValueError("an itinerary needs at least two disks and no disk twice in a row")
    toward = (np.roll(c, -1, 0) + np.roll(c, 1, 0)) / 2 - c
    start = np.arctan2(toward[:, 1], toward[:, 0])

    def length(theta):
        p = c + a * np.c_[np.cos(theta), np.sin(theta)]
        seg = np.roll(p, -1, 0) - p
        dist = np.hypot(*seg.T)
        u = seg / dist[:, None]
        tangent = a * np.c_[-np.sin(theta), np.cos(theta)]
        grad = np.sum(tangent * (np.roll(u, 1, 0) - u), axis=1)  # d/dtheta_i of |p_i - p_{i-1}| + |p_{i+1} - p_i|
        return dist.sum(), grad

    res = minimize(length, start, jac=True, method="BFGS", options={"gtol": 1e-13, "maxiter": 2000})
    theta = res.x
    p = c + a * np.c_[np.cos(theta), np.sin(theta)]
    seg = np.roll(p, -1, 0) - p
    ell = np.hypot(*seg.T)
    normal = np.c_[np.cos(theta), np.sin(theta)]
    cos_phi = np.sum(normal * seg / ell[:, None], axis=1)  # outgoing direction against the normal
    monodromy = np.eye(2)
    for i in range(n):  # leave bounce i, fly, reflect at bounce i + 1
        monodromy = np.array([[1.0, ell[i]], [0.0, 1.0]]) @ monodromy
        monodromy = -np.array([[1.0, 0.0], [2 / (a * cos_phi[(i + 1) % n]), 1.0]]) @ monodromy
    eig = np.linalg.eigvals(monodromy)
    Lambda = float(np.real(eig[np.argmax(np.abs(eig))]))
    return float(ell.sum()), Lambda, p


def trace_rays(scatterer, x, y, angle, max_bounces=1000):
    r"""Follow straight classical rays with specular reflections off the
    disks until they escape.

    Parameters
    ----------
    scatterer : DiskScatterer
    x, y, angle : arrays
        Starting points (outside the disks) and directions of the rays.
    max_bounces : int, optional
        Rays still bouncing after this many reflections are stopped.

    Returns
    -------
    bounces : int array
        Number of reflections of each ray.
    last : float array
        Path length at the last reflection (0 for rays that never hit a
        disk), i.e. the time the ray stays trapped at unit speed.
    """

    pos = np.c_[np.ravel(x), np.ravel(y)].astype(float)
    vel = np.c_[np.cos(np.ravel(angle)), np.sin(np.ravel(angle))]
    n = len(pos)
    bounces, last, travelled = np.zeros(n, dtype=int), np.zeros(n), np.zeros(n)
    active = np.ones(n, dtype=bool)
    a = scatterer.a
    for _ in range(int(max_bounces)):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        p, v = pos[idx], vel[idx]
        t_hit = np.full((idx.size, len(scatterer.centers)), np.inf)
        for j, c in enumerate(scatterer.centers):
            rel = p - c
            b = np.sum(rel * v, axis=1)
            disc = b**2 - (np.sum(rel**2, axis=1) - a**2)
            t = -b - np.sqrt(np.where(disc > 0, disc, 0.0))
            t_hit[:, j] = np.where((disc > 0) & (t > 1e-10), t, np.inf)
        j = np.argmin(t_hit, axis=1)
        t = t_hit[np.arange(idx.size), j]
        hit = np.isfinite(t)
        active[idx[~hit]] = False
        idx, p, v, t, j = idx[hit], p[hit], v[hit], t[hit], j[hit]
        p = p + t[:, None] * v
        normal = (p - scatterer.centers[j]) / a
        v = v - 2 * np.sum(v * normal, axis=1)[:, None] * normal
        pos[idx], vel[idx] = p, v
        travelled[idx] += t
        last[idx] = travelled[idx]
        bounces[idx] += 1
    return bounces, last


def _necklaces(n):
    """Primitive binary necklaces of length n, as tuples (lexicographically least rotation)."""
    out = []
    for w in itertools.product((0, 1), repeat=n):
        rotations = [w[i:] + w[:i] for i in range(n)]
        if w == min(rotations) and len(set(rotations)) == n:
            out.append(w)
    return out


def three_disk_cycles(three_disk, n_max):
    r"""Prime cycles of the three-disk system in the fundamental domain,
    up to ``n_max`` bounces.

    In the fundamental domain (one sixth of the plane) an orbit is a binary
    sequence: 0 for a bounce back to the disk it came from, 1 for a flight
    on to the third disk (Cvitanović and Eckhardt 1989). Each binary prime
    cycle $\tilde p$ unfolds to a full-space orbit of $h = 1, 2$ or 3 times
    its length, and the symmetry element $g$ that maps its start to its
    end: the identity, a reflection ($h = 2$) or a rotation ($h = 3$).

    Returns
    -------
    cycles : list of dict
        With keys ``word`` (the binary word), ``n`` (bounces), ``length``
        $\tilde L$ and ``Lambda`` $\tilde\Lambda$ of the fundamental cycle,
        ``itinerary`` of the full-space orbit, ``h`` and ``group`` ('e',
        'reflection' or 'rotation').
    """

    cycles = []
    for n in range(1, int(n_max) + 1):
        for word in _necklaces(n):
            prev, cur, itinerary = 0, 1, []
            for h in range(1, 4):  # noqa: B007 (h is the number of repetitions)
                for s in word:
                    nxt = prev if s == 0 else 3 - prev - cur
                    itinerary.append(cur)
                    prev, cur = cur, nxt
                if (prev, cur) == (0, 1):
                    break
            L, Lam, _ = periodic_orbit(three_disk, itinerary)
            n_zeros = word.count(0)
            if h == 1:
                group = "e"
            elif h == 2:
                group = "reflection"
            else:
                group = "rotation"
            sign = np.sign(Lam) if h == 1 else 1.0
            cycles.append(
                {
                    "word": "".join(map(str, word)),
                    "n": n,
                    "length": L / h,
                    "Lambda": sign * abs(Lam) ** (1 / h),
                    "itinerary": itinerary,
                    "h": h,
                    "group": group,
                    "n_zeros": n_zeros,
                }
            )
    return cycles


def cycle_expansion(cycles, weight, n_max=None):
    r"""The curvature expansion of $1/\zeta = \prod_p(1 - t_p)$, truncated at
    ``n_max`` bounces (by default the longest cycle given).

    ``weight(cycle)`` returns $t_p$ (a number or an array, e.g. over $k$).
    The product is expanded as a power series in a bookkeeping variable $z$
    that counts bounces, $t_p \to z^{n_p}t_p$; the terms up to $z^{n_\max}$
    are summed at $z = 1$. Long cycles then enter only as differences
    from shadowing combinations of shorter ones (the curvature
    corrections), which makes the series converge quickly.
    """

    n_max = max(c["n"] for c in cycles) if n_max is None else int(n_max)
    t0 = np.asarray(weight(cycles[0]))
    poly = [np.ones_like(t0, dtype=complex)] + [np.zeros_like(t0, dtype=complex) for _ in range(n_max)]
    for c in cycles:
        if c["n"] > n_max:
            continue
        t = np.asarray(weight(c), dtype=complex)
        for order in range(n_max, c["n"] - 1, -1):  # multiply by (1 - z^n t)
            poly[order] = poly[order] - t * poly[order - c["n"]]
    return sum(poly)
