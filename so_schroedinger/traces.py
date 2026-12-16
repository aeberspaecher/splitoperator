r"""Periodic orbit theory: trace formulas, length spectra and harmonic
inversion.

Gutzwiller's trace formula writes the density of states of a chaotic
system, $d(k) = \sum_n \delta(k - k_n)$, as a smooth part plus a sum over
the classical periodic orbits $p$ and their repetitions $r$,

$$d_\mathrm{osc}(k) = \frac{1}{\pi}\,\mathrm{Re}\sum_{p, r}
\frac{L_p\,e^{irkL_p - ir\mu_p\pi/2}}{|\det(1 - M_p^r)|^{1/2}},$$

with the length $L_p$, the monodromy matrix $M_p$ and the Maslov index
$\mu_p$ of the orbit (Gutzwiller, J. Math. Phys. **12**, 343 (1971); for
billiards in the wavenumber $k$). It works in both directions:

- *Quantum to classical.* The Fourier transform of the spectrum in $k$, the
  length spectrum :func:`length_spectrum`, has peaks at the lengths of the
  periodic orbits, with heights given by the amplitudes
  (:func:`gutzwiller_terms`, :func:`windowed_trace`).
- *Classical to quantum.* The periodic orbit sum, as a signal in $L$
  (:func:`orbit_signal`), is a sum of damped exponentials $e^{-ik_nL}$
  whose frequencies are the eigenvalues or resonances. Fourier analysis
  needs orbits far longer than the Heisenberg length to resolve them;
  :func:`harmonic_inversion` fits the frequencies from a short signal
  (Main, Mandelshtam and Taylor, Phys. Rev. Lett. **79**, 825 (1997)).

For resonances $k_n$ below the real axis the same holds, with each
$\delta$-peak replaced by a Lorentzian of width $|\mathrm{Im}\,k_n|$.
"""

import numpy as np

__all__ = ["length_spectrum", "gutzwiller_terms", "windowed_trace", "orbit_signal", "harmonic_inversion"]


def _window(x, window):
    if window in (None, "box"):
        return np.ones_like(x)
    if window == "hann":
        return np.sin(np.pi * x) ** 2
    raise ValueError("window must be 'hann' or 'box'")


def length_spectrum(levels, L, k_range=None, window="hann"):
    r"""The length spectrum $\sum_n w(k_n)\,e^{-ik_nL}$ of a list of
    levels or resonances, the Fourier transform of the density of states
    $\sum_n \delta(k - k_n)$ (or of its Lorentzians) times a window $w(k)$.

    Parameters
    ----------
    levels : array_like
        Real eigenvalues $k_n$ or complex resonances.
    L : array_like
        Lengths at which to evaluate it.
    k_range : (float, float), optional
        The window, by default from the smallest to the largest level; levels
        outside it are left out.
    window : {"hann", "box"}
        $w(k) = \sin^2(\pi(k - k_0)/(k_1 - k_0))$, whose side lobes fall
        off fast, or a sharp cut.

    For a resonance $k_n$ below the real axis, $e^{-ik_nL}$ decays with
    $L$, as the transform of a Lorentzian should. Peaks appear at the
    lengths of periodic orbits, with the heights of :func:`windowed_trace`.
    """

    levels = np.asarray(levels, dtype=complex)
    L = np.asarray(L, dtype=float)
    k0, k1 = (levels.real.min(), levels.real.max()) if k_range is None else k_range
    levels = levels[(levels.real >= k0) & (levels.real <= k1)]
    w = _window((levels.real - k0) / (k1 - k0), window)
    out = np.empty(L.shape, dtype=complex)
    flat = L.ravel()
    res = out.reshape(-1)
    for i in range(0, len(flat), 512):  # in chunks, to bound the memory of the outer product
        res[i : i + 512] = np.exp(-1j * np.outer(flat[i : i + 512], levels)) @ w
    return out


def gutzwiller_terms(cycles, L_max, character=None):
    r"""Lengths and amplitudes $A$ of the trace formula,
    $d_\mathrm{osc}(k) = \frac1\pi\mathrm{Re}\sum A\,e^{ikL}$, for all
    prime cycles and their repetitions up to length ``L_max``.

    Parameters
    ----------
    cycles : list of dict
        Prime cycles with keys ``length``, ``Lambda`` (the expanding
        eigenvalue, negative for an inverse hyperbolic orbit) and ``n`` (the
        number of bounces off hard walls, each a phase $-1$), as from
        :func:`so_schroedinger.disks.three_disk_cycles`.
    L_max : float
    character : callable, optional
        ``character(cycle, r)`` multiplies each term, e.g. the character of
        the cycle's symmetry element for a symmetry-reduced spectrum. For
        the A1 sector of three disks it is 1.

    Returns
    -------
    lengths, amplitudes : numpy.ndarray
        $rL_p$ and $A = L_p(-1)^{rn_p}/|(1 - \Lambda_p^r)(1 - \Lambda_p^{-r})|^{1/2}$,
        sorted by length.
    """

    lengths, amps = [], []
    for c in cycles:
        lam = c["Lambda"]
        for r in range(1, int(L_max / c["length"]) + 1):
            amp = c["length"] * (-1) ** (r * c["n"]) / np.sqrt(abs((1 - lam**r) * (1 - lam ** (-r))))
            if character is not None:
                amp = amp * character(c, r)
            lengths.append(r * c["length"])
            amps.append(amp)
    order = np.argsort(lengths)
    return np.array(lengths)[order], np.array(amps)[order]


def _hann_ft(q, k0, k1):
    """int_k0^k1 sin^2(pi (k - k0)/K) exp(i q k) dk, K = k1 - k0."""

    q = np.asarray(q, dtype=float)
    K, a = k1 - k0, 2 * np.pi / (k1 - k0)

    def f(p):  # int_0^K exp(i p x) dx, regular at p = 0
        small = np.abs(p * K) < 1e-8
        ps = np.where(small, 1.0, p)
        return np.where(small, K + 0.5j * p * K**2, (np.exp(1j * ps * K) - 1) / (1j * ps))

    return np.exp(1j * q * k0) * (0.5 * f(q) - 0.25 * f(q + a) - 0.25 * f(q - a))


def windowed_trace(lengths, amplitudes, L, k_range, window="hann"):
    r"""What the trace formula predicts for :func:`length_spectrum`:
    $\frac{1}{2\pi}\sum_j A_j \int w(k)\,e^{ik(L_j - L)}\,dk$, a peak
    of the shape of the window's transform at each orbit length $L_j$
    (terms with $e^{-ikL_j}$, which matter only near $L = -L_j$, are left
    out)."""

    k0, k1 = k_range
    q = np.asarray(lengths)[None, :] - np.asarray(L, dtype=float)[:, None]
    if window == "hann":
        ft = _hann_ft(q, k0, k1)
    elif window in (None, "box"):
        qs = np.where(q == 0, 1.0, q)
        ft = np.where(q == 0, k1 - k0, (np.exp(1j * qs * k1) - np.exp(1j * qs * k0)) / (1j * qs))
    else:
        raise ValueError("window must be 'hann' or 'box'")
    return ft @ np.asarray(amplitudes) / (2 * np.pi)


def orbit_signal(lengths, amplitudes, L, sigma):
    r"""The periodic orbit sum as a signal in $L$: $\sum_j A_j\,g_\sigma(L -
    L_j)$, a Gaussian of width ``sigma`` for each orbit.

    It is the Fourier transform of $d_\mathrm{osc}(k)$ times
    $e^{-\sigma^2k^2/2}$, so it is a sum of $a_n e^{-ik_nL}$ over the
    eigenvalues or resonances, damped by the Gaussian for
    $k \gtrsim 1/\sigma$. :func:`harmonic_inversion` extracts the $k_n$.
    """

    L = np.asarray(L, dtype=float)
    out = np.zeros(L.shape)
    for Lj, Aj in zip(lengths, amplitudes, strict=True):
        near = np.abs(L - Lj) < 8 * sigma
        out[near] += np.real(Aj) * np.exp(-0.5 * ((L[near] - Lj) / sigma) ** 2)
    return out / (np.sqrt(2 * np.pi) * sigma)


def harmonic_inversion(signal, dt, omega_range, t0=0.0, tol=1e-8):
    r"""Frequencies and amplitudes of a signal $c(t) = \sum_n a_n
    e^{-i\omega_n t}$ sampled at $t_0 + j\,\Delta t$: harmonic inversion.

    Unlike a Fourier transform, whose resolution is limited to $2\pi/T$ by
    the length $T$ of the signal, harmonic inversion fits the
    $\omega_n$ (complex, $\mathrm{Im}\,\omega_n < 0$ for decay) and resolves
    lines far closer than that, as long as the signal holds more samples
    than twice the number of lines in the range.

    Uses :func:`pyharminv.harminv` (filter diagonalization; Mandelshtam and
    Taylor, J. Chem. Phys. **107**, 6756 (1997)) if
    `pyharminv <https://github.com/aeberspaecher/pyharminv>`_ is
    installed, and otherwise the matrix pencil method (Hua and Sarkar,
    IEEE Trans. Acoust. Speech Signal Process. **38**, 814 (1990)) with
    the rank set by ``tol``. For a real signal, only lines with
    $\mathrm{Re}\,\omega \ge 0$ are returned, with amplitudes such that
    $c(t) = \mathrm{Re}\sum_n a_n e^{-i\omega_n (t - t_0)}$; amplitudes
    refer to the first sample.

    Returns
    -------
    omega, amplitude : numpy.ndarray
        Sorted by $\mathrm{Re}\,\omega$, inside ``omega_range``.
    """

    signal = np.asarray(signal)
    w0, w1 = omega_range
    try:  # pyharminv (github.com/aeberspaecher/pyharminv), if installed
        import warnings

        from pyharminv import harminv
    except ImportError:
        harminv = None
    if harminv is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = harminv(signal, dt, omega_min=w0, omega_max=w1, tol=tol, t0=t0, allow_growing=True)
        omega, amp = np.asarray(res.omega), np.asarray(res.amplitude)
    else:
        omega, amp = _matrix_pencil(signal.astype(complex), dt, tol)
        if np.isrealobj(signal):
            keep = omega.real >= 0
            omega, amp = omega[keep], 2 * amp[keep]  # c = Re sum a e^{-iwt}
    keep = (omega.real >= w0) & (omega.real <= w1)
    omega, amp = omega[keep], amp[keep]
    order = np.argsort(omega.real)
    return omega[order], amp[order]


def _matrix_pencil(c, dt, tol):
    n = len(c)
    m = n // 2
    Y = np.lib.stride_tricks.sliding_window_view(c, m + 1)  # noqa: N806 (Hankel matrix)
    _, s, vh = np.linalg.svd(Y, full_matrices=False)
    rank = max(1, int(np.sum(s > tol * s[0])))
    v = vh[:rank].T  # its rows span the row space of Y, spanned by the (z^l)_l
    z = np.linalg.eigvals(np.linalg.pinv(v[:-1]) @ v[1:])
    omega = 1j * np.log(z) / dt
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        vander = z[None, :] ** np.arange(n)[:, None]
        norm = np.linalg.norm(vander, axis=0)
        ok = np.isfinite(norm) & (norm > 0)
        amp = np.zeros(len(z), dtype=complex)  # columns scaled to unit norm, so that growing ones do not swamp the fit
        amp[ok] = np.linalg.lstsq(vander[:, ok] / norm[ok], c, rcond=None)[0] / norm[ok]
    return omega, amp
