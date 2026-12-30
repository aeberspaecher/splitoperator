"""Chapter 15: Bohr-Sommerfeld levels, uniform WKB states and length spectra."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ai_zeros, jn_zeros

import so_schroedinger as so
from so_schroedinger import wkb
from so_schroedinger.disks import ThreeDisk
from so_schroedinger.traces import gutzwiller_terms, length_spectrum, windowed_trace

# --- (a) errors of Bohr-Sommerfeld levels, (b) a uniform WKB state, as in notebook 54
n_levels = 12
quartic = so.FunctionPotential(lambda x: x**4)
gravity = so.FunctionPotential(lambda x: x)
grid = so.Grid1d((-7, 7), 2048, quartic, so.Gaussian1d(0, 1, 0))
energies, states = so.diagonalize(grid, n_levels)
bouncer = -ai_zeros(n_levels)[0] / 2 ** (1 / 3)
n = np.arange(n_levels)

fig, (a, b) = plt.subplots(1, 2, figsize=(bs.FULL, 2.2), gridspec_kw=dict(wspace=0.32))
cases = [
    ("quartic, $\\mu = 2$", quartic, (-7, 7), (False, False), None, energies, "o", bs.BLUE),
    ("bouncer, $\\mu = 3$", gravity, (0, 60), (True, False), None, bouncer, "s", bs.ORANGE),
    ("bouncer, $\\mu = 2$ (wrong)", gravity, (0, 60), (True, False), 2, bouncer, "x", bs.GREY),
]
for label, pot, xr, walls, mu, exact, marker, color in cases:
    kw = {} if mu is None else dict(maslov=mu)
    E = wkb.bohr_sommerfeld(pot, n_levels, xr, walls=walls, **kw)
    a.semilogy(n, np.abs(E - exact) / exact, marker + "-", color=color, ms=3, lw=0.8, label=label)
a.set_xlabel("$n$")
a.set_ylabel(r"relative error of $E_n$")
a.set_ylim(1e-5, 1)
a.legend(loc="upper right", fontsize=7)
bs.label(a, "a", x=-0.24)

x = grid.x_vals
exact = np.real(states[10])
exact *= np.sign(exact[np.argmax(np.abs(exact) > 1e-2)])
E10 = wkb.bohr_sommerfeld(quartic, 11, (-7, 7))[10]
uniform = wkb.wkb_state(quartic, E10, x, (-7, 7))
primitive = wkb.wkb_state(quartic, E10, x, (-7, 7), uniform=False)
tp = wkb.turning_points(quartic, E10, (-7, 7))[-1]
b.plot(x, exact, color="k", lw=2.2, label="exact")
b.plot(x, uniform, color=bs.ORANGE, lw=0.9, label="uniform (Airy)")
b.plot(x, primitive, "--", color=bs.BLUE, lw=0.9, label="primitive")
b.axvline(tp, color=bs.GREY, lw=0.5)
b.set_xlim(0.4, tp + 0.6)
b.set_ylim(-1.3, 1.3)
b.set_xlabel("$x$")
b.set_ylabel(r"$\psi_{10}(x)$")
b.legend(loc="lower left", fontsize=7, ncol=1)
bs.label(b, "b", x=-0.2)
bs.save(fig, "ch15_wkb")

# --- length spectra: the circle (Berry-Tabor) and three disks (Gutzwiller), as in notebook 56
k_max = 200.0
circle = []
for m in range(int(k_max) + 1):
    z = jn_zeros(m, int((k_max - m) / np.pi) + 5)
    circle += list(z[z < k_max]) * (1 if m == 0 else 2)
circle = np.sort(circle)
lengths = np.arange(0.5, 11.5, 0.002)
fig, (a, b) = plt.subplots(2, 1, figsize=(bs.FULL, 3.6), gridspec_kw=dict(hspace=0.45))
for kw, color in zip([(40.0, 100.0), (140.0, 200.0)], (bs.BLUE, bs.ORANGE), strict=True):
    a.plot(
        lengths,
        np.abs(length_spectrum(circle, lengths, kw)),
        color=color,
        lw=0.7,
        label=rf"${kw[0]:.0f} < k < {kw[1]:.0f}$",
    )
for w, v in [(2, 1), (3, 1), (5, 2), (7, 2)]:
    L = 2 * w * np.sin(np.pi * v / w)
    a.annotate(f"$({w},{v})$", (L, 228), ha="center", fontsize=7)
a.set_xlim(0.5, 11.5)
a.set_ylim(0, 250)
a.set_xlabel("$L$")
a.set_ylabel("$|S(L)|$")
a.legend(loc="upper left", fontsize=7)
bs.label(a, "a", x=-0.09)

three = ThreeDisk(6.0)
res = three.stored_resonances()
cycles = three.cycles(8)
lengths = np.arange(3.0, 17.5, 0.002)
kwin = (20.0, 790.0)
ex = np.abs(length_spectrum(res, lengths, kwin))
Lp, Ap = gutzwiller_terms(cycles, 17.5)
tr = np.abs(windowed_trace(Lp, Ap, lengths, kwin))
b.plot(lengths, ex, color="k", lw=0.8, label="exact resonances")
b.plot(lengths, tr, "--", color=bs.ORANGE, lw=0.8, label="trace formula")
for c in cycles:
    if c["length"] < 17 and c["n"] <= 2:
        top = ex[np.abs(lengths - c["length"]) < 0.01].max()
        b.annotate(c["word"], (c["length"], top + 3), ha="center", fontsize=7)
b.set_xlim(3, 17.5)
b.set_ylim(0, 100)
b.set_xlabel(r"$L$ (fundamental domain)")
b.set_ylabel("$|S(L)|$")
b.legend(loc="upper right", fontsize=7)
bs.label(b, "b", x=-0.09)
bs.save(fig, "ch15_length_spectra")
