"""Chapter 16: the three-disk repeller, its resonances and the fractal Weyl law."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from so_schroedinger.disks import ThreeDisk, cycle_expansion, periodic_orbit, real_axis_zeros, trace_rays

three = ThreeDisk(R=6.0)
cycles = three.cycles(8)

# --- (a) periodic orbits, (b) Poincare section coloured by the number of further bounces
fig, (a, b) = plt.subplots(1, 2, figsize=(bs.FULL, 2.45), gridspec_kw=dict(wspace=0.3, width_ratios=[1, 1.45]))
for c in three.centers:
    a.add_patch(plt.Circle(c, three.a, color="0.55", lw=0))
for word, color in [("0", bs.BLUE), ("1", bs.ORANGE), ("01", bs.GREEN), ("001", bs.PURPLE), ("011", bs.SKY)]:
    cyc = next(c for c in cycles if c["word"] == word)
    _, _, pts = periodic_orbit(three, cyc["itinerary"])
    closed = np.vstack([pts, pts[:1]])
    a.plot(*closed.T, color=color, lw=0.9, label=word)
a.set_aspect("equal")
a.set_xlim(-3.2, 4.8)
a.set_ylim(-4.2, 4.2)
a.set_xticks([])
a.set_yticks([])
a.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.02),
    fontsize=7,
    handlelength=1.0,
    ncol=5,
    columnspacing=0.6,
    handletextpad=0.3,
)
bs.label(a, "a", x=-0.05, y=1.08)

n = 900
s = np.linspace(0.65 * np.pi, 1.35 * np.pi, n)
p = np.linspace(-1, 1, n)
S, P = np.meshgrid(s, p)
start = three.centers[0][:, None, None] + (three.a + 1e-9) * np.array([np.cos(S), np.sin(S)])
bounces, _ = trace_rays(three, start[0], start[1], S + np.arcsin(P), max_bounces=10)
bounces = bounces.reshape(S.shape)
im = b.pcolormesh(S / np.pi, P, bounces, cmap="magma", vmax=5, shading="auto", rasterized=True)
cb = fig.colorbar(im, ax=b, pad=0.02)
cb.set_label("further bounces")
b.set_xlabel(r"position on disk 0, $s/\pi$")
b.set_ylabel(r"$\sin\chi$")
bs.label(b, "b", x=-0.22)
bs.save(fig, "ch16_repeller")

# --- resonances: exact (stored) and semiclassical, and the fractal Weyl law


def escape_zeta(s_):
    return cycle_expansion(cycles, lambda c: np.exp(s_ * c["length"]) / abs(c["Lambda"])).real


gamma0 = brentq(escape_zeta, 0, 1)
dim = brentq(lambda beta: cycle_expansion(cycles, lambda c: abs(c["Lambda"]) ** -beta).real, 0.01, 1)
P_half = -brentq(
    lambda s_: cycle_expansion(cycles, lambda c: np.exp(s_ * c["length"]) / abs(c["Lambda"]) ** 0.5).real, 0, 0.5
)
print(f"gamma_0 = {gamma0:.4f}, d_H = {dim:.4f}, P(1/2) = {P_half:.4f}")


def log_zeta_vec(k, n_max=6):
    k = np.asarray(k)
    weight = lambda c: (-1) ** c["n"] * np.exp(1j * k * c["length"]) / np.sqrt(abs(c["Lambda"]))  # noqa: E731
    with np.errstate(over="ignore", invalid="ignore"):
        return np.log(cycle_expansion(cycles, weight, n_max))


stored = three.stored_resonances()
k_sc_max = 6000.0
sc = real_axis_zeros(log_zeta_vec, (0.5, k_sc_max), 0.5)

fig, (a, b) = plt.subplots(1, 2, figsize=(bs.FULL, 2.3), gridspec_kw=dict(wspace=0.33, width_ratios=[1.25, 1]))
sel = stored.real < 60
a.plot(stored.real[sel], stored.imag[sel], "o", color="k", ms=2.5, mfc="none", mew=0.6, label="exact")
sel = sc.real < 60
a.plot(sc.real[sel], sc.imag[sel], "x", color=bs.ORANGE, ms=2.5, mew=0.6, label="semiclassical")
a.axhline(-gamma0 / 2, color=bs.BLUE, ls="--", lw=0.7)
a.axhline(P_half, color=bs.GREEN, ls=":", lw=1.0)
a.text(59, -gamma0 / 2 - 0.035, r"$-\gamma_0/2$", ha="right", va="top", color=bs.BLUE, fontsize=7)
a.text(59, P_half + 0.01, r"$P(\tfrac{1}{2})$", ha="right", va="bottom", color=bs.GREEN, fontsize=7)
a.set_xlim(0, 60)
a.set_ylim(-0.5, 0)
a.set_xlabel(r"$\mathrm{Re}\,k$")
a.set_ylabel(r"$\mathrm{Im}\,k$")
a.legend(loc="lower right", fontsize=7, ncol=1, handletextpad=0.2, columnspacing=0.8)
bs.label(a, "a", x=-0.2)

k_grid = np.geomspace(10, k_sc_max, 300)
for C, color in zip((0.25, 0.35), (bs.ORANGE, bs.BLUE), strict=True):
    n_sc = np.array([np.sum((sc.real < kk) & (sc.imag > -C)) for kk in k_grid])
    k_ex = k_grid[k_grid <= stored.real.max()]
    n_ex = np.array([np.sum((stored.real < kk) & (stored.imag > -C)) for kk in k_ex])
    b.loglog(k_grid, n_sc, color=color, lw=0.9, label=rf"$\mathrm{{Im}}\,k > -{C}$")
    b.loglog(k_ex, n_ex, color=color, lw=3, alpha=0.35)
    print(C, np.polyfit(np.log(k_grid), np.log(n_sc), 1)[0])
ref = 0.5 * k_grid ** (1 + dim)
b.loglog(k_grid, ref, ":", color="k", lw=0.8, label=rf"$k^{{1 + d_H}} = k^{{{1 + dim:.2f}}}$")
b.loglog(k_grid, 0.05 * k_grid**2, "--", color=bs.GREY, lw=0.8, label="$k^2$")
b.set_xlabel(r"$k$")
b.set_ylabel(r"$N(k)$")
b.set_xlim(10, k_sc_max)
b.legend(loc="upper left", fontsize=7)
bs.label(b, "b", x=-0.25)
bs.save(fig, "ch16_resonances")
