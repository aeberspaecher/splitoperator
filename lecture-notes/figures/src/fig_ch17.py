"""Chapter 17: the whispering gallery as tunneling, and the limacon's directional emission."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import root
from scipy.special import h1vp, hankel1, jv, jvp

from so_schroedinger.cavities import Curve, DielectricCavity, ray_far_field, stored_resonances

# --- a dielectric disk: the radial Helmholtz equation as a Schroedinger equation
n_disk, m = 2.0, 12


def condition(k):
    return n_disk * jvp(m, n_disk * k) * hankel1(m, k) - jv(m, n_disk * k) * h1vp(m, k)


sol = root(lambda v: [condition(v[0] + 1j * v[1]).real, condition(v[0] + 1j * v[1]).imag], [7.2, -0.001], tol=1e-14)
k = sol.x[0] + 1j * sol.x[1]
print(f"disk resonance m = {m}, n = {n_disk}: k = {k:.8f}, Q = {-k.real / (2 * k.imag):.3g}")

r = np.linspace(0.02, 3.0, 3000)
inside = r < 1
radial = np.where(inside, jv(m, n_disk * k * r) / jv(m, n_disk * k), hankel1(m, k * r) / hankel1(m, k))
kr = k.real
V_eff = np.where(inside, kr**2 * (1 - n_disk**2), 0.0) + m**2 / r**2

fig, (a, b) = plt.subplots(1, 2, figsize=(bs.FULL, 2.4), gridspec_kw=dict(wspace=0.28, width_ratios=[1.3, 1]))
a.plot(r, V_eff / kr**2, color="k", lw=1.0, label=r"$V_\mathrm{eff}(r)/k^2$")
a.axhline(1.0, color=bs.ORANGE, lw=0.9, ls="--")
a.text(2.95, 1.04, r"$E/k^2 = 1$", ha="right", va="bottom", color=bs.ORANGE, fontsize=7)
r_out = m / kr
a.axvspan(1.0, r_out, color=bs.SKY, alpha=0.2, lw=0)
a.text(0.5 * (1 + r_out), 2.4, "barrier", ha="center", fontsize=7)
a.set_ylim(-3.6, 3.0)
a.set_xlim(0, 3)
a.set_xlabel("$r/R$")
a.set_ylabel(r"$V_\mathrm{eff}/k^2$")
ax2 = a.twinx()
ax2.semilogy(r, np.abs(radial) ** 2 * r, color=bs.BLUE, lw=0.9)
ax2.set_ylim(1e-6, 30)
ax2.set_ylabel(r"$r\,|R(r)|^2$", color=bs.BLUE)
ax2.tick_params(axis="y", colors=bs.BLUE)
bs.label(a, "a", x=-0.2)

x = np.linspace(-2.2, 2.2, 500)
X, Y = np.meshgrid(x, x)
rr, ph = np.hypot(X, Y), np.arctan2(Y, X)
rad = np.where(rr < 1, jv(m, n_disk * k * rr) / jv(m, n_disk * k), hankel1(m, k * rr) / hankel1(m, k))
psi = rad * np.cos(m * ph)
b.imshow(
    np.log10(np.abs(psi) ** 2 + 1e-12),
    extent=(x[0], x[-1], x[0], x[-1]),
    origin="lower",
    cmap="inferno",
    vmin=-3.5,
    vmax=0.3,
    rasterized=True,
)
b.add_patch(plt.Circle((0, 0), 1, fill=False, color="w", lw=0.6))
b.add_patch(plt.Circle((0, 0), r_out, fill=False, color="w", lw=0.5, ls="--"))
b.set_xticks([])
b.set_yticks([])
bs.label(b, "b", x=-0.08)
bs.save(fig, "ch17_whispering_gallery")

# --- the limacon: modes, far fields and rays, as in notebook 59
eps, n = 0.43, 3.3
limacon = Curve.limacon(eps)
cav = DielectricCavity(limacon, n)
stored = stored_resonances()
chosen = np.sort_complex(stored["even"][(stored["even"].real > 12) & (stored["even"].real < 13)])
picks = [chosen[np.argmax(chosen.imag)], chosen[np.argmin(np.abs(chosen.imag + 0.05))]]

x = np.linspace(-1.5, 2.4, 330)
y = np.linspace(-1.5, 1.5, 254)
X, Y = np.meshgrid(x, y)
rim = limacon(np.linspace(0, 2 * np.pi, 400))[0]
theta = np.linspace(-np.pi, np.pi, 721)
th_ray, i_ray = ray_far_field(limacon, n, n_rays=60_000, n_bounces=40, skip=10, rng=1)

fig = plt.figure(figsize=(bs.FULL, 3.9))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.8], hspace=0.38, wspace=0.12)
k_all = np.concatenate([stored["even"], stored["odd"]])
ax = fig.add_subplot(gs[0, 0])
ax.scatter(
    k_all.real, k_all.imag, s=0.4, c=np.log10(-k_all.real / (2 * k_all.imag)), cmap="viridis", rasterized=True, lw=0
)
for kk, mk in zip(picks, "os", strict=True):
    ax.plot(kk.real, kk.imag, mk, mfc="none", mec=bs.ORANGE, ms=5, mew=0.9)
ax.set_xlabel(r"$\mathrm{Re}\,kR$")
ax.set_ylabel(r"$\mathrm{Im}\,kR$")
ax.set_xlim(3, 25)
bs.label(ax, "a", x=-0.36)
far = []
for col, (kk, lab) in enumerate(zip(picks, "bc", strict=True)):
    data = cav.boundary_data(kk, "even")
    field = cav.field(kk, X, Y, "even", data=data)
    far.append(cav.far_field(kk, theta, "even", data=data))
    axm = fig.add_subplot(gs[0, col + 1])
    axm.imshow(
        np.log10(np.abs(field) ** 2 / np.abs(field).max() ** 2 + 1e-9),
        extent=(x[0], x[-1], y[0], y[-1]),
        origin="lower",
        cmap="inferno",
        vmin=-5,
        vmax=0,
        rasterized=True,
    )
    axm.plot(*rim, "w", lw=0.5)
    axm.set_xticks([])
    axm.set_yticks([])
    axm.set_title(rf"$kR = {kk.real:.2f}$, $Q = {-kk.real / (2 * kk.imag):.0f}$", fontsize=8)
    bs.label(axm, lab, x=-0.02, y=1.17)
    print(f"mode kR = {kk:.5f}")
axf = fig.add_subplot(gs[1, :])
axf.fill_between(np.degrees(th_ray), i_ray / i_ray.max(), color="0.8", lw=0, label="rays (Fresnel)")
for f, kk, color in zip(far, picks, (bs.BLUE, bs.ORANGE), strict=True):
    axf.plot(np.degrees(theta), f / f.max(), color=color, lw=0.9, label=rf"mode $kR = {kk.real:.2f}$")
axf.set_xlim(-180, 180)
axf.set_xticks(np.arange(-180, 181, 60))
axf.set_ylim(0, 1.05)
axf.set_xlabel(r"far-field angle $\theta$ (degrees)")
axf.set_ylabel("intensity")
axf.legend(loc="upper left", fontsize=7)
bs.label(axf, "d", x=-0.11)
bs.save(fig, "ch17_limacon")
