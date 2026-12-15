"""Chapter 13: Hong-Ou-Mandel interference in the (x1, x2) plane."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np

import so_schroedinger as so
from so_schroedinger import twoparticles as tp

k0, sb = 2.0, 0.25


def trans(V0, k):
    xs = np.linspace(-3, 3, 6000)
    dxs = xs[1] - xs[0]
    Vs = V0 * np.exp(-(xs**2) / (2 * sb**2))
    E = k**2 / 2
    psi, dpsi = np.exp(1j * k * xs[-1]), 1j * k * np.exp(1j * k * xs[-1])
    for i in range(len(xs) - 1, 0, -1):
        dpsi -= 2 * (Vs[i] - E) * psi * dxs
        psi -= dpsi * dxs
    a = 0.5 * (psi + dpsi / (1j * k)) * np.exp(-1j * k * xs[0])
    return 1 / abs(a) ** 2


lo, hi = 0.1, 20.0
for _ in range(40):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if trans(mid, k0) > 0.5 else (lo, mid)
V0 = (lo + hi) / 2
print("V0 for T=1/2:", V0)

size = ((-40.0, 40.0), (-40.0, 40.0))
N = 512
pot = tp.TwoParticlePotential(so.GaussBarrier1d(x0=0.0, V0=V0, sigma=sb))
start = tp.ProductState(so.Gaussian1d(-15.0, 4.0, k0), so.Gaussian1d(15.0, 4.0, -k0))
cases = [("distinguishable", None), ("bosons", tp.bosons), ("fermions", tp.fermions)]
fig, axes = plt.subplots(1, 4, figsize=(bs.FULL, 1.65), gridspec_kw=dict(wspace=0.05))
prop = so.SplitOperator()
for i, (name, proj) in enumerate(cases):
    grid = so.Grid2d(size, N, pot, start)
    if proj is not None:
        psi = proj(np.array(grid.psi))
        grid.psi = psi / np.sqrt(np.sum(abs(psi) ** 2) * grid.dx * grid.dy)
    if i == 0:
        ax = axes[0]
        ax.imshow(
            abs(np.array(grid.psi).T) ** 2, origin="lower", extent=(*size[0], *size[1]), cmap="magma", rasterized=True
        )
        ax.set_title("before")
    prop.propagate(grid, 0.01, 1500)
    ax = axes[i + 1]
    ax.imshow(
        abs(np.array(grid.psi).T) ** 2, origin="lower", extent=(*size[0], *size[1]), cmap="magma", rasterized=True
    )
    ax.set_title(name)
for ax in axes:
    ax.axvline(0, color=bs.SKY, lw=0.4)
    ax.axhline(0, color=bs.SKY, lw=0.4)
    ax.set_xlim(-35, 35)
    ax.set_ylim(-35, 35)
    ax.set_xticks([])
    ax.set_yticks([])
axes[0].set_xlabel("$x_1$")
axes[0].set_ylabel("$x_2$")
bs.save(fig, "ch13_hom")
