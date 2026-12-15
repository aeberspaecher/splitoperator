"""Chapter 14: colliding dark solitons."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np

import so_schroedinger as so
from so_schroedinger import bec

# two grey solitons on a uniform background collide and pass through each other
X = 40.0
grid = so.Grid1d((-X, X), 1024, so.ConstantPotential(0.0), so.Gaussian1d(0.0, 1.0, 0.0), g=80.0)
grid.psi = np.ones(1024) / np.sqrt(2 * X) + 0j
bec.imprint_dark_soliton(grid, -10.0, v=0.5)
bec.imprint_dark_soliton(grid, 10.0, v=-0.5)
bec.imprint_dark_soliton(grid, 25.0, v=0.0)
psi, t = bs.evolve(grid, 0.003, 27, 500, field="psi")
psi = psi * np.exp(1j * 1.0 * t[:, None])  # remove the global phase e^{-i mu t}, mu = g n = 1
fig, axes = plt.subplots(1, 2, figsize=(bs.FULL, 2.4), gridspec_kw=dict(wspace=0.28))
x = grid.x_vals
bs.carpet(axes[0], abs(psi) ** 2, (x[0], x[-1], 0, t[-1]), cmap="magma")
axes[0].set_title("density")
axes[1].imshow(
    bs.phase_rgb(psi / abs(psi).max(), 1.0, gamma=1.0),
    origin="lower",
    aspect="auto",
    extent=(x[0], x[-1], 0, t[-1]),
    rasterized=True,
)
axes[1].set_xlabel("$x$")
axes[1].set_ylabel("$t$")
axes[1].set_title("phase")
for ax, lab in zip(axes, "ab", strict=True):
    bs.label(ax, lab, x=-0.2, y=1.1)
bs.save(fig, "ch14_solitons")
