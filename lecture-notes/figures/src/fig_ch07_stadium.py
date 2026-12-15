"""Chapter 7: a packet in a circle and in a stadium billiard -- regular and chaotic."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np

import so_schroedinger as so

size = ((-14.0, 14.0), (-14.0, 14.0))
N = 384
pots = {
    "circle": so.StadiumPotential2d(0.0, 8.0, 40.0, w=0.15),
    "stadium": so.StadiumPotential2d(5.0, 6.5, 40.0, w=0.15),
}
times = [0.0, 6.0, 40.0]
fig, axes = plt.subplots(2, 3, figsize=(bs.FULL, 3.9), gridspec_kw=dict(wspace=0.04, hspace=0.06))
prop = so.SplitOperator()
dt = 0.005
for row, (name, pot) in zip(axes, pots.items(), strict=True):
    grid = so.Grid2d(size, N, pot, so.Gaussian2d(-2.0, 1.5, 1.0, 1.0, 4.0, 2.0))
    for ax, ts in zip(row, times, strict=True):
        prop.propagate(grid, dt, int(round((ts - grid.t) / dt)))
        rho = abs(np.array(grid.psi).T) ** 2
        ax.imshow(rho**0.5, origin="lower", extent=(*size[0], *size[1]), cmap="magma", rasterized=True)
        ax.contour(grid.x_vals, grid.y_vals, np.real(grid.V).T, levels=[20.0], colors=[bs.SKY], linewidths=0.5)
        ax.set_xlim(-12, 12)
        ax.set_ylim(-9, 9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.03, 0.95, f"$t = {ts:g}$", color="w", transform=ax.transAxes, va="top")
    row[0].set_ylabel(name)
bs.save(fig, "ch07_stadium")
