"""Chapter 13: two particles in a trap, bosons, hard-core bosons, fermions."""
import numpy as np
import matplotlib.pyplot as plt

import bookstyle as bs
import so_schroedinger as so
from so_schroedinger import twoparticles as tp

size = ((-5.0, 5.0), (-5.0, 5.0))
N = 128
trap = so.HarmOscPot(1.0)
start = tp.ProductState(so.Gaussian1d(-1.0, 1.0, 0.0), so.Gaussian1d(1.0, 1.0, 0.0))
cases = [(0.0, tp.bosons), (20.0, tp.bosons), (0.0, tp.fermions)]
dens = []
for g, proj in cases:
    grid = so.Grid2d(size, N, tp.TwoParticlePotential(trap, tp.contact(g, 0.08)), start)
    so.ground_state(grid, projector=proj)
    dens.append(abs(grid.psi) ** 2)

fig, axes = plt.subplots(1, 3, figsize=(bs.FULL, 2.0), gridspec_kw=dict(wspace=0.35))
for ax, d, lab in zip(axes, dens, "abc"):
    ax.imshow(d.T, origin="lower", extent=(*size[0], *size[1]), cmap="magma", rasterized=True)
    ax.plot([-3, 3], [-3, 3], color="w", lw=0.4, ls=":")
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$", labelpad=0)
    bs.label(ax, lab, x=-0.32)
bs.save(fig, "ch13_two_particles")
