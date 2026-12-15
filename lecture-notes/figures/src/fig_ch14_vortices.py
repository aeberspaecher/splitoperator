"""Chapter 14: a vortex lattice in a rotating condensate."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np

import so_schroedinger as so

size = ((-10.0, 10.0), (-10.0, 10.0))
fig, axes = plt.subplots(1, 4, figsize=(bs.FULL, 1.6), gridspec_kw=dict(wspace=0.05))
for i, Om in enumerate([0.0, 0.5, 0.75, 0.9]):  # noqa: B007
    grid = so.Grid2d(size, 192, so.HarmOscPot2d(1.0), so.Gaussian2d(0.3, 0.2, 2.0, 2.0), g=600.0, rotation=Om)
    so.ground_state(grid, dt=0.005, tol=1e-9, max_steps=30000, rng=i)
    rho = abs(np.array(grid.psi).T) ** 2
    axes[i].imshow(rho, origin="lower", extent=(*size[0], *size[1]), cmap="magma", rasterized=True)
    axes[i].set_xlim(-7, 7)
    axes[i].set_ylim(-7, 7)
    axes[i].set_xticks([])
    axes[i].set_yticks([])
    axes[i].set_title(rf"$\Omega = {Om:g}\,\omega$")
bs.save(fig, "ch14_vortex_lattice")
