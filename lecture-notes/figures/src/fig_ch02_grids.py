"""Chapter 2: what the grid does to a wave -- wrap-around, absorbers, momentum aliasing."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np

import so_schroedinger as so

X = 40.0
fig, axes = plt.subplots(1, 3, figsize=(bs.FULL, 2.4), gridspec_kw=dict(wspace=0.38))
barrier = so.GaussBarrier1d(x0=0.0, V0=1.2, sigma=0.6)
for ax, absorb, lab, title in zip(axes[:2], [False, True], "ab", ["periodic box", "with absorber"], strict=True):
    absorber = so.ManolopoulosAbsorber1d(0.5, -X, X, delta=0.2) if absorb else None
    grid = so.Grid1d((-X, X), 1024, barrier, so.Gaussian1d(-15.0, 2.0, 1.6), absorber=absorber)
    rho, t = bs.evolve(grid, 0.02, 10, 300)
    bs.carpet(ax, rho, (-X, X, 0, t[-1]), log=1e-4)
    ax.set_title(title)
    bs.label(ax, lab, x=-0.34, y=1.12)

# (c) a constant force accelerates the packet until its momentum reaches the
# edge of the grid, k = pi/dx, where it reappears at -pi/dx
grid = so.Grid1d((-X, X), 256, so.LinearPotential1d(-0.25), so.Gaussian1d(0.0, 3.0, 0.0))
psi, t = bs.evolve(grid, 0.02, 10, 400, field="psi")
phi = np.fft.fftshift(np.abs(np.fft.fft(psi, axis=1)) ** 2, axes=1)
k = np.fft.fftshift(grid.k_vals)
c = axes[2]
bs.carpet(c, phi, (k[0], k[-1], 0, t[-1]), xlabel="$k$")
kmax = np.pi / grid.dx
c.axvline(kmax, color="w", lw=0.5, ls=":")
c.axvline(-kmax, color="w", lw=0.5, ls=":")
c.set_title("momentum grid")
bs.label(c, "c", x=-0.34, y=1.12)
bs.save(fig, "ch02_grids")
