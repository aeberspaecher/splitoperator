"""Chapter 5: a 2D packet through a double slit, and the free-falling Airy packet."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np

import so_schroedinger as so

size = ((-20.0, 80.0), (-40.0, 40.0))
d, w = 6.0, 1.2  # slit separation and width


def wall(r):
    x, y = r
    in_wall = np.abs(x) < 0.5
    slit = (np.abs(y - d / 2) < w / 2) | (np.abs(y + d / 2) < w / 2)
    return 50.0 * (in_wall & ~slit)


grid = so.Grid2d(
    size,
    (640, 512),
    so.FunctionPotential(wall),
    so.Gaussian2d(-10.0, 0.0, 3.0, 8.0, 3.0, 0.0),
    absorber=so.BoundaryAbsorber2d(size, 4.0, 0.5),
)
prop = so.SplitOperator()
dt = 0.01
fig, axes = plt.subplots(1, 3, figsize=(bs.FULL, 2.1), gridspec_kw=dict(wspace=0.06))
for ax, ts in zip(axes, [3.5, 9.0, 17.0], strict=True):
    prop.propagate(grid, dt, int(round((ts - grid.t) / dt)))
    rho = abs(np.array(grid.psi).T) ** 2
    vmax = rho[:, grid.x_vals > 1.0].max() if ts > 4 else rho.max()
    ax.imshow(
        (rho / vmax) ** 0.5, origin="lower", extent=(*size[0], *size[1]), cmap="magma", vmin=0, vmax=1, rasterized=True
    )
    ax.axvline(0, color=bs.SKY, lw=0.6)
    ax.set_xlim(-12, 62)
    ax.set_ylim(-32, 32)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.03, 0.95, f"$t = {ts:g}$", color="w", transform=ax.transAxes, va="top")
bs.save(fig, "ch05_double_slit")

# Airy packet: accelerates and does not spread, with no force acting
X = 80.0
grid = so.Grid1d((-X, X), 4096, so.ConstantPotential(0.0), so.AiryPacket1d(-20.0, 1.0, a=0.08))
rho, t = bs.evolve(grid, 0.01, 6, 300)
g2 = so.Grid1d((-X, X), 4096, so.ConstantPotential(0.0), so.Gaussian1d(-20.0, 2.0, 0.0))
rho2, _ = bs.evolve(g2, 0.01, 6, 300)
fig, axes = plt.subplots(1, 2, figsize=(bs.FULL, 2.3), gridspec_kw=dict(wspace=0.3))
for ax, r, title, lab in zip(axes, [rho2, rho], ["Gaussian", "Airy"], "ab", strict=True):
    bs.carpet(ax, r**0.6, (-X, X, 0, t[-1]))
    ax.set_xlim(-40, 20)
    ax.set_title(title)
    bs.label(ax, lab, x=-0.2, y=1.1)
axes[1].plot(-20 + t**2 / 4, t, color="w", lw=0.5, ls=":")
bs.save(fig, "ch05_airy")
