"""Chapter 1: phase-coloured space-time carpets of free packets."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np

import so_schroedinger as so

L = 40.0
fig, axes = plt.subplots(1, 2, figsize=(bs.FULL, 2.6), gridspec_kw=dict(wspace=0.28))

# (a) one packet: drift, spreading and the chirp of the phase
grid = so.Grid1d((-L, L), 2048, so.ConstantPotential(0.0), so.Gaussian1d(-12.0, 0.7, 1.5))
psi, t = bs.evolve(grid, 0.01, 5, 320, field="psi")
x = grid.x_vals
a = axes[0]
a.imshow(
    bs.phase_rgb(psi, gamma=0.5), origin="lower", aspect="auto", extent=(x[0], x[-1], t[0], t[-1]), rasterized=True
)
a.plot(-12 + 1.5 * t, t, color="w", lw=0.5, ls=":")
a.set_xlim(-25, 25)
a.set_xlabel("$x$")
a.set_ylabel("$t$")
bs.label(a, "a", x=-0.2)

# (b) two packets that meet: fringes appear where they overlap
psi0 = so.Gaussian1d(-12.0, 1.5, 2.0)
psi1 = so.Gaussian1d(12.0, 1.5, -2.0)
grid = so.Grid1d((-L, L), 2048, so.ConstantPotential(0.0), psi0)
both = psi0.psi(x) + psi1.psi(x)
grid.psi = both / np.sqrt(np.sum(abs(both) ** 2) * grid.dx)
psi, t = bs.evolve(grid, 0.01, 3, 400, field="psi")
b = axes[1]
b.imshow(
    bs.phase_rgb(psi, gamma=0.5), origin="lower", aspect="auto", extent=(x[0], x[-1], t[0], t[-1]), rasterized=True
)
b.set_xlim(-25, 25)
b.set_xlabel("$x$")
b.set_ylabel("$t$")
bs.label(b, "b", x=-0.2)
bs.phase_wheel(b, size=0.13, loc=(0.84, 0.04))
bs.save(fig, "ch01_carpets")

# Harmonic trap: coherent and squeezed states
fig, axes = plt.subplots(1, 3, figsize=(bs.FULL, 2.3), gridspec_kw=dict(wspace=0.32))
trap = so.HarmOscPot(1.0)
for ax, sig, lab, title in zip(
    axes, [1.0, 0.4, 2.2], "abc", ["coherent", r"squeezed in $x$", r"squeezed in $p$"], strict=True
):
    grid = so.Grid1d((-12.0, 12.0), 512, trap, so.Gaussian1d(4.0, sig, 0.0))
    rho, t = bs.evolve(grid, 0.01, 4, 400)
    x = grid.x_vals
    bs.carpet(ax, rho, (x[0], x[-1], t[0], t[-1]), cmap="magma")
    ax.plot(4 * np.cos(t), t, color="w", lw=0.5, ls=":")
    ax.set_xlim(-7, 7)
    ax.set_title(title)
    bs.label(ax, lab, x=-0.3, y=1.13)
bs.save(fig, "ch01_trap_carpets")
