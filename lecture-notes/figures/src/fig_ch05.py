"""Chapter 5: a quantum carpet on a ring."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np

import so_schroedinger as so

L = 1.0
N = 512
T_rev = L**2 / np.pi
grid = so.Grid1d((0.0, L), N, so.ConstantPotential(0.0), so.Gaussian1d(L / 2, L / 40, 0.0))
x = grid.x_vals
n_frames = 600
dt = T_rev / n_frames
prop = so.SplitOperator()
rho = []
snap = {}
for i in range(n_frames + 1):
    rho.append(abs(grid.psi) ** 2)
    for q in (2, 3, 4):
        if i == n_frames // q:
            snap[q] = abs(grid.psi) ** 2
    if i < n_frames:
        prop.propagate(grid, dt, 1)  # free motion: one step is exact
rho = np.array(rho)

fig, (a, b) = plt.subplots(1, 2, figsize=(bs.FULL, 2.4), gridspec_kw=dict(wspace=0.3, width_ratios=[1.1, 1]))
a.imshow(
    rho.T,
    origin="lower",
    aspect="auto",
    extent=(0, 1, 0, L),
    cmap="magma",
    vmax=np.percentile(rho, 99.5),
    rasterized=True,
)
a.set_xlabel(r"$t/T_\mathrm{rev}$")
a.set_ylabel("$x/L$")
bs.label(a, "a", x=-0.2)
for i, q in enumerate((2, 3, 4)):
    b.plot(x, snap[q] / rho[0].max() + 1.1 * i, color=bs.CYCLE[i])
    b.text(0.6, 1.1 * i + 0.5, rf"$T_\mathrm{{rev}}/{q}$", fontsize=8)
b.set_xlabel("$x/L$")
b.set_yticks([])
b.set_ylabel(r"$|\psi|^2$")
bs.label(b, "b", x=-0.08)
bs.save(fig, "ch05_talbot")
