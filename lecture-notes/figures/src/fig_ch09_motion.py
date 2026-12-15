"""Chapter 9: transporting a particle with a moving trap, and cyclotron orbits
and E x B drift in a magnetic field."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np

import so_schroedinger as so

D = 10.0


def ramp(t, T):
    s = np.clip(t / T, 0, 1)
    return D * (10 * s**3 - 15 * s**4 + 6 * s**5)


fig, axes = plt.subplots(1, 3, figsize=(bs.FULL, 2.3), gridspec_kw=dict(wspace=0.32))
for ax, T, lab in zip(axes, [2.0, 6.0, 25.0], "abc", strict=True):
    pot = so.FunctionPotential(lambda x, t, T=T: 0.5 * (x - ramp(t, T)) ** 2, time_dependent=True)
    grid = so.Grid1d((-12.0, 32.0), 768, pot, so.Gaussian1d(0.0, 1.0, 0.0))
    t_end = 30.0
    rho, t = bs.evolve(grid, 0.01, 10, int(t_end / 0.1))
    bs.carpet(ax, rho, (grid.x_vals[0], grid.x_vals[-1], 0, t[-1]))
    ax.plot(ramp(t, T), t, color="w", lw=0.5, ls=":")
    ax.set_xlim(-3, 22)
    ax.set_title(f"move in $T = {T:g}$")
    bs.label(ax, lab, x=-0.3, y=1.13)
bs.save(fig, "ch09_transport")

# stroboscopic snapshots of a packet in a magnetic field
size = ((-28.0, 28.0), (-28.0, 28.0))
fig, axes = plt.subplots(1, 2, figsize=(bs.FULL, 2.4), gridspec_kw=dict(wspace=0.08, width_ratios=[1, 2.2]))
for ax, E, title, n_per in zip(
    axes, [0.0, 1.5], ["cyclotron orbit", r"$\vec E \times \vec B$ drift"], [1, 3], strict=True
):
    pot = so.FunctionPotential(lambda r, E=E: E * r[1])
    x0 = 14.0 if E else 0.0
    grid = so.Grid2d(size, 384, pot, so.Gaussian2d(x0, 0.0, 1.41, 1.41, 3.0, 0.0), magnetic_field=1.0)
    prop = so.SplitOperator()
    strobe = np.zeros(grid.grid_samples)
    n_shots = 10 * n_per
    dt_shot = 2 * np.pi * n_per / n_shots
    path = []
    sub = 6
    for i in range(n_shots * sub + 1):
        rho = abs(np.array(grid.psi)) ** 2
        if i % sub == 0:
            strobe = np.maximum(strobe, rho / rho.max())
        path.append((np.sum(grid.X * rho) / rho.sum(), np.sum(grid.Y * rho) / rho.sum()))
        prop.propagate(grid, 0.005, int(round(dt_shot / sub / 0.005)))
    path = np.array(path)
    ax.imshow(strobe.T, origin="lower", extent=(*size[0], *size[1]), cmap="magma", rasterized=True)
    ax.plot(path[:, 0], path[:, 1], color=bs.SKY, lw=0.5, ls=":")
    ax.set_xlim(max(path[:, 0].min() - 4.5, size[0][0]), min(path[:, 0].max() + 4.5, size[0][1]))
    ax.set_ylim(path[:, 1].min() - 3.5, path[:, 1].max() + 3.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)
bs.save(fig, "ch09_cyclotron")
