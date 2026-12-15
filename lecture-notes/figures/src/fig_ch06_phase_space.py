"""Chapter 6: a Wigner function winding up in an anharmonic well, and Bohm
trajectories through two-packet interference."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np

import so_schroedinger as so
from so_schroedinger import bohm, phasespace

V = so.FunctionPotential(lambda x: x**4 / 40)
grid = so.Grid1d((-15.0, 15.0), 512, V, so.Gaussian1d(4.0, 0.7, 0.0))
prop = so.SplitOperator()
times = [0.0, 2.5, 7.0, 30.0]
fig, axes = plt.subplots(1, 4, figsize=(bs.FULL, 1.75), gridspec_kw=dict(wspace=0.06))
dt = 0.005
for ax, ts in zip(axes, times, strict=True):
    prop.propagate(grid, dt, int(round((ts - grid.t) / dt)))
    x, p, W = phasespace.wigner(grid, x_lim=(-6.5, 6.5), p_lim=(-5, 5))
    m = abs(W).max()
    ax.imshow(
        W.T,
        origin="lower",
        aspect="auto",
        extent=(x[0], x[-1], p[0], p[-1]),
        cmap="RdBu_r",
        vmin=-m,
        vmax=m,
        rasterized=True,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.04, 0.94, f"$t = {ts:g}$", transform=ax.transAxes, va="top")
axes[0].set_ylabel("$p$")
axes[0].set_xlabel("$x$")
bs.save(fig, "ch06_wigner_movie")

# Bohm trajectories: two packets overlap and the trajectories avoid the nodes
X = 60.0
g1, g2 = so.Gaussian1d(-5.0, 0.8, 0.0), so.Gaussian1d(5.0, 0.8, 0.0)
grid = so.Grid1d((-X, X), 2048, so.ConstantPotential(0.0), g1)
x = grid.x_vals
both = g1.psi(x) + g2.psi(x)
grid.psi = both / np.sqrt(np.sum(abs(both) ** 2) * grid.dx)
rho0 = abs(np.array(grid.psi)) ** 2
cdf = np.cumsum(rho0) * grid.dx
starts = np.interp(np.linspace(0.01, 0.99, 34), cdf, x)
dt, every, nframes = 0.01, 4, 400
traj = [starts.copy()]
frames = []
q = starts.copy()
for _ in range(nframes):
    frames.append(abs(np.array(grid.psi)) ** 2)
    for _ in range(every):
        v = np.real(bohm.velocity_field(grid))
        q = q + dt * np.interp(q, x, v)
        prop.propagate(grid, dt, 1)
    traj.append(q.copy())
traj = np.array(traj)
t = np.arange(nframes + 1) * dt * every
fig, ax = plt.subplots(figsize=(bs.FULL, 2.4))
bs.carpet(ax, np.array(frames).T ** 0.35, (0, t[-2], x[0], x[-1]), cmap="Greys", xlabel="$t$", ylabel="$x$")
ax.plot(t[:-1], traj[:-1], color=bs.ORANGE, lw=0.5)
ax.set_xlim(0, t[-2])
ax.set_ylim(-40, 40)
bs.save(fig, "ch06_bohm")

# Bohm trajectories in a Talbot carpet: a periodic grating of slits, one period shown
d = 4.0
n_cells = 8
X = d * n_cells / 2
grid = so.Grid1d((-X, X), 2048, so.ConstantPotential(0.0), so.Gaussian1d(0.0, 1.0, 0.0))
x = grid.x_vals
psi0 = sum(np.exp(-((x - (j + 0.5) * d) ** 2) / (2 * 0.25**2)) for j in range(-n_cells // 2, n_cells // 2))
grid.psi = psi0 / np.sqrt(np.sum(abs(psi0) ** 2) * grid.dx)
T_talbot = d**2 / np.pi
nframes, every = 400, 4
dt = T_talbot / (nframes * every)
cell = (x >= 0) & (x < d)
rho0 = abs(np.array(grid.psi)) ** 2
cdf = np.cumsum(np.where(cell, rho0, 0)) * grid.dx
cdf /= cdf[-1]
q = np.interp(np.linspace(0.01, 0.99, 45), cdf, x)
frames, traj = [], [q.copy()]
for _ in range(nframes):
    frames.append(abs(np.array(grid.psi)) ** 2)
    for _ in range(every):
        v = np.real(bohm.velocity_field(grid))
        q = q + dt * np.interp(q, x, v)
        prop.propagate(grid, dt, 1)
    traj.append(q.copy())
frames = np.array(frames)
traj = np.array(traj)
fig, ax = plt.subplots(figsize=(bs.FULL, 2.6))
ax.imshow(
    frames[:, cell] ** 0.5,
    origin="lower",
    aspect="auto",
    extent=(0, d, 0, 1),
    cmap="magma",
    rasterized=True,
)
tt = np.arange(nframes + 1) / nframes
ax.plot(traj[:-1], tt[:-1], color="w", lw=0.3, alpha=0.85)
ax.set_xlim(0, d)
ax.set_xlabel("$x/d$ (one period of the grating)")
ax.set_xticks([0, d / 2, d], ["0", r"$\frac12$", "1"])
ax.set_ylabel(r"$t/T_\mathrm{T}$")
bs.save(fig, "ch06_bohm_talbot")
