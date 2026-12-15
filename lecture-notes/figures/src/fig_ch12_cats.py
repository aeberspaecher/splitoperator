"""Chapter 12: a Schroedinger cat losing its fringes, and a single quantum
trajectory of a cat watched by its environment."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np

import so_schroedinger as so
from so_schroedinger import jumps

# (a) Wigner function of a cat, cross term damped by exp(-D)
x = np.linspace(-6, 6, 400)
p = np.linspace(-4, 4, 300)
X, P = np.meshgrid(x, p)
a0 = 3.0


def gauss(x0):
    return np.exp(-((X - x0) ** 2) - P**2) / np.pi


fig, axes = plt.subplots(1, 3, figsize=(bs.FULL, 1.9), gridspec_kw=dict(wspace=0.05))
for ax, Dd, title in zip(axes, [0.0, 0.7, 4.0], ["pure cat", "decohering", "mixture"], strict=True):
    W = (gauss(a0) + gauss(-a0) + 2 * np.exp(-Dd) * np.cos(2 * a0 * P) * gauss(0)) / 2
    m = abs(W).max()
    ax.imshow(
        W,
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
    ax.set_title(title)
axes[0].set_xlabel("$x$")
axes[0].set_ylabel("$p$")
bs.save(fig, "ch12_cat_wigner")

# (b) a cat in a trap: the halves meet and interfere -- unless the environment
# localizes the particle, which picks one branch at a random moment
trap = so.HarmOscPot(1.0)
g1, g2 = so.Gaussian1d(-5.0, 0.8, 0.0), so.Gaussian1d(5.0, 0.8, 0.0)
fig, axes = plt.subplots(1, 3, figsize=(bs.FULL, 2.3), gridspec_kw=dict(wspace=0.3))


def collapse_time(seed, rate=0.3):
    """Time at which a monitored cat has picked one branch, or None."""
    grid = so.Grid1d((-12.0, 12.0), 512, trap, g1)
    xg = grid.x_vals
    both = g1.psi(xg) + g2.psi(xg)
    grid.psi = both / np.sqrt(np.sum(abs(both) ** 2) * grid.dx)
    out = []
    jumps.trajectory(
        grid,
        [jumps.Localization(rate, 1.5)],
        0.005,
        1900,
        rng=seed,
        callback=lambda g: out.append(abs(np.sum(abs(np.array(g.psi)) ** 2 * np.sign(xg)) * g.dx)),
        every=25,
    )
    out = np.array(out)
    hit = np.nonzero(out > 0.9)[0]
    return hit[0] * 25 * 0.005 if len(hit) else None


seeds = []
for sd in range(1, 60):
    tc = collapse_time(sd)
    if tc is not None and (not seeds or abs(tc - seeds[0][1]) > 2.0):
        seeds.append((sd, tc))
    if len(seeds) == 2:
        break
print("seeds", seeds)
for ax, rate, seed, lab, title in zip(
    axes,
    [0.0, 0.3, 0.3],
    [0, seeds[0][0], seeds[1][0]],
    "abc",
    ["unitary", "one trajectory", "another trajectory"],
    strict=True,
):
    grid = so.Grid1d((-12.0, 12.0), 512, trap, g1)
    xg = grid.x_vals
    both = g1.psi(xg) + g2.psi(xg)
    grid.psi = both / np.sqrt(np.sum(abs(both) ** 2) * grid.dx)
    frames = []
    dt, every, nframes = 0.005, 5, 380
    if rate == 0:
        rho, t = bs.evolve(grid, dt, every, nframes)
    else:
        jumps.trajectory(
            grid,
            [jumps.Localization(rate, 1.5)],
            dt,
            every * nframes,
            rng=seed,
            callback=lambda g, frames=frames: frames.append(abs(np.array(g.psi)) ** 2),
            every=every,
        )
        rho = np.array(frames)
        t = np.arange(len(rho)) * dt * every
    bs.carpet(ax, rho**0.6, (xg[0], xg[-1], 0, t[-1]))
    ax.set_xlim(-8, 8)
    ax.set_title(title)
    bs.label(ax, lab, x=-0.3, y=1.13)
bs.save(fig, "ch12_cat_trajectories")
