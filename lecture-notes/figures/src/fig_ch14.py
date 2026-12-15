"""Chapter 14: Thomas-Fermi ground states and an oscillating dark soliton."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np

import so_schroedinger as so

trap = so.HarmOscPot(1.0)
fig, (a, b) = plt.subplots(1, 2, figsize=(bs.FULL, 2.2), gridspec_kw=dict(wspace=0.3))
for i, gn in enumerate([10.0, 50.0, 200.0]):
    grid = so.Grid1d((-20.0, 20.0), 512, trap, so.Gaussian1d(0.0, 2.0, 0.0), g=gn)
    so.ground_state(grid, dt=0.005)
    x = grid.x_vals
    a.plot(x, abs(grid.psi) ** 2, color=bs.CYCLE[i], label=f"$gn = {gn:g}$")
    R = (3 * gn / 2) ** (1 / 3)  # mu = R^2/2, N = 2 R^3/(3 g) with N=1 -> gn
    mu = R**2 / 2
    a.plot(x, np.clip((mu - x**2 / 2) / gn, 0, None), "--", color=bs.CYCLE[i], lw=0.7)
    if gn == 200.0:
        psi_g = grid.psi.copy()
        g_soliton = grid
a.set_xlim(-10, 10)
a.set_xlabel("$x$")
a.set_ylabel(r"$|\psi|^2$")
a.legend(loc="upper right", fontsize=7)
bs.label(a, "a", x=-0.2)

gn = 200.0
n0 = abs(psi_g).max() ** 2
x = g_soliton.x_vals
x0 = 3.0
grid = so.Grid1d((-20.0, 20.0), 512, trap, so.Gaussian1d(0.0, 2.0, 0.0), g=gn)
grid.psi = psi_g * np.tanh((x - x0) * np.sqrt(gn * n0))
prop = so.SplitOperator()
dt, every = 0.002, 25
T = 2 * np.pi * np.sqrt(2) * 2.2
frames = []
for _ in range(int(T / (dt * every))):
    frames.append(abs(grid.psi) ** 2)
    prop.propagate(grid, dt, every)
frames = np.array(frames)
t = np.arange(len(frames)) * dt * every
b.imshow(frames.T, origin="lower", aspect="auto", extent=(0, t[-1], x[0], x[-1]), cmap="magma", rasterized=True)
b.plot(t, x0 * np.cos(t / np.sqrt(2)), "--", color="w", lw=0.6)
b.set_ylim(-8, 8)
b.set_xlabel("$t$")
b.set_ylabel("$x$")
bs.label(b, "b", x=-0.2)
bs.save(fig, "ch14_bec")
