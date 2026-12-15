"""Chapter 1: the spreading free Gaussian."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np

import so_schroedinger as so

sigma, p0 = 1.0, 2.0
grid = so.Grid1d((-10.0, 30.0), 1024, so.ConstantPotential(0.0), so.Gaussian1d(0.0, sigma, p0))
prop = so.SplitOperator()
x = grid.x_vals
frames = {}
t_show = [0, 2, 4, 6]
t = 0.0
dt = 0.01
for tt in t_show:
    prop.propagate(grid, dt, int(round((tt - t) / dt)))
    t = tt
    frames[tt] = grid.psi.copy()

fig, (a, b) = plt.subplots(1, 2, figsize=(bs.FULL, 2.0), gridspec_kw=dict(wspace=0.32))
for i, tt in enumerate(t_show):
    a.plot(x, abs(frames[tt]) ** 2, color=bs.CYCLE[i], label=f"$t = {tt}$")
    s = sigma * np.sqrt(1 + tt**2 / sigma**4)
    xc = p0 * tt
    peak = 1 / (np.sqrt(np.pi) * s)
    a.plot([xc - s, xc + s], [peak * np.exp(-0.5)] * 2, "--", color=bs.CYCLE[i], lw=0.8)
a.set_xlim(-4, 20)
a.set_xlabel("$x$")
a.set_ylabel(r"$|\psi|^2$")
a.legend(loc="upper right")
bs.label(a, "a")

psi = frames[6]
env = abs(psi)
b.plot(x, psi.real, color=bs.BLUE, lw=0.8)
b.plot(x, env, color=bs.GREY, lw=0.8)
b.plot(x, -env, color=bs.GREY, lw=0.8)
b.set_xlim(2, 22)
b.set_xlabel("$x$")
b.set_ylabel(r"$\mathrm{Re}\,\psi$ at $t = 6$")
bs.label(b, "b")
bs.save(fig, "ch01_free_spreading")
