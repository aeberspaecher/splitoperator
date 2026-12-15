"""Chapter 8: a resonantly driven anharmonic well -- the density sloshes between
the ground and the first excited state."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np

import so_schroedinger as so

V = lambda x: 0.5 * x**2 + 0.05 * x**4  # noqa: E731
grid0 = so.Grid1d((-8.0, 8.0), 256, so.FunctionPotential(V), so.Gaussian1d(0.0, 1.0, 0.0))
(E0, E1), states = so.diagonalize(grid0, 2)
w01 = E1 - E0
x = grid0.x_vals
d01 = abs(np.sum(np.conj(states[0]) * x * states[1]) * grid0.dx)
A = 0.03
T_R = 2 * np.pi / (A * d01)
pot = so.FunctionPotential(lambda xx, t: V(xx) + A * xx * np.cos(w01 * t), time_dependent=True)
grid = so.Grid1d((-8.0, 8.0), 256, pot, so.Gaussian1d(0.0, 1.0, 0.0))
grid.psi = states[0]
nframes = 1200
every = int(np.ceil(1.5 * T_R / nframes / 0.01))
dt = 1.5 * T_R / nframes / every
rho, t = bs.evolve(grid, dt, every, nframes)
fig, ax = plt.subplots(figsize=(bs.FULL, 2.2))
bs.carpet(ax, rho.T, (0, t[-1] / T_R, x[0], x[-1]), xlabel=r"$t/T_\mathrm R$", ylabel="$x$")
ax.set_ylim(-3.5, 3.5)
bs.save(fig, "ch08_rabi_well")
