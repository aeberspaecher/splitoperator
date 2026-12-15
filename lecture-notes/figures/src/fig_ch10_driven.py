"""Chapter 10: coherent destruction of tunneling, and Bloch oscillations."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import jn_zeros

import so_schroedinger as so

c = 0.02
grid0 = so.Grid1d(
    (-10.0, 10.0), 512, so.FunctionPotential(lambda x: c * (x**2 - 9) ** 2), so.Gaussian1d(-3.0, 0.65, 0.0)
)
(E0, E1), states = so.diagonalize(grid0, 2)
T_tun = np.pi / (E1 - E0)
left = (states[0] + states[1]) / np.sqrt(2)
if np.sum(abs(left[grid0.x_vals < 0]) ** 2) < 0.5:
    left = (states[0] - states[1]) / np.sqrt(2)
x = grid0.x_vals
x0 = np.sqrt(np.sum(x**2 * abs(left) ** 2) / np.sum(abs(left) ** 2))
omega = 0.25
fig, axes = plt.subplots(1, 3, figsize=(bs.FULL, 2.3), gridspec_kw=dict(wspace=0.32))
for ax, ratio, lab, title in zip(
    axes, [0.0, 1.5, jn_zeros(0, 1)[0]], "abc", ["no drive", r"$S/\omega = 1.5$", r"$S/\omega = 2.405$"], strict=True
):
    A = ratio * omega / (2 * x0)
    pot = so.FunctionPotential(lambda x, t, A=A: c * (x**2 - 9) ** 2 + A * x * np.cos(omega * t), time_dependent=True)
    grid = so.Grid1d((-10.0, 10.0), 512, pot, so.Gaussian1d(-3.0, 0.65, 0.0))
    grid.psi = left
    nframes = 300
    every = int(np.ceil(2 * T_tun / nframes / 0.02))
    rho, t = bs.evolve(grid, 2 * T_tun / nframes / every, every, nframes)
    bs.carpet(ax, rho, (x[0], x[-1], 0, t[-1] / T_tun), ylabel=r"$t/T$")
    ax.set_xlim(-6, 6)
    ax.set_title(title)
    bs.label(ax, lab, x=-0.3, y=1.13)
bs.save(fig, "ch10_cdt")

# Bloch oscillations: a broad packet in a tilted lattice breathes, a narrow one swings
a_l, V0, F = 2.0, 0.6, 0.04
T_B = 2 * np.pi / (F * a_l)
fig, axes = plt.subplots(1, 2, figsize=(bs.FULL, 2.4), gridspec_kw=dict(wspace=0.28))
for ax, sig, p0, lab, title in zip(
    axes, [12.0, 1.5], [0.0, 0.0], "ab", ["broad packet: swings", "narrow packet: breathes"], strict=True
):
    pot = so.PotentialSuperposition1d([so.CosinePotential1d(V0, a_l), so.LinearPotential1d(F)])
    grid = so.Grid1d((-80.0, 80.0), 2048, pot, so.Gaussian1d(0.0, sig, p0))
    rho, t = bs.evolve(grid, 0.02, 20, int(2.5 * T_B / 0.4))
    xg = grid.x_vals
    bs.carpet(ax, rho**0.7, (xg[0], xg[-1], 0, t[-1] / T_B), ylabel=r"$t/T_\mathrm B$")
    ax.set_xlim(-40, 40)
    ax.set_title(title)
    bs.label(ax, lab, x=-0.2, y=1.1)
bs.save(fig, "ch10_bloch")
