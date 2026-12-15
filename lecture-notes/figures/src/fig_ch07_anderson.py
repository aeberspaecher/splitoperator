"""Chapter 7: a packet that stops spreading in a disordered potential."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np

import so_schroedinger as so

X, N = 700.0, 16384
rng = np.random.default_rng(7)
x = np.linspace(-X, X, N, endpoint=False)
dx = x[1] - x[0]
k = 2 * np.pi * np.fft.fftfreq(N, dx)
lc = 0.6
noise = np.real(np.fft.ifft(np.fft.fft(rng.normal(size=N)) * np.exp(-((k * lc) ** 2) / 4)))
noise /= noise.std()

fig, axes = plt.subplots(1, 3, figsize=(bs.FULL, 2.4), gridspec_kw=dict(wspace=0.45, width_ratios=[1, 1, 0.9]))
finals = []
for ax, V0, lab, title in zip(axes[:2], [0.0, 0.25], "ab", ["free", "disordered"], strict=True):
    Vx = V0 * noise
    pot = so.FunctionPotential(lambda xx, Vx=Vx: np.interp(xx, x, Vx))
    grid = so.Grid1d((-X, X), N, pot, so.Gaussian1d(0.0, 2.0, 0.0))
    rho, t = bs.evolve(grid, 0.05, 40, 250)
    bs.carpet(ax, (rho / rho.max(axis=1, keepdims=True)) ** 0.5, (-X, X, 0, t[-1]))
    ax.set_xlim(-200, 200)
    ax.set_title(title)
    bs.label(ax, lab, x=-0.3, y=1.13)
    finals.append(abs(np.array(grid.psi)) ** 2)
c = axes[2]
c.semilogy(x, finals[0], color=bs.GREY, lw=0.6, label="free")
c.semilogy(x, finals[1], color=bs.ORANGE, lw=0.6, label="disorder")
c.set_xlim(-200, 200)
c.set_ylim(1e-9, 1)
c.set_xlabel("$x$")
c.set_ylabel(r"final $|\psi|^2$", labelpad=1)
c.legend(loc="lower center", fontsize=6)
bs.label(c, "c", x=-0.42, y=1.13)
bs.save(fig, "ch07_anderson")
