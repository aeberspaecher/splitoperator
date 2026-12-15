"""Chapter 11: an electron torn out by a laser, with the classical trajectories
of the three-step model on top."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np

import so_schroedinger as so
from so_schroedinger import laser

X, n = 150.0, 4096
atom = so.SoftCoulomb()
g0 = so.Grid1d((-X, X), n, atom, so.Gaussian1d(0.0, 1.0, 0.0))
Ip = -so.ground_state(g0, dt=0.05)
omega, F = 0.057, 0.06
period = 2 * np.pi / omega
pulse = laser.Pulse(F, omega, 4)
absorber = so.ManolopoulosAbsorber1d(0.02, -X, X, delta=0.2)
grid = so.Grid1d((-X, X), n, atom + laser.LaserField(pulse), so.Gaussian1d(0.0, 1.0, 0.0), absorber=absorber)
grid.psi = g0.psi
field = []
rho, t = [], []
prop = so.SplitOperator()
dt, every = 0.05, 20
for _ in range(int(4 * period / (dt * every))):
    rho.append(abs(np.array(grid.psi)) ** 2)
    t.append(grid.t)
    prop.propagate(grid, dt, every)
rho, t = np.array(rho), np.array(t)
x = grid.x_vals

fig = plt.figure(figsize=(bs.FULL, 3.0))
gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1], wspace=0.3)
a = fig.add_subplot(gs[0])
bs.carpet(a, rho.T, (0, t[-1] / period, x[0], x[-1]), log=1e-7, xlabel=r"$t/T_\mathrm{L}$", ylabel="$x$")
a.set_ylim(-90, 90)
a.set_title("electron density (log scale)")
bs.label(a, "a", x=-0.14, y=1.1)

# (b) three-step model in a monochromatic field F cos(w t): released at rest at t0
Up = F**2 / (4 * omega**2)
phases = np.linspace(0, np.pi, 400)
ret = []
for ph in phases:
    tt = np.linspace(ph / omega, ph / omega + 1.5 * period, 4000)
    xx = F / omega**2 * (np.cos(omega * tt) - np.cos(ph)) + F / omega * np.sin(ph) * (tt - ph / omega)
    vv = -F / omega * (np.sin(omega * tt) - np.sin(ph))
    cross = np.where(np.sign(xx[1:]) != np.sign(xx[:-1]))[0]
    cross = cross[cross > 5]
    ret.append(vv[cross[0]] ** 2 / 2 / Up if len(cross) else np.nan)
ret = np.array(ret)
b = fig.add_subplot(gs[1])
b.plot(np.degrees(phases), ret, color=bs.BLUE)
b.axhline(3.17, color=bs.ORANGE, lw=0.7, ls="--")
b.text(5, 3.3, r"$3.17\,U_\mathrm p$", color=bs.ORANGE)
b.set_xlim(0, 90)
b.set_ylim(0, 3.8)
b.set_xticks([0, 30, 60, 90])
b.set_xlabel(r"release phase $\omega t_0$ (deg)")
b.set_ylabel(r"return energy$/U_\mathrm p$")
bs.label(b, "b", x=-0.32, y=1.1)
bs.save(fig, "ch11_ionization")
