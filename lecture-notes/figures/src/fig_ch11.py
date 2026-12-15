"""Chapter 11: high harmonics of a 1d model atom."""

import bookstyle as bs
import matplotlib.pyplot as plt
import numpy as np

import so_schroedinger as so
from so_schroedinger import laser

X, n = 200.0, 4096
atom = so.SoftCoulomb()
g0 = so.Grid1d((-X, X), n, atom, so.Gaussian1d(0.0, 1.0, 0.0))
Ip = -so.ground_state(g0, dt=0.05)
psi_g = g0.psi.copy()

omega = 0.057  # 800 nm
F = 0.06
pulse = laser.Pulse(F, omega, 8)
absorber = so.ManolopoulosAbsorber1d(0.02, -X, X, delta=0.2)
grid = so.Grid1d((-X, X), n, atom + laser.LaserField(pulse), so.Gaussian1d(0.0, 1.0, 0.0), absorber=absorber)
grid.psi = psi_g
resp = laser.DipoleResponse()
dt = 0.05
inner = np.abs(grid.x_vals) < 25
norm_in = []


def track(g):
    norm_in.append(np.sum(abs(g.psi[inner]) ** 2) * g.dx)


resp(grid)
track(grid)
so.SplitOperator().propagate(grid, dt, int(np.ceil(pulse.duration / dt)), callback=[resp, track])
t = resp.t
order, power = laser.harmonic_spectrum(t, resp.acceleration, omega0=omega)
Up = F**2 / (4 * omega**2)

fig, (a, b) = plt.subplots(1, 2, figsize=(bs.FULL, 2.1), gridspec_kw=dict(wspace=0.35, width_ratios=[1, 1.4]))
T0 = 2 * np.pi / omega
a.plot(t / T0, pulse.E(t) / F, color=bs.GREY, lw=0.6, label="$F(t)/F$")
a.plot(t / T0, 1 - np.array(norm_in), color=bs.ORANGE, label="ionized")
a.set_xlabel("$t$ (cycles)")
a.legend(loc="lower left", fontsize=7)
bs.label(a, "a", x=-0.2)
b.semilogy(order, power / power.max(), color=bs.BLUE, lw=0.6)
b.axvline((Ip + 3.17 * Up) / omega, color=bs.ORANGE, ls="--", lw=0.8)
b.set_xlim(0, 50)
b.set_ylim(1e-10, 3)
b.set_xlabel(r"harmonic order $\Omega/\omega$")
b.set_ylabel("power")
bs.label(b, "b", x=-0.18)
bs.save(fig, "ch11_hhg")
